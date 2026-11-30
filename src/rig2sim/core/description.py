"""What Isaac Lab loaded for an articulation, read back from the simulator and its stage, and
how it compares with the PhysicsProxySpec it came from (D2)."""

import hashlib
import math

from rig2sim.core import geometry as g
from rig2sim.core.proxy_spec import (
    Box,
    Capsule,
    Collider,
    PhysicsProxySpec,
    Sphere,
    box_corners,
    placed,
)
from rig2sim.core.stack import Frozen

ROUND_TRIP_TOLERANCE = 1e-4
"""Relative. Values cross into Isaac Lab as float32, and USD stores some of them as float."""
ROUND_TRIP_FLOOR = 1e-6
"""Absolute, for values near zero: metres, kilograms, kg m^2, radians, gains."""


class DescribedLink(Frozen):
    name: str
    mass: float
    inertia: tuple[float, ...]
    """As Isaac Lab reports it: nine values, row by row."""
    origin: g.Vector
    """World position of the Link frame at the zero pose."""
    center_of_mass: g.Vector
    """In the Link frame."""


class DescribedDof(Frozen):
    name: str
    lower: float
    upper: float
    stiffness: float
    damping: float
    armature: float
    effort_limit: float | None
    """None when unlimited: 1e30 or more."""
    rest: float
    """Isaac Lab's default joint position."""


class DescribedCollider(Frozen):
    link: str
    collider: Collider
    """In the world, at the zero pose."""
    contact_offset_m: float | None
    """None when the stage leaves it to PhysX."""


class ArticulationDescription(Frozen):
    """Written by sim/describe.py."""

    source: str
    root_link: str
    """The Link PhysX simulates as the floating base."""
    self_collisions: bool
    solver_position_iterations: int
    links: tuple[DescribedLink, ...]
    dofs: tuple[DescribedDof, ...]
    colliders: tuple[DescribedCollider, ...]

    def description_hash(self) -> str:
        """sha256 of this description's JSON. The stock body has no PhysicsProxySpec, so its
        SmokeTest records name it by this hash of what Isaac Lab loads for it, the stock spec
        hash. Three describes of the stock body gave the same JSON (build/sim/20261130T054328Z,
        054640Z, 054943Z)."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def collider_bounds(collider: Collider) -> tuple[g.Vector, g.Vector]:
    """Corners of the world box around a placed Collider."""
    if isinstance(collider, Box):
        return box_corners(collider)
    r = collider.radius
    reach: g.Vector = (r, r, r)
    if isinstance(collider, Sphere):
        return g.sub(collider.center, reach), g.add(collider.center, reach)
    (x0, y0, z0), (x1, y1, z1) = collider.start, collider.end
    low: g.Vector = (min(x0, x1), min(y0, y1), min(z0, z1))
    high: g.Vector = (max(x0, x1), max(y0, y1), max(z0, z1))
    return g.sub(low, reach), g.add(high, reach)


def _numbers(collider: Collider, root: g.Vector) -> list[tuple[str, float]]:
    """A Collider's dimensions and its position relative to the root Link, field by field."""
    if isinstance(collider, Capsule):
        points = [("start", g.sub(collider.start, root)), ("end", g.sub(collider.end, root))]
        sizes = [("radius", collider.radius)]
    elif isinstance(collider, Sphere):
        points, sizes = [("center", g.sub(collider.center, root))], [("radius", collider.radius)]
    else:
        points = [("center", g.sub(collider.center, root))]
        sizes = [(f"half extent {'xyz'[i]}", collider.half_extents[i]) for i in range(3)]
    return [(f"{name} {'xyz'[i]}", point[i]) for name, point in points for i in range(3)] + sizes


def round_trip_differences(spec: PhysicsProxySpec, loaded: ArticulationDescription) -> list[str]:
    """Everything that did not arrive in Isaac Lab as the spec says: names, joint limits,
    gains, armature, effort limits, mass, inertia, centre of mass, Link and Collider placement.
    Positions compare relative to the articulation root, since the spawn moves the whole
    articulation; a root PhysX chose differently fails on its own."""
    differences: list[str] = []

    def compare(what: str, expected: float, found: float) -> None:
        if not math.isclose(
            expected, found, rel_tol=ROUND_TRIP_TOLERANCE, abs_tol=ROUND_TRIP_FLOOR
        ):
            differences.append(f"{what}: spec {expected:.6g}, Isaac Lab {found:.6g}")

    if loaded.self_collisions != spec.self_collisions:
        differences.append(
            f"self-collisions: spec {spec.self_collisions}, Isaac Lab {loaded.self_collisions}"
        )
    if loaded.root_link != spec.articulation_root:
        differences.append(
            f"articulation root: spec {spec.articulation_root}, Isaac Lab {loaded.root_link}"
        )
    if loaded.solver_position_iterations != spec.solver_position_iterations:
        differences.append(
            f"solver position iterations: spec {spec.solver_position_iterations}, "
            f"Isaac Lab {loaded.solver_position_iterations}"
        )
    links = {link.name: link for link in loaded.links}
    if set(links) != {link.name for link in spec.links}:
        return [
            *differences,
            f"Links: spec {[link.name for link in spec.links]}, Isaac Lab {list(links)}",
        ]
    spec_root = spec.link(spec.articulation_root).origin
    loaded_root = links[spec.articulation_root].origin
    colliders = {collider.link: collider for collider in loaded.colliders}
    for link in spec.links:
        found = links[link.name]
        compare(f"{link.name} mass", link.mass, found.mass)
        expected_inertia = [value for row in link.inertia.matrix() for value in row]
        for index, value in enumerate(expected_inertia):
            compare(f"{link.name} inertia [{index // 3}][{index % 3}]", value, found.inertia[index])
        for axis, name in enumerate("xyz"):
            compare(
                f"{link.name} centre of mass {name}",
                link.center_of_mass[axis],
                found.center_of_mass[axis],
            )
            compare(
                f"{link.name} origin {name}",
                link.origin[axis] - spec_root[axis],
                found.origin[axis] - loaded_root[axis],
            )
        collider = colliders.get(link.name)
        if collider is None:
            differences.append(f"{link.name}: no Collider in Isaac Lab")
            continue
        if collider.contact_offset_m is None:
            differences.append(f"{link.name} Collider: no contact offset in Isaac Lab")
        else:
            compare(f"{link.name} contact offset", spec.contact_offset_m, collider.contact_offset_m)
        expected = placed(link)
        if collider.collider.shape != expected.shape:
            differences.append(
                f"{link.name} Collider: spec {expected.shape}, Isaac Lab {collider.collider.shape}"
            )
            continue
        for (field, expected_value), (_, found_value) in zip(
            _numbers(expected, spec_root), _numbers(collider.collider, loaded_root), strict=True
        ):
            compare(f"{link.name} Collider {field}", expected_value, found_value)
    dofs = {dof.name: dof for dof in loaded.dofs}
    for link in spec.links:
        for dof in link.joint.dofs if link.joint else ():
            got = dofs.get(dof.name)
            if got is None:
                differences.append(f"{dof.name}: not in Isaac Lab, which has {sorted(dofs)}")
                continue
            compare(f"{dof.name} lower limit", dof.lower, got.lower)
            compare(f"{dof.name} upper limit", dof.upper, got.upper)
            compare(f"{dof.name} stiffness", dof.stiffness, got.stiffness)
            compare(f"{dof.name} damping", dof.damping, got.damping)
            compare(f"{dof.name} armature", dof.armature, got.armature)
            compare(f"{dof.name} rest", dof.rest, got.rest)
            if dof.effort_limit is None or got.effort_limit is None:
                if dof.effort_limit != got.effort_limit:
                    differences.append(
                        f"{dof.name} effort limit: spec {dof.effort_limit}, "
                        f"Isaac Lab {got.effort_limit}"
                    )
            else:
                compare(f"{dof.name} effort limit", dof.effort_limit, got.effort_limit)
    return differences
