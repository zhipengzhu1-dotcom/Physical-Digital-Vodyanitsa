"""PhysicsProxySpec: the rigid-body articulation Isaac Lab simulates in place of the VisualRig.

C5 and INV-04: a PhysicsProxySpec that exists has passed every check in `proxy_checks`, so every
file generated from one comes from a valid spec. Metres, kilograms, seconds, radians, Z-up.

The Link frames are the world axes at rest, as in the stock humanoid, and each Link frame's
origin is the anchor of the joint to its parent. The rest pose is the zero of every joint.
"""

import hashlib
import math
from typing import Annotated, Final, Literal, Self

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator

from rig2sim.core import geometry as g
from rig2sim.core.intake import Check
from rig2sim.core.skeleton import Sha256
from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    DIRECTION_CHECK_ANGLE_RAD,
    INERTIA_TOLERANCE,
    ONE_SIDED_RANGE_TOLERANCE_RAD,
)

FORWARD: Final[g.Vector] = (1.0, 0.0, 0.0)
"""The PhysicsProxy faces +x and its left is +y, as the stock humanoid does."""
FRAME_AXES: Final[tuple[g.Vector, ...]] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
AXIS_TOLERANCE: Final = 1e-6


class Capsule(Frozen):
    shape: Literal["capsule"] = "capsule"
    start: g.Vector
    end: g.Vector
    """The ends of the segment the capsule surrounds, in the Link frame."""
    radius: PositiveFloat


class Sphere(Frozen):
    shape: Literal["sphere"] = "sphere"
    center: g.Vector
    radius: PositiveFloat


class Box(Frozen):
    shape: Literal["box"] = "box"
    center: g.Vector
    half_extents: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    """Along the Link frame axes."""


Collider = Annotated[Capsule | Sphere | Box, Field(discriminator="shape")]


class Inertia(Frozen):
    """About the centre of mass, in the Link frame. kg m^2."""

    ixx: float
    iyy: float
    izz: float
    ixy: float
    ixz: float
    iyz: float

    def matrix(self) -> g.Matrix:
        return (
            (self.ixx, self.ixy, self.ixz),
            (self.ixy, self.iyy, self.iyz),
            (self.ixz, self.iyz, self.izz),
        )


class Dof(Frozen):
    """One rotational degree of freedom of a joint, and the PD actuator that drives it."""

    name: str
    """The stock humanoid's name for it, such as abdomen_x, so the stock task finds it."""
    axis: g.Vector
    """Unit vector in the parent Link frame. A positive angle turns the child about it."""
    lower: float
    upper: float
    stiffness: NonNegativeFloat
    """N m/rad."""
    damping: NonNegativeFloat
    """N m s/rad."""
    armature: NonNegativeFloat
    """kg m^2."""
    effort_limit: PositiveFloat | None
    """N m. None leaves the actuator unlimited, as every drive of the stock humanoid is."""

    @model_validator(mode="after")
    def _unit_axis(self) -> Self:
        if abs(g.norm(self.axis) - 1) > AXIS_TOLERANCE:
            raise ValueError(f"{self.name}: axis {self.axis} is not a unit vector")
        return self


JointKind = Literal["spherical", "revolute", "fixed"]
DOF_COUNT: Final[dict[JointKind, int]] = {"spherical": 3, "revolute": 1, "fixed": 0}


class Joint(Frozen):
    """The joint to the parent Link, anchored at the child Link's origin."""

    name: str
    """The stock humanoid's name for the joint prim."""
    kind: JointKind
    dofs: tuple[Dof, ...]

    @model_validator(mode="after")
    def _dofs_fit_kind(self) -> Self:
        if len(self.dofs) != DOF_COUNT[self.kind]:
            raise ValueError(
                f"a {self.kind} joint has {DOF_COUNT[self.kind]} DOFs, not {len(self.dofs)}"
            )
        # The USD writer turns a spherical joint about the Link frame's x, y and z, in order.
        if self.kind == "spherical" and any(
            g.norm(g.sub(dof.axis, axis)) > AXIS_TOLERANCE
            for dof, axis in zip(self.dofs, FRAME_AXES, strict=True)
        ):
            raise ValueError(f"{self.name}: a spherical joint turns about x, y and z, in order")
        return self


class Link(Frozen):
    name: str
    parent: str | None
    origin: g.Vector
    """Where the Link frame sits at rest, in the world."""
    joint: Joint | None
    mass: PositiveFloat
    center_of_mass: g.Vector
    """In the Link frame."""
    inertia: Inertia
    collider: Collider


class PhysicsProxySpec(Frozen):
    """Written to build/proxy/spec.json."""

    source: str
    """The SourceAsset the VisualRig came from, relative to the repo."""
    source_sha256: Sha256
    links: Annotated[tuple[Link, ...], Field(min_length=1)]
    articulation_root: str
    """The Link PhysX simulates as the floating base. The joint tree starts at the pelvis, but
    the stock humanoid's articulation root is its torso, and the stock task writes the motion's
    torso pose to the root."""
    self_collisions: bool
    solver_position_iterations: PositiveInt
    contact_offset_m: PositiveFloat
    """PhysX starts a contact when two Colliders come closer than the sum of their offsets."""

    @model_validator(mode="after")
    def _passes_every_check(self) -> Self:
        failures = [failure for check in proxy_checks(self) for failure in check.failures]
        if failures:
            raise ValueError("; ".join(failures))
        return self

    def link(self, name: str) -> Link:
        return next(link for link in self.links if link.name == name)

    def spec_hash(self) -> str:
        """INV-09: what a ReferenceMotion, Policy and Rollout name this spec by."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def proxy_checks(spec: PhysicsProxySpec) -> tuple[Check, ...]:
    """The static checks of a PhysicsProxySpec: INV-04, then the joint directions. A failure in
    the tree stops the others, which assume one."""
    tree = _tree(spec)
    if tree.failures:
        return (tree,)
    return (
        tree,
        _masses(spec),
        _inertias(spec),
        _limits(spec),
        _colliders_disjoint(spec),
        _one_sided(spec),
        _flexion_direction(spec, "knee", "ankle", -1, "backward"),
        _flexion_direction(spec, "elbow", "wrist", 1, "forward"),
    )


def _tree(spec: PhysicsProxySpec) -> Check:
    names = [link.name for link in spec.links]
    parents = {link.name: link.parent for link in spec.links}
    failures: list[str] = []
    if len(set(names)) != len(names):
        failures.append("two Links share a name")
    if spec.articulation_root not in parents:
        failures.append(f"the articulation root {spec.articulation_root} is not a Link")
    joints = [link.joint for link in spec.links if link.joint is not None]
    for kind, listed in (
        ("joints", [joint.name for joint in joints]),
        ("DOFs", [dof.name for joint in joints for dof in joint.dofs]),
    ):
        twice = sorted({name for name in listed if listed.count(name) > 1})
        if twice:
            failures.append(f"two {kind} share a name: {', '.join(twice)}")
    roots = [link.name for link in spec.links if link.parent is None]
    if len(roots) != 1:
        failures.append(f"{len(roots)} root Links: {', '.join(roots) or 'none'}")
    for link in spec.links:
        if (link.parent is None) != (link.joint is None):
            failures.append(f"{link.name}: a root has no joint and every other Link has one")
        seen = {link.name}
        ancestor = link.parent
        while ancestor is not None:
            if ancestor not in parents:
                failures.append(f"{link.name} names {ancestor} as parent, which is not a Link")
                break
            if ancestor in seen:
                failures.append(f"{link.name} is its own ancestor")
                break
            seen.add(ancestor)
            ancestor = parents[ancestor]
    return Check(
        name="one root, tree topology",
        measured=f"{len(spec.links)} Links, root {', '.join(roots) or 'none'}",
        failures=tuple(failures),
    )


def _masses(spec: PhysicsProxySpec) -> Check:
    """Pydantic already refuses a mass that is not positive; this reports them."""
    lightest = min(spec.links, key=lambda link: link.mass)
    return Check(
        name="positive masses",
        measured=f"total {sum(link.mass for link in spec.links):.2f} kg, "
        f"lightest {lightest.name} {lightest.mass:.3f} kg",
        failures=(),
    )


def _inertias(spec: PhysicsProxySpec) -> Check:
    """Symmetric by construction. Positive definite, and each principal moment at most the sum
    of the other two."""
    failures: list[str] = []
    worst = math.inf
    for link in spec.links:
        low, middle, high = g.symmetric_eigenvalues(link.inertia.matrix())
        margin = (low + middle - high) / high if high > 0 else -math.inf
        worst = min(worst, margin)
        if low <= 0:
            failures.append(f"{link.name}: principal moment {low:.3e} is not positive")
        elif margin < -INERTIA_TOLERANCE:
            failures.append(
                f"{link.name}: principal moments {low:.3e}, {middle:.3e}, {high:.3e} "
                "break the triangle inequality"
            )
    return Check(
        name="inertia positive definite, triangle inequality",
        measured=f"smallest (I1 + I2 - I3) / I3 is {worst:.3f}",
        failures=tuple(failures),
    )


def _dofs(spec: PhysicsProxySpec) -> list[tuple[Link, Dof]]:
    return [(link, dof) for link in spec.links if link.joint for dof in link.joint.dofs]


def _limits(spec: PhysicsProxySpec) -> Check:
    dofs = _dofs(spec)
    return Check(
        name="lower limit below upper limit",
        measured=f"{len(dofs)} DOFs",
        failures=tuple(
            f"{dof.name}: lower {math.degrees(dof.lower):.1f} deg is not below upper "
            f"{math.degrees(dof.upper):.1f} deg"
            for _, dof in dofs
            if not dof.lower < dof.upper
        ),
    )


def placed(link: Link) -> Collider:
    """The Link's Collider in the world, at rest."""
    collider = link.collider
    if isinstance(collider, Capsule):
        return collider.model_copy(
            update={
                "start": g.add(link.origin, collider.start),
                "end": g.add(link.origin, collider.end),
            }
        )
    return collider.model_copy(update={"center": g.add(link.origin, collider.center)})


def box_corners(box: Box) -> tuple[g.Vector, g.Vector]:
    return g.sub(box.center, box.half_extents), g.add(box.center, box.half_extents)


def collider_distance(a: Collider, b: Collider) -> float:
    """Distance between two Colliders in the same frame, with their Link frames aligned.
    Negative when they overlap."""
    match a, b:
        case Box(), Box():
            return g.box_box_distance(*box_corners(a), *box_corners(b))
        case Box(), _:
            return collider_distance(b, a)
        case Sphere(), Box():
            return g.point_box_distance(a.center, *box_corners(b)) - a.radius
        case Capsule(), Box():
            return g.segment_box_distance(a.start, a.end, *box_corners(b)) - a.radius
        case Sphere(), Sphere():
            return g.norm(g.sub(a.center, b.center)) - a.radius - b.radius
        case Sphere(), Capsule():
            return g.point_segment_distance(a.center, b.start, b.end) - a.radius - b.radius
        case Capsule(), Sphere():
            return collider_distance(b, a)
        case Capsule(), Capsule():
            return g.segment_segment_distance(a.start, a.end, b.start, b.end) - a.radius - b.radius


def non_adjacent_pairs(spec: PhysicsProxySpec) -> list[tuple[Link, Link]]:
    """Pairs of Links that a joint does not connect. Self-collision applies to these only."""
    return [
        (a, b)
        for index, a in enumerate(spec.links)
        for b in spec.links[index + 1 :]
        if a.parent != b.name and b.parent != a.name
    ]


def _colliders_disjoint(spec: PhysicsProxySpec) -> Check:
    distances = [
        (collider_distance(placed(a), placed(b)), a.name, b.name)
        for a, b in non_adjacent_pairs(spec)
    ]
    closest = min(distances, default=(math.inf, "", ""))
    return Check(
        name="non-adjacent Colliders disjoint at rest",
        measured=f"closest pair {closest[1]} and {closest[2]}, {closest[0] * 1000:.1f} mm apart"
        if distances
        else "no non-adjacent pairs",
        failures=tuple(
            f"{a} and {b} overlap by {-distance * 1000:.1f} mm"
            for distance, a, b in distances
            if distance <= 0
        ),
    )


def _hinges(spec: PhysicsProxySpec, joint: str) -> list[tuple[Link, Dof]]:
    """The revolute DOFs whose stock name ends in `joint`, such as left_knee."""
    return [(link, dof) for link, dof in _dofs(spec) if dof.name.endswith(f"_{joint}")]


def _flexion_sign(dof: Dof) -> int:
    """The side of the range away from zero: +1 when the upper limit is the far one."""
    return 1 if abs(dof.upper) > abs(dof.lower) else -1


def _one_sided(spec: PhysicsProxySpec) -> Check:
    hinges = _hinges(spec, "knee") + _hinges(spec, "elbow")
    tolerance = math.degrees(ONE_SIDED_RANGE_TOLERANCE_RAD)
    return Check(
        name="knee and elbow ranges one-sided",
        measured=", ".join(
            f"{dof.name} {math.degrees(dof.lower):.0f} to {math.degrees(dof.upper):.0f} deg"
            for _, dof in hinges
        )
        + f" (near side within {tolerance:g} deg of zero)",
        failures=tuple(
            f"{dof.name}: range {math.degrees(dof.lower):.1f} to {math.degrees(dof.upper):.1f} deg "
            "does not stop near zero on one side"
            for _, dof in hinges
            if not (dof.lower <= 0 <= dof.upper)
            or min(abs(dof.lower), abs(dof.upper)) > ONE_SIDED_RANGE_TOLERANCE_RAD
        )
        + (() if hinges else ("no knee or elbow DOF found",)),
    )


def _flexion_direction(
    spec: PhysicsProxySpec, joint: str, end: str, forward_sign: int, direction: str
) -> Check:
    """Flex each hinge toward the far end of its range and see which way the next joint
    moves: the child of the child Link, such as the ankle for a knee."""
    measured: list[str] = []
    failures: list[str] = []
    for link, dof in _hinges(spec, joint):
        children = [child for child in spec.links if child.parent == link.name]
        if len(children) != 1:
            failures.append(f"{dof.name}: {link.name} has {len(children)} child Links, not one")
            continue
        offset = g.sub(children[0].origin, link.origin)
        angle = _flexion_sign(dof) * DIRECTION_CHECK_ANGLE_RAD
        moved = g.dot(g.sub(g.rotate(offset, g.unit(dof.axis), angle), offset), FORWARD)
        measured.append(f"{dof.name} {moved * 1000:+.0f} mm")
        if moved * forward_sign <= 0:
            failures.append(
                f"flexing {dof.name} moves the {end} {moved * 1000:+.0f} mm along forward, "
                f"not {direction}"
            )
    return Check(
        name=f"{joint} flexion moves the {end} {direction}",
        measured=f"{', '.join(measured) or 'nothing measured'} along forward, flexed "
        f"{math.degrees(DIRECTION_CHECK_ANGLE_RAD):g} deg",
        failures=tuple(failures) + (() if measured or failures else (f"no {joint} DOF found",)),
    )
