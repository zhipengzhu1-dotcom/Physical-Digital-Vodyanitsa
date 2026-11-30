"""PhysicsProxySpec: the rigid-body articulation Isaac Lab simulates in place of the VisualRig.

C5 and INV-04: a PhysicsProxySpec that exists has passed every check in `proxy_checks`, so every
file generated from one comes from a valid spec. Metres, kilograms, seconds, radians, Z-up.

Each Link frame's origin is the anchor of the joint to its parent. A DOF means what it means on
the stock humanoid: at the zero pose, every joint at zero, each Link frame has the world axes and
each segment points the way the stock humanoid's does, the limbs straight down and the trunk
straight up. The VisualRig's rest pose is another set of DOF values, `Dof.rest`, which the
PhysicsProxy spawns in. A 3-DOF joint's values are the components of one rotation vector, which
is how PhysX reads them (`joint_rotation`).
"""

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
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
UP: Final[g.Vector] = (0.0, 0.0, 1.0)
DOWN: Final[g.Vector] = (0.0, 0.0, -1.0)
STOCK_SEGMENTS: Final[dict[str, tuple[str, g.Vector]]] = {
    "torso": ("head", UP),
    **{
        f"{side}_{link}": (f"{side}_{child}", DOWN)
        for side in ("right", "left")
        for link, child in (
            ("upper_arm", "lower_arm"),
            ("lower_arm", "hand"),
            ("thigh", "shin"),
            ("shin", "foot"),
        )
    },
}
"""Segments by Link: the child Link whose anchor ends it, and the way it points at the stock
humanoid's zero pose (humanoid_28.usd: every limb hangs straight down, and the neck stands
straight above the abdomen joint)."""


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
    rest: float
    """The DOF's value in the VisualRig's rest pose: Isaac Lab's default joint position, which
    the PhysicsProxy spawns in and the SmokeTest holds."""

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
    """Where the Link frame sits at the zero pose, in the world, with the tree root at rest."""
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
        _rest_within_limits(spec),
        _zero_pose(spec),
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


def _rest_within_limits(spec: PhysicsProxySpec) -> Check:
    dofs = _dofs(spec)
    return Check(
        name="rest pose within the joint limits",
        measured=", ".join(
            f"{dof.name} {math.degrees(dof.rest):+.1f}" for _, dof in dofs if abs(dof.rest) > 0.01
        )
        + " deg; every other DOF within 0.6 deg of zero",
        failures=tuple(
            f"{dof.name}: rest {math.degrees(dof.rest):.1f} deg is outside "
            f"{math.degrees(dof.lower):.1f} to {math.degrees(dof.upper):.1f} deg"
            for _, dof in dofs
            if not dof.lower <= dof.rest <= dof.upper
        ),
    )


def _zero_pose(spec: PhysicsProxySpec) -> Check:
    """Every segment points the stock humanoid's way at the zero pose."""
    names = {link.name for link in spec.links}
    worst = 0.0
    failures: list[str] = []
    for link, (child, direction) in STOCK_SEGMENTS.items():
        if link not in names or child not in names:
            failures.append(f"no {link} to {child} segment")
            continue
        segment = g.sub(spec.link(child).origin, spec.link(link).origin)
        angle = math.acos(max(-1.0, min(1.0, g.dot(g.unit(segment), direction))))
        worst = max(worst, angle)
        if angle > AXIS_TOLERANCE:
            failures.append(
                f"{link} to {child} points {math.degrees(angle):.2f} deg away from the stock "
                "humanoid's segment at the zero pose"
            )
    return Check(
        name="zero pose is the stock humanoid's",
        measured=f"limbs straight down and trunk straight up within {math.degrees(worst):.1e} deg",
        failures=tuple(failures),
    )


def joint_rotation(joint: Joint, positions: Mapping[str, float]) -> g.Quaternion:
    """The child Link frame in the parent's, about the anchor. PhysX reads a 3-DOF joint's
    positions as one rotation vector in the parent frame, not as three turns in sequence. At 256
    random poses each of the six orders of turns misses PhysX by 20 to 180 deg on the stock
    humanoid; this places the PhysicsProxy's Links within 1.6e-6 rad of PhysX (sim/fk_check.py)."""
    if joint.kind == "fixed":
        return g.IDENTITY
    vector = g.ORIGIN
    for dof in joint.dofs:
        vector = g.add(vector, g.scale(dof.axis, positions[dof.name]))
    return g.from_rotation_vector(vector)


def link_poses(
    spec: PhysicsProxySpec,
    positions: Mapping[str, float],
    anchor: tuple[str, g.Pose] | None = None,
) -> dict[str, g.Pose]:
    """Every Link's pose in the world for these DOF positions. The tree root sits at its origin
    with the world axes, unless `anchor` names a Link and the pose it must have."""
    by_name = {link.name: link for link in spec.links}
    poses: dict[str, g.Pose] = {}

    def pose(name: str) -> g.Pose:
        if name not in poses:
            link = by_name[name]
            if link.parent is None or link.joint is None:
                poses[name] = (link.origin, g.IDENTITY)
            else:
                parent = by_name[link.parent]
                position, rotation = pose(parent.name)
                poses[name] = (
                    g.add(position, g.rotate_by(rotation, g.sub(link.origin, parent.origin))),
                    g.quat_multiply(rotation, joint_rotation(link.joint, positions)),
                )
        return poses[name]

    for link in spec.links:
        pose(link.name)
    if anchor is None:
        return poses
    name, wanted = anchor
    shift = g.compose(wanted, g.inverse(poses[name]))
    return {name: g.compose(shift, found) for name, found in poses.items()}


def moved_inertias(spec: PhysicsProxySpec) -> dict[str, float]:
    """kg m^2, by DOF name: the inertia of the Links a DOF turns while the articulation root is
    held, about the DOF's axis through its joint's anchor, at the zero pose. Armature is not in
    it. PhysX's joint-space mass matrix holds the same on its diagonal; on the PhysicsProxy the two
    agree to float32 rounding (build/checks/m35/inertia/)."""
    children: dict[str, list[str]] = {}
    for link in spec.links:
        if link.parent is not None:
            children.setdefault(link.parent, []).append(link.name)

    def beyond(name: str) -> set[str]:
        found = {name}
        for child in children.get(name, ()):
            found |= beyond(child)
        return found

    everything = {link.name for link in spec.links}
    inertias: dict[str, float] = {}
    for link in spec.links:
        if link.joint is None:
            continue
        side = beyond(link.name)
        turned = everything - side if spec.articulation_root in side else side
        for dof in link.joint.dofs:
            # Every Link frame has the world axes at the zero pose, so the axis is the world's.
            axis = dof.axis
            total = 0.0
            # In Link order: a set's order changes with each process's string hashing, and so
            # would the last bits of the sum, and the spec hash with them.
            for body in (body for body in spec.links if body.name in turned):
                matrix = body.inertia.matrix()
                offset = g.sub(g.add(body.origin, body.center_of_mass), link.origin)
                total += sum(axis[i] * matrix[i][j] * axis[j] for i in range(3) for j in range(3))
                total += body.mass * (g.dot(offset, offset) - g.dot(offset, axis) ** 2)
            inertias[dof.name] = total
    return inertias


def rest_positions(spec: PhysicsProxySpec) -> dict[str, float]:
    return {dof.name: dof.rest for _, dof in _dofs(spec)}


def rest_poses(spec: PhysicsProxySpec) -> dict[str, g.Pose]:
    """The VisualRig's rest pose, with the tree root at its origin."""
    return link_poses(spec, rest_positions(spec))


def leg_length(spec: PhysicsProxySpec) -> float:
    """m: hip to knee to ankle, between the left leg's Link origins. The L of m g L."""
    thigh, shin, foot = (spec.link(f"left_{name}").origin for name in ("thigh", "shin", "foot"))
    return g.norm(g.sub(shin, thigh)) + g.norm(g.sub(foot, shin))


def centre_of_mass_height(spec: PhysicsProxySpec) -> float:
    """m: the centre of mass above the lowest Collider point at the zero pose, standing straight
    with the limbs down, where the stock humanoid's is measured. The h of m g h."""
    mass = sum(link.mass for link in spec.links)
    # Every Link frame has the world axes at the zero pose.
    centre = sum(link.mass * (link.origin[2] + link.center_of_mass[2]) for link in spec.links)
    bottom = min(_lowest(placed(link)) for link in spec.links)
    return centre / mass - bottom


def _lowest(collider: Collider) -> float:
    if isinstance(collider, Capsule):
        return min(collider.start[2], collider.end[2]) - collider.radius
    if isinstance(collider, Sphere):
        return collider.center[2] - collider.radius
    return collider.center[2] - collider.half_extents[2]


@dataclass(frozen=True)
class OrientedBox:
    center: g.Vector
    half_extents: g.Vector
    rotation: g.Quaternion


Placed = Capsule | Sphere | OrientedBox
"""A Collider in the world."""


def place(collider: Collider, pose: g.Pose) -> Placed:
    """The Collider of a Link at `pose`."""
    if isinstance(collider, Capsule):
        return collider.model_copy(
            update={
                "start": g.transform(pose, collider.start),
                "end": g.transform(pose, collider.end),
            }
        )
    if isinstance(collider, Sphere):
        return collider.model_copy(update={"center": g.transform(pose, collider.center)})
    return OrientedBox(g.transform(pose, collider.center), collider.half_extents, pose[1])


def placed(link: Link) -> Collider:
    """The Link's Collider in the world at the zero pose, where Link frames have the world
    axes."""
    collider = link.collider
    if isinstance(collider, Capsule):
        return collider.model_copy(
            update={
                "start": g.add(link.origin, collider.start),
                "end": g.add(link.origin, collider.end),
            }
        )
    return collider.model_copy(update={"center": g.add(link.origin, collider.center)})


def thickness(collider: Collider) -> float:
    """A Collider's full thickness: a sphere's or capsule's diameter, a box's smallest edge. The
    SmokeTest holds Penetration as a share of it (sim/smoke.py reads the same off the stage)."""
    if isinstance(collider, Box):
        return 2 * min(collider.half_extents)
    return 2 * collider.radius


def box_corners(box: Box) -> tuple[g.Vector, g.Vector]:
    return g.sub(box.center, box.half_extents), g.add(box.center, box.half_extents)


def collider_distance(a: Placed, b: Placed) -> float:
    """Distance between two Colliders in the world. Negative when they overlap: minus the depth
    of the overlap. Two boxes turned against each other give a lower bound when apart."""
    match a, b:
        case OrientedBox(), OrientedBox():
            inside = g.conjugate(a.rotation)
            return g.box_box_separation(
                a.half_extents,
                b.half_extents,
                g.rotate_by(inside, g.sub(b.center, a.center)),
                g.quat_multiply(inside, b.rotation),
            )
        case OrientedBox(), _:
            return collider_distance(b, a)
        case Sphere(), OrientedBox():
            low, high = g.scale(b.half_extents, -1), b.half_extents
            return g.point_box_distance(_in_box(a.center, b), low, high) - a.radius
        case Capsule(), OrientedBox():
            low, high = g.scale(b.half_extents, -1), b.half_extents
            return (
                g.segment_box_distance(_in_box(a.start, b), _in_box(a.end, b), low, high) - a.radius
            )
        case Sphere(), Sphere():
            return g.norm(g.sub(a.center, b.center)) - a.radius - b.radius
        case Sphere(), Capsule():
            return g.point_segment_distance(a.center, b.start, b.end) - a.radius - b.radius
        case Capsule(), Sphere():
            return collider_distance(b, a)
        case Capsule(), Capsule():
            return g.segment_segment_distance(a.start, a.end, b.start, b.end) - a.radius - b.radius


def _in_box(point: g.Vector, box: OrientedBox) -> g.Vector:
    return g.rotate_by(g.conjugate(box.rotation), g.sub(point, box.center))


def non_adjacent_pairs(spec: PhysicsProxySpec) -> list[tuple[Link, Link]]:
    """Pairs of Links that a joint does not connect. Self-collision applies to these only."""
    return [
        (a, b)
        for index, a in enumerate(spec.links)
        for b in spec.links[index + 1 :]
        if a.parent != b.name and b.parent != a.name
    ]


def _colliders_disjoint(spec: PhysicsProxySpec) -> Check:
    poses = rest_poses(spec)
    distances = [
        (
            collider_distance(place(a.collider, poses[a.name]), place(b.collider, poses[b.name])),
            a.name,
            b.name,
        )
        for a, b in non_adjacent_pairs(spec)
    ]
    closest = min(distances, default=(math.inf, "", ""))
    return Check(
        name="non-adjacent Colliders disjoint in the rest pose",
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
