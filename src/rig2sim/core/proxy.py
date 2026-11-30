"""Generate the PhysicsProxySpec from the intake of the VisualRig and the config.

The PhysicsProxy has the stock humanoid's topology: its Link names, joint names and kinds, and
DOF names, so the stock task and the stock clip find what they look for. Its geometry is the
VisualRig's: joints sit at the heads of the bones the BoneMap names, turned to face +x, and each
Link's Collider is fitted to the vertices that ride rigidly on its joint. Its DOFs mean what the
stock humanoid's mean: at the zero pose the limbs hang straight down and the trunk stands straight
up, so stock limits and stock clip values carry over. The VisualRig's rest pose, arms out in an
A, becomes the DOFs' rest values.
"""

import math
from dataclasses import dataclass
from typing import Final, Literal

from rig2sim.core import geometry as g
from rig2sim.core.bone_map import BoneMap, CanonicalJoint
from rig2sim.core.config import JointConfig, ProxyConfig
from rig2sim.core.mesh import DominantVertices
from rig2sim.core.proxy_spec import (
    DOWN,
    FORWARD,
    UP,
    Box,
    Capsule,
    Collider,
    Dof,
    Inertia,
    Joint,
    JointKind,
    Link,
    PhysicsProxySpec,
    Sphere,
    centre_of_mass_height,
    collider_distance,
    leg_length,
    moved_inertias,
    place,
)
from rig2sim.core.skeleton import Bone, VisualSkeleton
from rig2sim.core.units import radians_from_usd

Shape = Literal[
    "capsule_to_child", "capsule_across", "capsule_up", "sphere", "box", "box_on_ground"
]


@dataclass(frozen=True)
class LinkPlan:
    """One Link of the stock humanoid, and how this repo builds it from the VisualRig."""

    link: str
    parent: str | None
    joint: CanonicalJoint | None
    """The CanonicalJoint that moves the Link. None for a hand, which a fixed joint holds."""
    joint_name: str | None
    """The stock humanoid's joint prim. None for the root."""
    kind: JointKind | None
    segment: str
    """Its mass fraction in the config."""
    shape: Shape
    child: str | None = None
    """The next Link along the limb, whose anchor ends this Link's segment."""


def _arm(side: str) -> tuple[LinkPlan, ...]:
    return (
        LinkPlan(
            f"{side}_upper_arm",
            "torso",
            CanonicalJoint(f"{side}_shoulder"),
            f"{side}_upper_arm",
            "spherical",
            "upper_arm",
            "capsule_to_child",
            f"{side}_lower_arm",
        ),
        LinkPlan(
            f"{side}_lower_arm",
            f"{side}_upper_arm",
            CanonicalJoint(f"{side}_elbow"),
            f"{side}_elbow",
            "revolute",
            "lower_arm",
            "capsule_to_child",
            f"{side}_hand",
        ),
        LinkPlan(
            f"{side}_hand",
            f"{side}_lower_arm",
            None,
            f"{side}_hand",
            "fixed",
            "hand",
            "sphere",
        ),
    )


def _leg(side: str) -> tuple[LinkPlan, ...]:
    return (
        LinkPlan(
            f"{side}_thigh",
            "pelvis",
            CanonicalJoint(f"{side}_hip"),
            f"{side}_thigh",
            "spherical",
            "thigh",
            "capsule_to_child",
            f"{side}_shin",
        ),
        LinkPlan(
            f"{side}_shin",
            f"{side}_thigh",
            CanonicalJoint(f"{side}_knee"),
            f"{side}_knee",
            "revolute",
            "shin",
            "capsule_to_child",
            f"{side}_foot",
        ),
        LinkPlan(
            f"{side}_foot",
            f"{side}_shin",
            CanonicalJoint(f"{side}_ankle"),
            f"{side}_foot",
            "spherical",
            "foot",
            "box_on_ground",
        ),
    )


STOCK_LINKS: Final = (
    LinkPlan("pelvis", None, CanonicalJoint.PELVIS, None, None, "pelvis", "capsule_across"),
    LinkPlan("torso", "pelvis", CanonicalJoint.ABDOMEN, "torso", "spherical", "torso", "box"),
    LinkPlan("head", "torso", CanonicalJoint.NECK, "head", "spherical", "head", "capsule_up"),
    *_arm("right"),
    *_arm("left"),
    *_leg("right"),
    *_leg("left"),
)
"""The stock humanoid's Links, in the order its USD lists them."""

ARTICULATION_ROOT: Final = "torso"
"""The stock humanoid's articulation root, which the stock task writes the root pose to."""

MIN_LINK_VERTICES: Final = 20
"""A Collider fitted to fewer vertices than this would not describe the Link."""
HINGE_AXIS: Final = g.unit(g.cross(FORWARD, DOWN))
"""A knee or elbow turns about the Link's left, +y, as the stock humanoid's do."""
STRAIGHT_RAD: Final = 1e-7
"""A rest bend under this is rounding, and leaves the twist that would follow it undefined."""
MAX_REST_TWIST_RAD: Final = math.radians(45)
"""How far an upper arm or thigh may twist about itself to put the rest pose's elbow or knee bend
in the hinge's plane. Guessed. The VisualRig needs 2.6 deg at the hips and 0 at the shoulders."""
MIN_COLLIDER_SIZE_M: Final = 0.005
"""Shrinking a Collider to clear its neighbours may not take a radius or half extent below
this. A Link that needs more has a Collider in the wrong place."""


@dataclass(frozen=True)
class LinkFit:
    """What fitting found for one Link, for the report."""

    link: str
    vertices: int
    shrunk_m: float
    """How much the Collider gave up to clear the non-adjacent ones: radius, or the largest
    half extent change of a box."""


def turn(point: tuple[float, float, float]) -> g.Vector:
    """The VisualRig faces -y and has its left at +x. Turned a quarter turn about z, it faces
    +x with its left at +y, as the stock humanoid does."""
    x, y, z = point
    return (-y, x, z)


def build_proxy(
    skeleton: VisualSkeleton,
    bone_map: BoneMap,
    vertices: DominantVertices,
    config: ProxyConfig,
) -> tuple[PhysicsProxySpec, tuple[LinkFit, ...]]:
    anchors = _anchors(skeleton, bone_map, config)
    rotations = _rest_rotations(anchors, config)
    origins = _zero_origins(anchors, rotations)
    rest = {plan.link: (anchors[plan.link], rotations[plan.link]) for plan in STOCK_LINKS}
    points = {
        link: [g.rotate_by(g.conjugate(rotations[link]), g.sub(p, anchors[link])) for p in located]
        for link, located in _link_vertices(skeleton, bone_map, vertices, config).items()
    }
    ends = {
        plan.link: g.sub(origins[plan.child], origins[plan.link]) if plan.child else g.ORIGIN
        for plan in STOCK_LINKS
    }
    fitted = {
        plan.link: _fit(plan, g.ORIGIN, ends[plan.link], points[plan.link], config)
        for plan in STOCK_LINKS
    }
    placed = _clear(fitted, rest, config.rest_clearance_m)
    # The published fractions are rounded and sum to 0.9999. The total is what the config declares.
    fraction_sum = sum(config.mass_fractions[plan.segment] for plan in STOCK_LINKS)
    links: list[Link] = []
    for plan in STOCK_LINKS:
        collider = placed[plan.link]
        mass = config.total_mass_kg * config.mass_fractions[plan.segment] / fraction_sum
        center, inertia = _mass_properties(collider, mass)
        turn_from_parent = (
            g.IDENTITY
            if plan.parent is None
            else g.quat_multiply(g.conjugate(rotations[plan.parent]), rotations[plan.link])
        )
        links.append(
            Link(
                name=plan.link,
                parent=plan.parent,
                origin=origins[plan.link],
                joint=None
                if plan.kind is None
                else _joint(plan, ends[plan.link], turn_from_parent, config),
                mass=mass,
                center_of_mass=center,
                inertia=inertia,
                collider=collider,
            )
        )
    spec = PhysicsProxySpec(
        source=skeleton.source,
        source_sha256=skeleton.source_sha256,
        links=tuple(links),
        articulation_root=ARTICULATION_ROOT,
        self_collisions=config.self_collisions,
        solver_position_iterations=config.solver_position_iterations,
        contact_offset_m=config.contact_offset_m,
    )
    spec = scaled_drives(spec, config)
    fits = tuple(
        LinkFit(
            link=plan.link,
            vertices=len(points[plan.link]),
            shrunk_m=_shrinkage(fitted[plan.link], placed[plan.link]),
        )
        for plan in STOCK_LINKS
    )
    return spec, fits


def _rest_rotations(anchors: dict[str, g.Vector], config: ProxyConfig) -> dict[str, g.Quaternion]:
    """Each Link frame's rotation from the zero pose to the rest pose, in the world.

    The trunk turns its neck-over-abdomen line onto the VisualRig's, and each arm and leg turns
    its two segments onto the VisualRig's exactly: the upper segment by its direction and the
    twist that puts the lower one in the hinge's plane, the lower one by the hinge. The pelvis,
    head and feet keep the world axes at rest, upright, level and flat, and a hand rides on its
    forearm."""
    rotations: dict[str, g.Quaternion] = {
        "pelvis": g.IDENTITY,
        "head": g.IDENTITY,
        "torso": g.between(UP, g.sub(anchors["head"], anchors["torso"])),
    }
    for side in ("right", "left"):
        for upper, lower, end, hinge in (
            ("upper_arm", "lower_arm", "hand", "elbow"),
            ("thigh", "shin", "foot", "knee"),
        ):
            settings = config.joints[CanonicalJoint(f"{side}_{hinge}")]
            flexion = 1 if abs(settings.upper_deg[0]) > abs(settings.lower_deg[0]) else -1
            first, second, third = (anchors[f"{side}_{name}"] for name in (upper, lower, end))
            turned, angle = _hinged(
                g.sub(second, first), g.sub(third, second), flexion, f"{side}_{hinge}"
            )
            rotations[f"{side}_{upper}"] = turned
            rotations[f"{side}_{lower}"] = g.quat_multiply(
                turned, g.from_axis_angle(HINGE_AXIS, angle)
            )
        rotations[f"{side}_hand"] = rotations[f"{side}_lower_arm"]
        rotations[f"{side}_foot"] = g.IDENTITY
    return rotations


def _hinged(
    upper: g.Vector, lower: g.Vector, flexion: int, hinge: str
) -> tuple[g.Quaternion, float]:
    """The upper segment's rotation from hanging straight down, and the hinge angle, that put two
    segments of a limb along `upper` and `lower`. The hinge bends toward `flexion`'s side, and
    the upper segment twists about itself to bring the bend into the hinge's plane. A bend that
    needs more than MAX_REST_TWIST_RAD of twist is mostly sideways, which a hinge cannot make."""
    swing = g.between(DOWN, upper)
    seen = g.rotate_by(g.conjugate(swing), g.unit(lower))
    angle = flexion * math.atan2(math.hypot(seen[0], seen[1]), -seen[2])
    if abs(angle) < STRAIGHT_RAD:
        return swing, 0.0
    bent = g.rotate_by(g.from_axis_angle(HINGE_AXIS, angle), DOWN)
    twist = math.remainder(math.atan2(seen[1], seen[0]) - math.atan2(bent[1], bent[0]), math.tau)
    if abs(twist) > MAX_REST_TWIST_RAD:
        raise ValueError(
            f"{hinge}: the rest pose bends it {math.degrees(abs(angle)):.1f} deg, "
            f"{math.degrees(abs(twist)):.0f} deg away from the way it flexes, which a hinge about "
            "the Link's left cannot do"
        )
    return g.quat_multiply(swing, g.from_axis_angle(UP, twist)), angle


def _zero_origins(
    anchors: dict[str, g.Vector], rotations: dict[str, g.Quaternion]
) -> dict[str, g.Vector]:
    """Where each Link frame sits with every joint at zero and the pelvis where it rests."""
    origins: dict[str, g.Vector] = {}
    for plan in STOCK_LINKS:
        if plan.parent is None:
            origins[plan.link] = anchors[plan.link]
        else:
            offset = g.sub(anchors[plan.link], anchors[plan.parent])
            origins[plan.link] = g.add(
                origins[plan.parent], g.rotate_by(g.conjugate(rotations[plan.parent]), offset)
            )
    return origins


def _anchors(
    skeleton: VisualSkeleton, bone_map: BoneMap, config: ProxyConfig
) -> dict[str, g.Vector]:
    """Where each joint sits in the rest pose: the head of the bone that moves its Link."""
    return {
        link: turn(skeleton.bone(bone).head)
        for link, bone in anchor_bones(bone_map, config).items()
    }


def anchor_bones(bone_map: BoneMap, config: ProxyConfig) -> dict[str, str]:
    """By Link: the bone whose head is the Link's origin. The BoneMap's bone for a Link a
    CanonicalJoint moves, the configured hand bone for a hand."""
    bones: dict[str, str] = {}
    for plan in STOCK_LINKS:
        if plan.joint is None:
            bones[plan.link] = (
                config.hand_bones.left if plan.link.startswith("left_") else config.hand_bones.right
            )
            continue
        mapped = bone_map.bone_of(plan.joint)
        if mapped is None:
            raise ValueError(f"no bone is mapped to {plan.joint.value}")
        bones[plan.link] = mapped
    return bones


def moves_locally(name: str, bones: dict[str, Bone], bone_map: BoneMap) -> bool:
    """Whether the bone's pose relative to its parent can change: a motion drives it, the
    SourceAsset simulates it, or it copies a bone that moves."""
    bone = bones[name]
    if name in bone_map.joints or bone.simulated:
        return True
    return (
        bone.copies is not None
        and bone.copies.influence != 0
        and moves_locally(bone.copies.bone, bones, bone_map)
    )


def rigid_carrier(name: str, bones: dict[str, Bone], bone_map: BoneMap) -> CanonicalJoint | None:
    """The CanonicalJoint the bone rides on rigidly, or None. A bone rides rigidly when nothing
    between it and that joint's bone moves on its own: no SecondaryMotion, and no partial copy
    of a bone that moves. A full copy rides with the bone it copies."""
    joint = bone_map.joints.get(name)
    if joint is not None:
        return joint
    bone = bones[name]
    if bone.simulated:
        return None
    copies = bone.copies
    if copies is not None and copies.influence != 0:
        if copies.influence == 1 and copies.rotation:
            return rigid_carrier(copies.bone, bones, bone_map)
        if moves_locally(copies.bone, bones, bone_map):
            return None
    return None if bone.parent is None else rigid_carrier(bone.parent, bones, bone_map)


def _descends_from(name: str, ancestor: str, bones: dict[str, Bone]) -> bool:
    current: str | None = name
    while current is not None:
        if current == ancestor:
            return True
        current = bones[current].parent
    return False


def _link_vertices(
    skeleton: VisualSkeleton, bone_map: BoneMap, vertices: DominantVertices, config: ProxyConfig
) -> dict[str, list[g.Vector]]:
    """The vertices each Link's Collider is fitted to, in the rest pose: those whose dominant
    bone rides rigidly on the Link's joint. A hand takes the ones at or below its wrist bone."""
    bones = {bone.name: bone for bone in skeleton.bones}
    links = {plan.joint: plan.link for plan in STOCK_LINKS if plan.joint is not None}
    wrists = {"left": config.hand_bones.left, "right": config.hand_bones.right}
    points: dict[str, list[g.Vector]] = {plan.link: [] for plan in STOCK_LINKS}
    for bone, located in vertices.by_bone.items():
        joint = rigid_carrier(bone, bones, bone_map)
        if joint is None:
            continue
        link = links[joint]
        side = joint.value.partition("_")[0]
        if joint.value.endswith("_elbow") and _descends_from(bone, wrists[side], bones):
            link = f"{side}_hand"
        points[link].extend(turn(point) for point in located)
    for link, located in points.items():
        if len(located) < MIN_LINK_VERTICES:
            raise ValueError(
                f"{link} rides on {len(located)} vertices, fewer than {MIN_LINK_VERTICES}"
            )
    return points


def _fit(
    plan: LinkPlan, origin: g.Vector, child: g.Vector, points: list[g.Vector], config: ProxyConfig
) -> Collider:
    """The Collider in the Link frame, fitted to the vertices given in that frame."""
    q = config.radius_quantile
    low, high = config.extent_quantiles
    if plan.shape == "capsule_to_child":
        radius = g.quantile((g.point_segment_distance(p, origin, child) for p in points), q)
        return _capsule(origin, g.sub(child, origin), 0.0, g.norm(g.sub(child, origin)), radius)
    if plan.shape in ("capsule_across", "capsule_up"):
        axis: g.Vector = (0.0, 1.0, 0.0) if plan.shape == "capsule_across" else (0.0, 0.0, 1.0)
        center = g.mean(points)
        along = [g.dot(g.sub(p, center), axis) for p in points]
        radius = g.quantile(
            (
                g.norm(g.sub(g.sub(p, center), g.scale(axis, t)))
                for p, t in zip(points, along, strict=True)
            ),
            q,
        )
        return _capsule(center, axis, g.quantile(along, low), g.quantile(along, high), radius)
    if plan.shape == "sphere":
        center = g.mean(points)
        return Sphere(
            center=center, radius=g.quantile((g.norm(g.sub(p, center)) for p in points), q)
        )
    lows = [g.quantile((p[i] for p in points), low) for i in range(3)]
    highs = [g.quantile((p[i] for p in points), high) for i in range(3)]
    if plan.shape == "box_on_ground":
        lows[2] = min(p[2] for p in points)
    return Box(
        center=g.scale(g.add(tuple(lows), tuple(highs)), 0.5),  # pyright: ignore[reportArgumentType]
        half_extents=tuple((h - lo) / 2 for lo, h in zip(lows, highs, strict=True)),  # pyright: ignore[reportArgumentType]
    )


def _capsule(
    base: g.Vector, direction: g.Vector, start: float, end: float, radius: float
) -> Capsule:
    """A capsule along `direction` from `base`, whose caps end at `start` and `end` along it."""
    axis = g.unit(direction)
    first, last = start + radius, end - radius
    if first > last:
        first = last = (start + end) / 2
    return Capsule(
        start=g.add(base, g.scale(axis, first)), end=g.add(base, g.scale(axis, last)), radius=radius
    )


def _clear(
    colliders: dict[str, Collider], rest: dict[str, g.Pose], clearance: float
) -> dict[str, Collider]:
    """Shrink Colliders until every non-adjacent pair is at least `clearance` apart in the rest
    pose: round shapes give up radius, two boxes give up their facing sides."""
    parents = {plan.link: plan.parent for plan in STOCK_LINKS}
    pairs = [
        (a, b)
        for index, a in enumerate(parents)
        for b in list(parents)[index + 1 :]
        if parents[a] != b and parents[b] != a
    ]
    shrunk = dict(colliders)

    def gap(a: str, b: str) -> float:
        return collider_distance(place(shrunk[a], rest[a]), place(shrunk[b], rest[b]))

    for _ in range(10 * len(pairs)):
        distance, a, b = min((gap(a, b), a, b) for a, b in pairs)
        need = clearance - distance
        if need <= 0:
            return shrunk
        shrunk[a], shrunk[b] = _separate(shrunk[a], rest[a], shrunk[b], rest[b], need * 1.0001)
        for name in (a, b):
            if _smallest_size(shrunk[name]) < MIN_COLLIDER_SIZE_M:
                other = a if name == b else b
                raise ValueError(
                    f"{name}'s Collider would shrink below {MIN_COLLIDER_SIZE_M * 1000:g} mm "
                    f"to clear {other}'s"
                )
    raise ValueError("Colliders still overlap after shrinking them")


def _separate(
    a: Collider, pose_a: g.Pose, b: Collider, pose_b: g.Pose, need: float
) -> tuple[Collider, Collider]:
    if isinstance(a, Box) and isinstance(b, Box):
        return _part_boxes(a, pose_a, b, pose_b, need)
    if isinstance(a, Box):
        return a, _shrink(b, need)
    if isinstance(b, Box):
        return _shrink(a, need), b
    return _shrink(a, need / 2), _shrink(b, need / 2)


def _shrink(collider: Collider, by: float) -> Collider:
    assert not isinstance(collider, Box)
    return collider.model_copy(update={"radius": collider.radius - by})


def _part_boxes(a: Box, pose_a: g.Pose, b: Box, pose_b: g.Pose, need: float) -> tuple[Box, Box]:
    """Move the facing sides of two boxes apart, half each, along the axis they overlap least.
    The two Link frames must share their axes in the rest pose, as both feet do."""
    if g.rotation_angle(pose_a[1], pose_b[1]) > 1e-9:
        raise ValueError("two boxes turned against each other in the rest pose overlap")
    common = g.conjugate(pose_a[1])
    centre_a = g.rotate_by(common, g.transform(pose_a, a.center))
    centre_b = g.rotate_by(common, g.transform(pose_b, b.center))
    low_a, high_a = g.sub(centre_a, a.half_extents), g.add(centre_a, a.half_extents)
    low_b, high_b = g.sub(centre_b, b.half_extents), g.add(centre_b, b.half_extents)
    gaps = [max(low_b[i] - high_a[i], low_a[i] - high_b[i]) for i in range(3)]
    axis = max(range(3), key=lambda i: gaps[i])
    sign = 1.0 if centre_a[axis] < centre_b[axis] else -1.0

    def moved(box: Box, toward: float) -> Box:
        center = list(box.center)
        half = list(box.half_extents)
        half[axis] -= need / 4
        center[axis] -= toward * need / 4
        return Box(
            center=(center[0], center[1], center[2]), half_extents=(half[0], half[1], half[2])
        )

    return moved(a, sign), moved(b, -sign)


def _smallest_size(collider: Collider) -> float:
    return min(collider.half_extents) if isinstance(collider, Box) else collider.radius


def _shrinkage(fitted: Collider, placed: Collider) -> float:
    if isinstance(fitted, Box) and isinstance(placed, Box):
        return max(f - p for f, p in zip(fitted.half_extents, placed.half_extents, strict=True))
    assert not isinstance(fitted, Box)
    assert not isinstance(placed, Box)
    return fitted.radius - placed.radius


def _mass_properties(collider: Collider, mass: float) -> tuple[g.Vector, Inertia]:
    """Centre of mass and inertia of a solid of uniform density filling the Collider. The mass
    comes from the segment fraction, not from the Collider's volume."""
    if isinstance(collider, Sphere):
        moment = 0.4 * mass * collider.radius**2
        return collider.center, Inertia(ixx=moment, iyy=moment, izz=moment, ixy=0, ixz=0, iyz=0)
    if isinstance(collider, Box):
        a, b, c = (2 * half for half in collider.half_extents)
        return collider.center, Inertia(
            ixx=mass * (b * b + c * c) / 12,
            iyy=mass * (a * a + c * c) / 12,
            izz=mass * (a * a + b * b) / 12,
            ixy=0,
            ixz=0,
            iyz=0,
        )
    radius, length = collider.radius, g.norm(g.sub(collider.end, collider.start))
    cylinder = math.pi * radius**2 * length
    caps = 4 / 3 * math.pi * radius**3
    m_cylinder, m_caps = mass * cylinder / (cylinder + caps), mass * caps / (cylinder + caps)
    axial = m_cylinder * radius**2 / 2 + m_caps * 0.4 * radius**2
    across = m_cylinder * (radius**2 / 4 + length**2 / 12) + m_caps * (
        0.4 * radius**2 + length**2 / 4 + 3 * length * radius / 8
    )
    u = g.unit(g.sub(collider.end, collider.start)) if length > 0 else (0.0, 0.0, 1.0)
    m = [[across * (i == j) + (axial - across) * u[i] * u[j] for j in range(3)] for i in range(3)]
    center = g.scale(g.add(collider.start, collider.end), 0.5)
    return center, Inertia(
        ixx=m[0][0], iyy=m[1][1], izz=m[2][2], ixy=m[0][1], ixz=m[0][2], iyz=m[1][2]
    )


def scaled_drives(spec: PhysicsProxySpec, config: ProxyConfig) -> PhysicsProxySpec:
    """Each DOF's published drive, scaled from the stock humanoid to this body.

    - Effort limit: the published gear times this body's mass times leg length over the stock's,
      one ratio on every joint (user, 2026-11-30).
    - Leg gains, hips, knees and ankles: published times this body's weight moment m g h over the
      stock's, h the centre-of-mass height, so stiffness over m g h, the stance authority, is the
      stock's (user, 2026-11-30: scaled by moved inertia it came out 31 to 41% below on every leg
      DOF but ankle x, 19% below). Ankle x keeps this rule too: one rule for every leg DOF (user,
      2026-11-30, decision 3).
    - Every other DOF's gains: published times the inertia the DOF moves over the stock's, the
      Links it turns at the zero pose with armature included, so it keeps the stock's natural
      frequency and damping ratio.

    Stiffness and damping scale alike."""
    mass = sum(link.mass for link in spec.links)
    stock = config.stock
    effort_ratio = mass * leg_length(spec) / (stock.total_mass_kg * stock.leg_length_m)
    stance_ratio = mass * centre_of_mass_height(spec) / (stock.total_mass_kg * stock.com_height_m)
    moved = moved_inertias(spec)
    published = {
        dof: (joint, settings, inertia)
        for joint, settings in config.joints.items()
        for dof, inertia in zip(
            dof_names(joint, len(settings.lower_deg)),
            settings.stock_moved_inertia_kg_m2,
            strict=True,
        )
    }

    def scaled(dof: Dof) -> Dof:
        joint, settings, stock_inertia = published[dof.name]
        ratio = (
            stance_ratio
            if joint.is_leg
            else (moved[dof.name] + dof.armature) / (stock_inertia + dof.armature)
        )
        return dof.model_copy(
            update={
                "stiffness": settings.stiffness * ratio,
                "damping": settings.damping * ratio,
                "effort_limit": settings.gear * effort_ratio,
            }
        )

    links = tuple(
        link
        if link.joint is None
        else link.model_copy(
            update={
                "joint": link.joint.model_copy(
                    update={"dofs": tuple(scaled(dof) for dof in link.joint.dofs)}
                )
            }
        )
        for link in spec.links
    )
    return PhysicsProxySpec.model_validate(spec.model_dump() | {"links": links})


def dof_names(joint: CanonicalJoint, count: int) -> tuple[str, ...]:
    """The stock humanoid's DOF names of a joint: abdomen_x, _y, _z, or right_knee alone."""
    return (joint.value,) if count == 1 else tuple(f"{joint.value}_{axis}" for axis in "xyz")


def _joint(
    plan: LinkPlan,
    end: g.Vector,
    turn_from_parent: g.Quaternion,
    config: ProxyConfig,
) -> Joint:
    """`end` is the child's anchor in the Link frame at the zero pose, and `turn_from_parent`
    the Link frame's rotation in its parent's in the rest pose."""
    assert plan.kind is not None
    assert plan.joint_name is not None
    if plan.joint is None:
        return Joint(name=plan.joint_name, kind="fixed", dofs=())
    settings: JointConfig = config.joints[plan.joint]
    rest = g.rotation_vector(turn_from_parent)
    if plan.kind == "spherical":
        axes: list[tuple[str, g.Vector, float]] = [
            (f"{plan.joint.value}_{name}", axis, rest[index])
            for index, (name, axis) in enumerate(
                (("x", (1.0, 0.0, 0.0)), ("y", (0.0, 1.0, 0.0)), ("z", (0.0, 0.0, 1.0)))
            )
        ]
    else:
        # Forward crossed with the segment points to the Link's left, since the segment hangs
        # straight down at the zero pose: the stock humanoid's knee and elbow axis.
        axis = g.unit(g.cross(FORWARD, g.unit(end)))
        axes = [(plan.joint.value, axis, g.dot(rest, axis))]
    return Joint(
        name=plan.joint_name,
        kind=plan.kind,
        dofs=tuple(
            Dof(
                name=name,
                axis=axis,
                lower=radians_from_usd(lower),
                upper=radians_from_usd(upper),
                stiffness=settings.stiffness,
                damping=settings.damping,
                armature=settings.armature,
                effort_limit=None,
                rest=angle,
            )
            for (name, axis, angle), lower, upper in zip(
                axes, settings.lower_deg, settings.upper_deg, strict=True
            )
        ),
    )
