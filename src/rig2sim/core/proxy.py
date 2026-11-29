"""Generate the PhysicsProxySpec from the intake of the VisualRig and the config.

The PhysicsProxy has the stock humanoid's topology: its Link names, joint names and kinds, and
DOF names, so the stock task and the stock clip find what they look for. Its geometry is the
VisualRig's: joints sit at the heads of the bones the BoneMap names, turned to face +x, and each
Link's Collider is fitted to the vertices that ride rigidly on its joint. Its zero pose is the
VisualRig's rest pose, because the stock zero pose, arms straight down, would put this VisualRig's
forearms inside its hips.
"""

import itertools
import math
from dataclasses import dataclass
from typing import Final, Literal

from rig2sim.core import geometry as g
from rig2sim.core.bone_map import BoneMap, CanonicalJoint
from rig2sim.core.config import JointConfig, ProxyConfig
from rig2sim.core.mesh import DominantVertices
from rig2sim.core.proxy_spec import (
    FORWARD,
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
    box_corners,
    collider_distance,
)
from rig2sim.core.skeleton import Bone, VisualSkeleton
from rig2sim.core.units import angular_gain_from_usd, radians_from_usd

Shape = Literal[
    "capsule_to_child", "capsule_across", "capsule_up", "sphere", "box", "box_on_ground"
]
Limb = Literal["trunk", "arm", "leg"]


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
    limb: Limb
    """Its PD gains scale with this limb's length."""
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
            "arm",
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
            "arm",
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
            "arm",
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
            "leg",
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
            "leg",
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
            "leg",
        ),
    )


STOCK_LINKS: Final = (
    LinkPlan(
        "pelvis", None, CanonicalJoint.PELVIS, None, None, "pelvis", "capsule_across", "trunk"
    ),
    LinkPlan(
        "torso", "pelvis", CanonicalJoint.ABDOMEN, "torso", "spherical", "torso", "box", "trunk"
    ),
    LinkPlan(
        "head", "torso", CanonicalJoint.NECK, "head", "spherical", "head", "capsule_up", "trunk"
    ),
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
    points = _link_vertices(skeleton, bone_map, vertices, config)
    ends = {
        plan.link: anchors[plan.child] if plan.child else anchors[plan.link] for plan in STOCK_LINKS
    }
    fitted = {
        plan.link: _fit(plan, anchors[plan.link], ends[plan.link], points[plan.link], config)
        for plan in STOCK_LINKS
    }
    placed = _clear(fitted, config.rest_clearance_m)
    # The published fractions are rounded and sum to 0.9999. The total is what the config declares.
    fraction_sum = sum(config.mass_fractions[plan.segment] for plan in STOCK_LINKS)
    links: list[Link] = []
    for plan in STOCK_LINKS:
        origin = anchors[plan.link]
        collider = _local(placed[plan.link], origin)
        mass = config.total_mass_kg * config.mass_fractions[plan.segment] / fraction_sum
        center, inertia = _mass_properties(collider, mass)
        links.append(
            Link(
                name=plan.link,
                parent=plan.parent,
                origin=origin,
                joint=None
                if plan.kind is None
                else _joint(plan, origin, ends[plan.link], config, anchors),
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
    fits = tuple(
        LinkFit(
            link=plan.link,
            vertices=len(points[plan.link]),
            shrunk_m=_shrinkage(fitted[plan.link], placed[plan.link]),
        )
        for plan in STOCK_LINKS
    )
    return spec, fits


def _anchors(
    skeleton: VisualSkeleton, bone_map: BoneMap, config: ProxyConfig
) -> dict[str, g.Vector]:
    """Where each Link frame sits at rest: the head of the bone that moves it."""
    anchors: dict[str, g.Vector] = {}
    for plan in STOCK_LINKS:
        if plan.joint is None:
            bone = (
                config.hand_bones.left if plan.link.startswith("left_") else config.hand_bones.right
            )
        else:
            mapped = bone_map.bone_of(plan.joint)
            if mapped is None:
                raise ValueError(f"no bone is mapped to {plan.joint.value}")
            bone = mapped
        anchors[plan.link] = turn(skeleton.bone(bone).head)
    return anchors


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
    """The vertices each Link's Collider is fitted to: those whose dominant bone rides rigidly
    on the Link's joint. A hand takes the ones at or below its wrist bone."""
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
    """The Collider in the world, at rest."""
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


def _clear(colliders: dict[str, Collider], clearance: float) -> dict[str, Collider]:
    """Shrink Colliders until every non-adjacent pair is at least `clearance` apart: round shapes
    give up radius, two boxes give up their facing sides."""
    parents = {plan.link: plan.parent for plan in STOCK_LINKS}
    pairs = [
        (a, b)
        for index, a in enumerate(parents)
        for b in list(parents)[index + 1 :]
        if parents[a] != b and parents[b] != a
    ]
    placed = dict(colliders)
    for _ in range(10 * len(pairs)):
        distance, a, b = min((collider_distance(placed[a], placed[b]), a, b) for a, b in pairs)
        need = clearance - distance
        if need <= 0:
            return placed
        placed[a], placed[b] = _separate(placed[a], placed[b], need * 1.0001)
        for name in (a, b):
            if _smallest_size(placed[name]) < MIN_COLLIDER_SIZE_M:
                other = a if name == b else b
                raise ValueError(
                    f"{name}'s Collider would shrink below {MIN_COLLIDER_SIZE_M * 1000:g} mm "
                    f"to clear {other}'s"
                )
    raise ValueError("Colliders still overlap after shrinking them")


def _separate(a: Collider, b: Collider, need: float) -> tuple[Collider, Collider]:
    if isinstance(a, Box) and isinstance(b, Box):
        return _part_boxes(a, b, need)
    if isinstance(a, Box):
        return a, _shrink(b, need)
    if isinstance(b, Box):
        return _shrink(a, need), b
    return _shrink(a, need / 2), _shrink(b, need / 2)


def _shrink(collider: Collider, by: float) -> Collider:
    assert not isinstance(collider, Box)
    return collider.model_copy(update={"radius": collider.radius - by})


def _part_boxes(a: Box, b: Box, need: float) -> tuple[Box, Box]:
    """Move the facing sides of two boxes apart, half each, along the axis they overlap least."""
    (low_a, high_a), (low_b, high_b) = box_corners(a), box_corners(b)
    gaps = [max(low_b[i] - high_a[i], low_a[i] - high_b[i]) for i in range(3)]
    axis = max(range(3), key=lambda i: gaps[i])
    sign = 1.0 if a.center[axis] < b.center[axis] else -1.0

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


def _local(collider: Collider, origin: g.Vector) -> Collider:
    if isinstance(collider, Capsule):
        return collider.model_copy(
            update={"start": g.sub(collider.start, origin), "end": g.sub(collider.end, origin)}
        )
    return collider.model_copy(update={"center": g.sub(collider.center, origin)})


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


def limb_length(limb: Limb, side: str, anchors: dict[str, g.Vector]) -> float:
    """Between joint anchors: hip to knee to ankle, shoulder to elbow to wrist, or the midpoint
    of the hips to the neck."""

    def span(*links: str) -> float:
        return sum(g.norm(g.sub(anchors[b], anchors[a])) for a, b in itertools.pairwise(links))

    if limb == "leg":
        return span(f"{side}_thigh", f"{side}_shin", f"{side}_foot")
    if limb == "arm":
        return span(f"{side}_upper_arm", f"{side}_lower_arm", f"{side}_hand")
    hips = g.scale(g.add(anchors["left_thigh"], anchors["right_thigh"]), 0.5)
    return g.norm(g.sub(anchors["head"], hips))


def gain_scale(limb: Limb, side: str, anchors: dict[str, g.Vector], config: ProxyConfig) -> float:
    """Inferred: the stock humanoid's PD gains times the ratio of mass times limb length, so a
    gain holds the same share of this body's weight over the same share of its limb."""
    stock = config.stock
    stock_length = {
        "leg": stock.leg_length_m,
        "arm": stock.arm_length_m,
        "trunk": stock.trunk_length_m,
    }[limb]
    return (config.total_mass_kg / stock.total_mass_kg) * (
        limb_length(limb, side, anchors) / stock_length
    )


def _joint(
    plan: LinkPlan,
    origin: g.Vector,
    child: g.Vector,
    config: ProxyConfig,
    anchors: dict[str, g.Vector],
) -> Joint:
    assert plan.kind is not None
    assert plan.joint_name is not None
    if plan.joint is None:
        return Joint(name=plan.joint_name, kind="fixed", dofs=())
    settings: JointConfig = config.joints[plan.joint]
    side = "left" if plan.link.startswith("left_") else "right"
    factor = gain_scale(plan.limb, side, anchors, config)
    if plan.kind == "spherical":
        axes: list[tuple[str, g.Vector]] = [
            (f"{plan.joint.value}_x", (1.0, 0.0, 0.0)),
            (f"{plan.joint.value}_y", (0.0, 1.0, 0.0)),
            (f"{plan.joint.value}_z", (0.0, 0.0, 1.0)),
        ]
    else:
        # Forward crossed with the segment points to the Link's left when the segment hangs
        # down, which is the stock humanoid's knee and elbow axis.
        axes = [(plan.joint.value, g.unit(g.cross(FORWARD, g.unit(g.sub(child, origin)))))]
    return Joint(
        name=plan.joint_name,
        kind=plan.kind,
        dofs=tuple(
            Dof(
                name=name,
                axis=axis,
                lower=radians_from_usd(lower),
                upper=radians_from_usd(upper),
                stiffness=angular_gain_from_usd(settings.stiffness) * factor,
                damping=angular_gain_from_usd(settings.damping) * factor,
                armature=settings.armature,
                effort_limit=None,
            )
            for (name, axis), lower, upper in zip(
                axes, settings.lower_deg, settings.upper_deg, strict=True
            )
        ),
    )
