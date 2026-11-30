"""Bake: a motion of the PhysicsProxy onto the VisualRig (M5, user, 2026-11-30).

The Bake reads Link world poses, never DOF values. A Link's motion in a frame is its pose there
composed with the inverse of its rest pose, turned into the VisualRig's frame. The VisualRig's root
bone carries the pelvis Link's motion, and each other CanonicalJoint bone turns by its Link's
motion relative to its parent Link's. Every other bone keeps its rest pose relative to its parent:
hands, fingers, head and toes ride rigidly on their Link, as intake planned
(core/proxy.py rigid_carrier), and the VisualRig's own constraints move the bones that copy
another, such as its D bones. The leg IK is muted for the Bake so that it cannot override the keys
(blender/bake.py).

LEAD_IN_FRAMES come before the clip, so that SecondaryMotion settles before the clip's first
frame: the rest pose standing where the first frame stands, a blend into the first frame's pose,
then that pose held.

verify builds a BakePlan, blender/bake.py keys it and writes BakeMeasurements, and `bake_checks`
judges them.
"""

import itertools
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveInt

from rig2sim.core import geometry as g
from rig2sim.core.bone_map import BoneMap, CanonicalJoint
from rig2sim.core.config import Config, ProxyConfig
from rig2sim.core.intake import Check, classify_bones, foot_bones
from rig2sim.core.mesh import DominantVertices, MeshStatistics
from rig2sim.core.motion import (
    Clip,
    joint_steps,
    poses_of,
    sole_corner_heights,
    sole_heights,
)
from rig2sim.core.proxy import STOCK_LINKS, anchor_bones
from rig2sim.core.proxy_spec import UP, PhysicsProxySpec, rest_poses
from rig2sim.core.skeleton import VisualSkeleton
from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    BAKE_DIRECTION_TOLERANCE_RAD,
    BAKE_REST_ANGLE_TOLERANCE_RAD,
    BAKE_REST_POSITION_TOLERANCE_M,
    CONTACT_SOLE_HEIGHT_M,
    GROUND_TOLERANCE_M,
    MOTION_STEP_EXCESS_RAD,
)

ROOT_LINK: Final = "pelvis"
TURN: Final[g.Pose] = (g.ORIGIN, g.from_axis_angle(UP, math.pi / 2))
"""From the VisualRig's frame to the PhysicsProxy's: core/proxy.py `turn` as a pose."""
FACING: Final[g.Vector] = (0.0, -1.0, 0.0)
"""Where the VisualRig faces at rest."""

RENDER_FRAMES: Final = 300
RENDER_FPS: Final = 30
"""CONTRACT.md M5: the clip is 300 frames at 30 fps."""
LEAD_IN_REST: Final = 15
LEAD_IN_BLEND: Final = 45
LEAD_IN_HOLD: Final = 30
LEAD_IN_FRAMES: Final = LEAD_IN_REST + LEAD_IN_BLEND + LEAD_IN_HOLD
"""Guessed, then measured once: at the end of this lead-in into the M4 Rollout the fastest rigid
body of her hair and skirt moved at 0.04 m/s."""

CAMERA_OFFSET_M: Final[g.Vector] = (2.6, -2.6, 0.5)
"""From the torso, front left of a VisualRig facing -y: blender/replay.py's offset turned back
into the VisualRig's frame. The camera keeps it turned to where the first frame faces, so a turn
of the body shows as a turn."""
CAMERA_SMOOTHING_FRAMES: Final = 15
CAMERA_TARGET_DROP_M: Final = 0.25
CAMERA_MIN_TARGET_HEIGHT_M: Final = 0.6
"""As blender/replay.py: the camera follows the torso averaged over this many frames each side,
and looks at a point this far below it, never lower than the minimum."""

Motions = dict[str, g.Pose]
Key = g.Pose
"""A pose bone's matrix_basis: location in the bone's rest frame, then rotation."""


class KeyedBone(Frozen):
    bone: str
    link: str
    parent_link: str | None
    """None for the root bone, which carries its Link in the world and is keyed with location as
    well as rotation."""


class Segment(Frozen):
    """A limb segment, from a Link's origin to the next Link's along the limb."""

    link: str
    child: str
    start_bone: str
    end_bone: str
    """The bones whose heads are the two origins on the VisualRig, measured on the bones the mesh
    follows: a bone's deforming full copy where it has one, such as a D bone."""


class CopyError(Frozen):
    """How far a bone that copies another moved differently from it, over the frames."""

    bone: str
    source: str
    position_m: NonNegativeFloat
    angle_rad: NonNegativeFloat
    frame: NonNegativeInt


class BakePlan(Frozen):
    """What blender/bake.py keys and measures. The VisualRig's frame, metres, XYZW."""

    clip: str
    fps: PositiveInt
    lead_in: NonNegativeInt
    keyed: tuple[KeyedBone, ...]
    keys: tuple[tuple[Key, ...], ...]
    """Frame by frame, the lead-in first: a key for each keyed bone, in order."""
    rest_keys: tuple[Key, ...] | None
    """The keys of the PhysX rest frame, when the clip comes with one."""
    measured_bones: tuple[str, ...]
    """Bones whose heads blender/bake.py reports in every frame: the segments' ends."""
    copies: tuple[tuple[str, str], ...]
    """Each bone that fully copies a keyed bone, with the bone it copies."""
    foot_bones: dict[str, tuple[str, ...]]
    """By side: the bones whose vertices are that foot (core/intake.py foot_bones)."""
    camera: tuple[tuple[g.Vector, g.Vector], ...]
    """For each clip frame: where the camera stands, and the point it looks at."""


class BakeMeasurements(Frozen):
    """What blender/bake.py found on the VisualRig after keying a BakePlan."""

    muted: tuple[str, ...]
    """'bone: constraint' for each constraint the Bake muted."""
    active_ik: tuple[str, ...]
    """IK constraints on once MMD Tools has built the rig and baked its rigid bodies. None may
    be: they would override the keys."""
    rest_position_error_m: NonNegativeFloat | None
    rest_angle_error_rad: NonNegativeFloat | None
    rest_worst_bone: str | None
    """With the rest keys applied: the largest distance of a bone's head from its rest place and
    the largest angle of a bone from its rest orientation, over every bone."""
    rotations: tuple[tuple[g.Quaternion, ...], ...]
    """Frame by frame, each keyed bone's rotation read back from the keyed action."""
    heads: tuple[tuple[g.Vector, ...], ...]
    """Frame by frame, the head of each of the plan's measured bones, in the world."""
    copies: tuple[CopyError, ...]
    foot_lowest_m: dict[str, tuple[float, ...]]
    """By side, frame by frame: the height of the lowest vertex of that foot."""
    rendered_frames: NonNegativeInt
    rendered_fps: NonNegativeFloat
    """Read back from the rendered clip file."""


def to_visual(motion: g.Pose) -> g.Pose:
    return g.compose(g.inverse(TURN), g.compose(motion, TURN))


def link_motions(poses: Mapping[str, g.Pose], rest: Mapping[str, g.Pose]) -> Motions:
    """Each Link's motion from rest, in the VisualRig's frame."""
    return {name: to_visual(g.compose(poses[name], g.inverse(pose))) for name, pose in rest.items()}


def clip_motions(clip: Clip, rest: Mapping[str, g.Pose], frames: int) -> list[Motions]:
    return [link_motions(poses_of(clip, frame), rest) for frame in range(frames)]


def heading(rotation: g.Quaternion) -> float:
    """How far a rotation turns the VisualRig's facing direction about z, in radians."""
    forward = g.rotate_by(rotation, FACING)
    turned = math.atan2(forward[1], forward[0]) - math.atan2(FACING[1], FACING[0])
    return math.atan2(math.sin(turned), math.cos(turned))


def lead_in(first: Motions, rest_root: g.Vector) -> list[Motions]:
    """LEAD_IN_FRAMES frames of motion from the rest pose into `first`, a clip's first frame.
    `rest_root` is the root Link's origin at rest, in the VisualRig's frame. The rest pose stands
    on the ground below where the first frame's root Link is, turned to its heading."""
    root = first[ROOT_LINK]
    turn = g.from_axis_angle(UP, heading(root[1]))
    reached, turned = g.transform(root, rest_root), g.rotate_by(turn, rest_root)
    place: g.Pose = ((reached[0] - turned[0], reached[1] - turned[1], 0.0), turn)
    frames: list[Motions] = []
    for frame in range(LEAD_IN_FRAMES):
        share = min(max((frame - LEAD_IN_REST) / LEAD_IN_BLEND, 0.0), 1.0)
        share = share * share * (3 - 2 * share)
        frames.append(
            {
                name: g.compose(place, _partial(g.compose(g.inverse(place), motion), share))
                for name, motion in first.items()
            }
        )
    return frames


def _partial(motion: g.Pose, share: float) -> g.Pose:
    """That share of the motion's translation and of its turn."""
    return (
        g.scale(motion[0], share),
        g.from_rotation_vector(g.scale(g.rotation_vector(motion[1]), share)),
    )


def keyed_bones(skeleton: VisualSkeleton, bone_map: BoneMap) -> tuple[KeyedBone, ...]:
    """The root bone, which carries the pelvis, then each Link's CanonicalJoint bone."""
    pelvis = bone_map.bone_of(CanonicalJoint.PELVIS)
    if pelvis is None:
        raise ValueError("no bone is mapped to the pelvis")
    root = pelvis
    while (parent := skeleton.bone(root).parent) is not None:
        root = parent
    keyed = [KeyedBone(bone=root, link=ROOT_LINK, parent_link=None)]
    for plan in STOCK_LINKS:
        if plan.joint is None or plan.parent is None:
            continue
        bone = bone_map.bone_of(plan.joint)
        if bone is None:
            raise ValueError(f"no bone is mapped to {plan.joint.value}")
        keyed.append(KeyedBone(bone=bone, link=plan.link, parent_link=plan.parent))
    return tuple(keyed)


def bone_keys(
    skeleton: VisualSkeleton, keyed: Sequence[KeyedBone], motions: Motions
) -> tuple[Key, ...]:
    """A key for each keyed bone. The bones between a keyed bone and its parent Link's keep
    their rest pose, so the parent bone has the parent Link's motion. A joint bone turns about
    its head, the joint's anchor, so it takes rotation only."""
    keys: list[Key] = []
    for entry in keyed:
        bone = skeleton.bone(entry.bone)
        rest: g.Pose = (bone.head, bone.rotation)
        relative = (
            motions[entry.link]
            if entry.parent_link is None
            else g.compose(g.inverse(motions[entry.parent_link]), motions[entry.link])
        )
        location, rotation = g.compose(g.inverse(rest), g.compose(relative, rest))
        keys.append((location if entry.parent_link is None else g.ORIGIN, rotation))
    return tuple(keys)


def continuous(frames: Sequence[tuple[Key, ...]]) -> tuple[tuple[Key, ...], ...]:
    """The same keys, each rotation on the side of the sphere of its previous frame's, so that
    Blender's interpolation between frames takes the short way."""
    out: list[tuple[Key, ...]] = []
    for keys in frames:
        if out:
            keys = tuple(
                (location, rotation if _dot(rotation, before[1]) >= 0 else _negated(rotation))
                for (location, rotation), before in zip(keys, out[-1], strict=True)
            )
        out.append(keys)
    return tuple(out)


def _dot(a: g.Quaternion, b: g.Quaternion) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _negated(q: g.Quaternion) -> g.Quaternion:
    return (-q[0], -q[1], -q[2], -q[3])


def segments(
    skeleton: VisualSkeleton, bone_map: BoneMap, config: ProxyConfig
) -> tuple[Segment, ...]:
    anchors = anchor_bones(bone_map, config)
    return tuple(
        Segment(
            link=plan.link,
            child=plan.child,
            start_bone=_deforming(skeleton, anchors[plan.link]),
            end_bone=_deforming(skeleton, anchors[plan.child]),
        )
        for plan in STOCK_LINKS
        if plan.child is not None
    )


def _full_copies(skeleton: VisualSkeleton) -> dict[str, str]:
    """By bone: the bone it copies fully, rotation included."""
    return {
        bone.name: bone.copies.bone
        for bone in skeleton.bones
        if bone.copies is not None and bone.copies.influence == 1 and bone.copies.rotation
    }


def _deforming(skeleton: VisualSkeleton, name: str) -> str:
    copies = _full_copies(skeleton)
    return next(
        (bone.name for bone in skeleton.bones if bone.deform and copies.get(bone.name) == name),
        name,
    )


def copied_keyed_bones(
    skeleton: VisualSkeleton, keyed: Sequence[KeyedBone]
) -> tuple[tuple[str, str], ...]:
    names = {entry.bone for entry in keyed}
    return tuple(
        (bone, source) for bone, source in _full_copies(skeleton).items() if source in names
    )


def camera_path(torso: Sequence[g.Vector], facing: float) -> tuple[tuple[g.Vector, g.Vector], ...]:
    """For each frame, where the camera stands and the point it looks at."""
    offset = g.rotate_by(g.from_axis_angle(UP, facing), CAMERA_OFFSET_M)
    path: list[tuple[g.Vector, g.Vector]] = []
    for index in range(len(torso)):
        centre = g.mean(
            torso[max(0, index - CAMERA_SMOOTHING_FRAMES) : index + CAMERA_SMOOTHING_FRAMES + 1]
        )
        target = (
            centre[0],
            centre[1],
            max(centre[2] - CAMERA_TARGET_DROP_M, CAMERA_MIN_TARGET_HEIGHT_M),
        )
        path.append((g.add(centre, offset), target))
    return tuple(path)


def plan_bake(
    name: str,
    clip: Clip,
    skeleton: VisualSkeleton,
    bone_map: BoneMap,
    config: ProxyConfig,
    spec: PhysicsProxySpec,
    mesh: MeshStatistics,
    rest_frame: Mapping[str, g.Pose] | None,
) -> BakePlan:
    """The BakePlan of every frame of `clip`, with the lead-in before it. `rest_frame` holds the
    Link poses the simulator gives at the default joint positions, when the clip comes with
    them."""
    keyed = keyed_bones(skeleton, bone_map)
    motions = planned_motions(clip, spec)
    torso = clip.body_names.index("torso")
    ends = [
        bone
        for segment in segments(skeleton, bone_map, config)
        for bone in (segment.start_bone, segment.end_bone)
    ]
    feet = foot_bones(mesh, classify_bones(skeleton, mesh, bone_map))
    return BakePlan(
        clip=name,
        fps=clip.fps,
        lead_in=LEAD_IN_FRAMES,
        keyed=keyed,
        keys=continuous([bone_keys(skeleton, keyed, motion) for motion in motions]),
        rest_keys=None
        if rest_frame is None
        else bone_keys(skeleton, keyed, link_motions(rest_frame, rest_poses(spec))),
        measured_bones=tuple(dict.fromkeys(ends)),
        copies=copied_keyed_bones(skeleton, keyed),
        foot_bones={
            "left": feet[CanonicalJoint.LEFT_ANKLE],
            "right": feet[CanonicalJoint.RIGHT_ANKLE],
        },
        camera=camera_path(
            [g.rotate_by(g.conjugate(TURN[1]), frame[torso]) for frame in clip.body_positions],
            heading(motions[LEAD_IN_FRAMES][ROOT_LINK][1]),
        ),
    )


def bake_arguments(source: str, config: Config, plan: Path, out: Path) -> list[str]:
    """What blender/bake.py is started with, after Blender's own arguments: the SourceAsset at the
    intake's scale, the BakePlan, and the config's rigid body world for the SecondaryMotion."""
    return [
        *("--source", source),
        *("--metres-per-mmd-unit", repr(config.intake.metres_per_mmd_unit)),
        *("--substeps-per-frame", str(config.secondary.substeps_per_frame)),
        *("--solver-iterations", str(config.secondary.solver_iterations)),
        *("--plan", str(plan), "--out", str(out)),
    ]


def planned_motions(clip: Clip, spec: PhysicsProxySpec) -> list[Motions]:
    """Each frame's Link motions as plan_bake keys them, the lead-in first."""
    rest = rest_poses(spec)
    motions = clip_motions(clip, rest, clip.frames)
    return lead_in(motions[0], g.rotate_by(g.conjugate(TURN[1]), rest[ROOT_LINK][0])) + motions


def proxy_poses(motions: Motions, spec: PhysicsProxySpec) -> dict[str, g.Pose]:
    """The Link poses in the PhysicsProxy's frame that these motions give."""
    return {
        name: g.compose(TURN, g.compose(motions[name], g.compose(g.inverse(TURN), pose)))
        for name, pose in rest_poses(spec).items()
    }


def bake_checks(
    plan: BakePlan,
    measured: BakeMeasurements,
    clip: Clip,
    reference: Clip,
    spec: PhysicsProxySpec,
    segments_of: Sequence[Segment],
    vertices: DominantVertices,
) -> tuple[Check, ...]:
    """`clip` holds the baked frames after the lead-in. `reference` is the ReferenceMotion, whose
    largest steps bound the Bake's. `vertices` are the VisualRig's at rest."""
    frames = _frames(plan, measured, clip)
    if frames.failures:
        return (frames,)
    checks = [frames, _ik_muted(measured), _keyed(plan, measured)]
    if plan.rest_keys is not None:
        checks.append(_rest(measured))
    checks += [
        _segment_directions(plan, measured, clip, segments_of),
        _copies(measured),
        _steps(plan, measured, reference),
        feet_near_ground(plan, measured, clip, spec, vertices),
    ]
    return tuple(checks)


def _frames(plan: BakePlan, measured: BakeMeasurements, clip: Clip) -> Check:
    wanted = plan.lead_in + clip.frames
    found = {
        "keys": len(plan.keys),
        "rotations read back": len(measured.rotations),
        "heads": len(measured.heads),
        **{f"{side} foot heights": len(values) for side, values in measured.foot_lowest_m.items()},
    }
    rates = {
        "clip": (clip.frames, clip.fps),
        "clip file": (measured.rendered_frames, measured.rendered_fps),
    }
    return Check(
        name="frame count",
        measured=f"{plan.lead_in} lead-in and {clip.frames} clip frames at {clip.fps} fps, "
        f"{len(plan.camera)} camera frames; the clip file holds {measured.rendered_frames} "
        f"frames at {measured.rendered_fps:g} fps",
        failures=tuple(
            f"{count} {what}, not {wanted}" for what, count in found.items() if count != wanted
        )
        + (
            ()
            if len(plan.camera) == clip.frames
            else (f"{len(plan.camera)} camera frames, not {clip.frames}",)
        )
        + tuple(
            f"the {what} has {frames} frames at {fps:g} fps, not {RENDER_FRAMES} at {RENDER_FPS}"
            for what, (frames, fps) in rates.items()
            if (frames, fps) != (RENDER_FRAMES, RENDER_FPS)
        ),
    )


def _ik_muted(measured: BakeMeasurements) -> Check:
    return Check(
        name="the rig's IK is off for the Bake",
        measured=f"muted {len(measured.muted)}: {', '.join(measured.muted)}",
        failures=tuple(f"{entry} is still on" for entry in measured.active_ik)
        + (() if measured.muted else ("no IK constraint was muted",)),
    )


def _keyed(plan: BakePlan, measured: BakeMeasurements) -> Check:
    worst = (0.0, "", 0)
    for frame, (keys, rotations) in enumerate(zip(plan.keys, measured.rotations, strict=True)):
        for entry, (_, wanted), found in zip(plan.keyed, keys, rotations, strict=True):
            angle = g.rotation_angle(wanted, found)
            if angle > worst[0]:
                worst = (angle, entry.bone, frame)
    return Check(
        name="every CanonicalJoint baked, every frame",
        measured=f"{len(plan.keyed)} bones keyed; a key read back differs by at most "
        f"{math.degrees(worst[0]):.2g} deg ({worst[1] or 'none'}, frame {worst[2]})",
        failures=()
        if worst[0] <= BAKE_REST_ANGLE_TOLERANCE_RAD
        else (f"{worst[1]} reads back {math.degrees(worst[0]):.3g} deg off at frame {worst[2]}",),
    )


def _rest(measured: BakeMeasurements) -> Check:
    position = measured.rest_position_error_m
    angle = measured.rest_angle_error_rad
    if position is None or angle is None:
        return Check(
            name="the rest frame bakes to the rest pose",
            measured="not measured",
            failures=("blender/bake.py measured no rest frame",),
        )
    failures: list[str] = []
    if position > BAKE_REST_POSITION_TOLERANCE_M:
        failures.append(f"a bone's head is {position * 1000:.3g} mm from its rest place")
    if angle > BAKE_REST_ANGLE_TOLERANCE_RAD:
        failures.append(f"a bone is turned {math.degrees(angle):.3g} deg from its rest pose")
    return Check(
        name="the PhysX rest frame bakes to the VisualRig's rest pose",
        measured=f"every bone within {position * 1000:.2g} mm and {math.degrees(angle):.2g} deg "
        f"(worst {measured.rest_worst_bone}), limits "
        f"{BAKE_REST_POSITION_TOLERANCE_M * 1000:g} mm and "
        f"{math.degrees(BAKE_REST_ANGLE_TOLERANCE_RAD):g} deg",
        failures=tuple(failures),
    )


def segment_angles(
    plan: BakePlan, measured: BakeMeasurements, clip: Clip, segments_of: Sequence[Segment]
) -> list[dict[str, float]]:
    """For each clip frame, by segment: the angle between the VisualRig's segment and the
    clip's, turned into the VisualRig's frame."""
    bones = {name: index for index, name in enumerate(plan.measured_bones)}
    links = {name: index for index, name in enumerate(clip.body_names)}
    angles: list[dict[str, float]] = []
    for frame in range(clip.frames):
        heads = measured.heads[plan.lead_in + frame]
        positions = clip.body_positions[frame]
        found: dict[str, float] = {}
        for segment in segments_of:
            on_rig = g.sub(heads[bones[segment.end_bone]], heads[bones[segment.start_bone]])
            on_clip = g.rotate_by(
                g.conjugate(TURN[1]),
                g.sub(positions[links[segment.child]], positions[links[segment.link]]),
            )
            found[segment.link] = math.atan2(
                g.norm(g.cross(on_rig, on_clip)), g.dot(on_rig, on_clip)
            )
        angles.append(found)
    return angles


def _segment_directions(
    plan: BakePlan, measured: BakeMeasurements, clip: Clip, segments_of: Sequence[Segment]
) -> Check:
    angles = segment_angles(plan, measured, clip, segments_of)
    worst = max(
        (
            (angle, link, frame)
            for frame, found in enumerate(angles)
            for link, angle in found.items()
        ),
        default=(0.0, "", 0),
    )
    return Check(
        name="limb segments on the VisualRig point as the clip's, every frame",
        measured=f"{len(segments_of)} segments over {len(angles)} frames, at most "
        f"{math.degrees(worst[0]):.2g} deg apart ({worst[1]}, frame {worst[2]}), "
        f"limit {math.degrees(BAKE_DIRECTION_TOLERANCE_RAD):g} deg",
        failures=tuple(
            f"{link} is {math.degrees(angle):.2f} deg off at frame {frame}"
            for frame, found in enumerate(angles)
            for link, angle in found.items()
            if angle > BAKE_DIRECTION_TOLERANCE_RAD
        )[:5],
    )


def _copies(measured: BakeMeasurements) -> Check:
    failures = tuple(
        f"{copy.bone} moves {copy.position_m * 1000:.3g} mm and {math.degrees(copy.angle_rad):.3g} "
        f"deg apart from {copy.source} at frame {copy.frame}"
        for copy in measured.copies
        if copy.position_m > BAKE_REST_POSITION_TOLERANCE_M
        or copy.angle_rad > BAKE_REST_ANGLE_TOLERANCE_RAD
    )
    worst = max(measured.copies, key=lambda copy: copy.angle_rad, default=None)
    return Check(
        name="the D bones follow the bones they copy",
        measured="no copy of a keyed bone"
        if worst is None
        else f"{len(measured.copies)} copies ({', '.join(c.bone for c in measured.copies)}), "
        f"each within {max(c.position_m for c in measured.copies) * 1000:.2g} mm and "
        f"{math.degrees(worst.angle_rad):.2g} deg of its bone's motion",
        failures=failures if worst is not None else ("no D bone copies a keyed bone",),
    )


def baked_steps(plan: BakePlan, measured: BakeMeasurements) -> dict[str, tuple[float, int]]:
    """By keyed bone: its largest turn between two frames, read back from Blender, and the frame
    the turn ends on."""
    largest: dict[str, tuple[float, int]] = {}
    for index, entry in enumerate(plan.keyed):
        steps = (
            (g.rotation_angle(before[index], after[index]), frame)
            for frame, (before, after) in enumerate(itertools.pairwise(measured.rotations), start=1)
        )
        largest[entry.bone] = max(steps, default=(0.0, 0))
    return largest


def reference_steps(reference: Clip) -> dict[str, float]:
    """By Link: the ReferenceMotion's largest turn between two frames of the joint that moves the
    Link, or of the root Link in the world."""
    joints = joint_steps(reference)
    root = reference.body_names.index(ROOT_LINK)
    rotations = [frame[root] for frame in reference.body_rotations]
    steps = {
        ROOT_LINK: max(
            (g.rotation_angle(a, b) for a, b in itertools.pairwise(rotations)),
            default=0.0,
        )
    }
    for plan in STOCK_LINKS:
        if plan.joint is not None and plan.parent is not None:
            steps[plan.link] = joints[plan.joint.value]
    return steps


def _steps(plan: BakePlan, measured: BakeMeasurements, reference: Clip) -> Check:
    baked = baked_steps(plan, measured)
    allowed = reference_steps(reference)
    excess = {entry.bone: baked[entry.bone][0] - allowed[entry.link] for entry in plan.keyed}
    worst = max(excess, key=lambda bone: excess[bone])
    link = next(entry.link for entry in plan.keyed if entry.bone == worst)
    return Check(
        name="no per-frame rotation jump past the ReferenceMotion's largest",
        measured=f"largest excess {math.degrees(excess[worst]):+.1f} deg ({worst}: "
        f"{math.degrees(baked[worst][0]):.1f} at frame {baked[worst][1]} against "
        f"{math.degrees(allowed[link]):.1f}), allowed {math.degrees(MOTION_STEP_EXCESS_RAD):g} deg",
        failures=tuple(
            f"{bone} turns {math.degrees(baked[bone][0]):.1f} deg into frame {baked[bone][1]}"
            for bone, over in excess.items()
            if over > MOTION_STEP_EXCESS_RAD
        ),
    )


def feet_near_ground(
    plan: BakePlan,
    measured: BakeMeasurements,
    clip: Clip,
    spec: PhysicsProxySpec,
    vertices: DominantVertices,
) -> Check:
    """On every contact frame the VisualRig foot's lowest vertex is where the foot's own vertices,
    carried rigidly by its Link, put it, within the ground tolerance; on a frame where the foot
    stands flat, every corner of its sole within that tolerance, the lowest vertex is within it of
    the ground as well. A foot rolled onto an edge or a corner of its box Collider may stand
    higher: the VisualRig wears a heeled shoe, whose heel tip sits 44 mm inside the box's outer
    edge, so at 13 deg of roll the Collider's corner touches while the heel tip is 10 to 12 mm up,
    as the stock clip has the foot (measured on the ReferenceMotion's frames 115 to 119 and 222 to
    224, build/checks/polish/foot/; accepted with that reason, 2026-11-30). The carried vertices
    are each foot bone's dominant vertices at rest (build/intake/vertices.json). A Bake with no
    flat contact frame fails: nothing in it would tie the mesh's feet to the ground."""
    motions = planned_motions(clip, spec)
    rest = {
        side: np.array(
            [point for bone in bones for point in vertices.by_bone.get(bone, ())], dtype=np.float64
        ).reshape(-1, 3)
        for side, bones in plan.foot_bones.items()
    }
    flat = tilted = 0
    worst_off = worst_flat = worst_tilted = (0.0, "", 0)
    failures: list[str] = []
    for frame in range(clip.frames):
        poses = poses_of(clip, frame)
        corners = sole_corner_heights(spec, poses)
        for side, sole in sole_heights(spec, poses).items():
            if sole > CONTACT_SOLE_HEIGHT_M:
                continue
            lowest = measured.foot_lowest_m[side][plan.lead_in + frame]
            carried = _lowest(motions[plan.lead_in + frame][f"{side}_foot"], rest[side])
            stands_flat = max(corners[side]) <= GROUND_TOLERANCE_M
            if stands_flat:
                flat += 1
                worst_flat = max(worst_flat, (lowest, side, frame), key=_size)
            else:
                tilted += 1
                worst_tilted = max(worst_tilted, (carried, side, frame), key=_size)
            worst_off = max(worst_off, (lowest - carried, side, frame), key=_size)
            if abs(lowest - carried) > GROUND_TOLERANCE_M or (
                stands_flat and abs(lowest) > GROUND_TOLERANCE_M
            ):
                failures.append(
                    f"the {side} foot's lowest vertex is at {lowest * 1000:+.1f} mm at frame "
                    f"{frame}, its carried vertices' at {carried * 1000:+.1f} mm"
                    + ("" if stands_flat else ", on an edge or corner")
                )
    shown = (*failures[:5], *([f"and {len(failures) - 5} more"] if len(failures) > 5 else []))
    return Check(
        name="feet where their Link carries them on every contact frame, within 1 cm of the "
        "ground where flat",
        measured=f"{flat + tilted} foot-frames in contact (sole within "
        f"{CONTACT_SOLE_HEIGHT_M * 1000:g} mm of the ground): the lowest vertex at most "
        f"{worst_off[0] * 1000:+.2f} mm from where the foot's vertices carried rigidly by its "
        f"Link put it ({worst_off[1] or 'none'}, frame {worst_off[2]}); {flat} stand flat, the "
        f"lowest vertex at most {worst_flat[0] * 1000:+.1f} mm off the ground "
        f"({worst_flat[1] or 'none'}, frame {worst_flat[2]}); {tilted} stand on an edge or "
        f"corner, the carried vertices' lowest at most {worst_tilted[0] * 1000:+.1f} mm "
        f"({worst_tilted[1] or 'none'}, frame {worst_tilted[2]}); limit "
        f"{GROUND_TOLERANCE_M * 1000:g} mm",
        failures=tuple(shown) or (() if flat else ("no flat contact frame",)),
    )


def _size(found: tuple[float, str, int]) -> float:
    return abs(found[0])


def _lowest(motion: g.Pose, points: NDArray[np.float64]) -> float:
    """The height of the lowest of these points once `motion` carries them."""
    (_, _, z), (x, y, qz, w) = motion
    up = np.array([2 * (x * qz - y * w), 2 * (y * qz + x * w), 1 - 2 * (x * x + y * y)])
    return float((points @ up).min()) + z
