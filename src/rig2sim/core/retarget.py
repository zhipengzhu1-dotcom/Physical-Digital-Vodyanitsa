"""Retarget: the stock dance clip to a PhysicsProxy (CONTRACT.md M3).

The PhysicsProxy's DOFs mean what the stock humanoid's mean (core/proxy.py), so the stock clip's
DOF values carry over, with three changes:

- Frames: every other one, so the clip runs at the control rate.
- Joint limits: a value past a stock limit, which the stock clip has, is clamped to the limit.
- Clearance: where an arm's Colliders would come closer than the rest clearance to her pelvis,
  torso or thighs, the shoulder abducts by the smallest angle that clears them.
- Foot contact: where a stock foot stands, within 1 cm of that frame's lowest stock sole, and
  hers is higher than 1 cm, the hip, knee and ankle turn to set it straight down on the ground
  with its rotation kept. Her legs are not the stock humanoid's, so the same DOF values leave
  one foot of a double stance in the air.

The root, the torso, takes the stock torso's rotation and its horizontal travel scaled by leg
length. Its height puts her lowest sole on the ground in every frame: the stock clip always has a
foot down, but its soles sit 2 to 9 cm under the ground by the stock humanoid's foot box.
"""

import math
from dataclasses import dataclass
from typing import Final

from rig2sim.core import geometry as g
from rig2sim.core.motion import (
    CONTROL_RATE_HZ,
    Adjustment,
    Clip,
    angular_velocity,
    dof_velocities,
    finite_difference,
    overlaps,
    sole_heights,
)
from rig2sim.core.proxy_spec import Box, PhysicsProxySpec, link_poses

ARM: Final = ("upper_arm", "lower_arm", "hand")
BODY: Final = ("pelvis", "torso", "right_thigh", "left_thigh")
"""Clearance keeps each arm off these: the hips, which are the pelvis and the tops of the
thighs, and the torso. An upper arm and the torso are joined, so that pair is left out."""
FORWARD: Final[g.Vector] = (1.0, 0.0, 0.0)
SCAN_STEP_RAD: Final = math.radians(1)
MAX_ABDUCTION_RAD: Final = math.radians(90)
CLEARANCE_SEARCH_M: Final = 0.05
"""Arm-body pairs whose bounding spheres are farther apart than this are clear."""
STANCE_BAND_M: Final = 0.01


@dataclass(frozen=True)
class Retargeted:
    clip: Clip
    adjustments: tuple[Adjustment, ...]
    double_support_frames: int
    double_support_kept: int
    largest_standing_lift_m: float
    unplanted_foot_frames: int
    horizontal_scale: float
    closest_arm_to_body_m: float
    """The smallest distance between an arm's Colliders and the pelvis, torso or thighs, over
    every frame before clearance."""


def retarget(
    stock: Clip,
    spec: PhysicsProxySpec,
    stock_foot: Box,
    stock_leg_length_m: float,
    clearance_m: float,
) -> Retargeted:
    source = stock.every(stock.fps // CONTROL_RATE_HZ)
    dofs = {dof.name: dof for link in spec.links if link.joint for dof in link.joint.dofs}
    scale = _leg_length(spec) / stock_leg_length_m
    torso = source.body_names.index("torso")
    start = source.body_positions[0][torso]
    root = spec.articulation_root
    positions: list[tuple[float, ...]] = []
    frames: list[dict[str, g.Pose]] = []
    adjustments: list[Adjustment] = []
    double = kept = unplanted = 0
    lift_where_stood = 0.0
    closest = math.inf
    for frame in range(source.frames):
        values = dict(zip(source.dof_names, source.dof_positions[frame], strict=True))
        for name, value in list(values.items()):
            dof = dofs[name]
            clamped = min(max(value, dof.lower), dof.upper)
            if clamped != value:
                values[name] = clamped
                adjustments.append(
                    Adjustment(
                        frame=frame,
                        joint=_joint(name),
                        reason="joint limit",
                        amount_rad=abs(clamped - value),
                    )
                )
        position, rotation = (
            source.body_positions[frame][torso],
            source.body_rotations[frame][torso],
        )
        travel = g.scale(g.sub(position, start), scale)
        anchor = (root, ((start[0] + travel[0], start[1] + travel[1], position[2]), rotation))
        for side in ("right", "left"):
            closest = min(closest, _clearance(spec, values, anchor, side))
            angle = _smallest_abduction(spec, values, anchor, side, clearance_m)
            if angle > 0:
                values = _abducted(values, side, angle)
                adjustments.append(
                    Adjustment(
                        frame=frame, joint=f"{side}_shoulder", reason="clearance", amount_rad=angle
                    )
                )
        poses = link_poses(spec, values, anchor)
        lift = -min(sole_heights(spec, poses).values())
        poses = {name: (g.add(p, (0.0, 0.0, lift)), q) for name, (p, q) in poses.items()}
        theirs = _stock_soles(source, frame, stock_foot)
        ground = min(theirs.values())
        standing = [side for side in ("right", "left") if theirs[side] - ground <= STANCE_BAND_M]
        for side in standing:
            height = sole_heights(spec, poses)[side]
            if height <= STANCE_BAND_M:
                continue
            planted = _planted(spec, values, poses, side, height)
            if planted is None:
                unplanted += 1
                continue
            for joint, turn in _turns(spec, values, planted, side).items():
                adjustments.append(
                    Adjustment(frame=frame, joint=joint, reason="foot contact", amount_rad=turn)
                )
            values = planted
            poses = {
                name: (g.add(p, (0.0, 0.0, lift)), q)
                for name, (p, q) in link_poses(spec, values, anchor).items()
            }
        hers = sole_heights(spec, poses)
        for side in standing:
            lift_where_stood = max(lift_where_stood, hers[side])
        if len(standing) == 2:
            double += 1
            kept += all(hers[side] <= STANCE_BAND_M for side in standing)
        positions.append(tuple(values[name] for name in source.dof_names))
        frames.append(poses)
    return Retargeted(
        clip=_with_velocities(source, positions, frames),
        adjustments=tuple(adjustments),
        double_support_frames=double,
        double_support_kept=kept,
        largest_standing_lift_m=lift_where_stood,
        unplanted_foot_frames=unplanted,
        horizontal_scale=scale,
        closest_arm_to_body_m=closest,
    )


def _joint(dof: str) -> str:
    return dof[:-2] if dof[-2:] in ("_x", "_y", "_z") else dof


def _leg_length(spec: PhysicsProxySpec) -> float:
    thigh, shin, foot = (spec.link(f"left_{name}").origin for name in ("thigh", "shin", "foot"))
    return g.norm(g.sub(shin, thigh)) + g.norm(g.sub(foot, shin))


def _abducted(values: dict[str, float], side: str, angle: float) -> dict[str, float]:
    """The shoulder turned about the torso's forward axis by `angle`, positive outward: away
    from the midline for an arm below horizontal."""
    names = [f"{side}_shoulder_{axis}" for axis in "xyz"]
    current = g.from_rotation_vector((values[names[0]], values[names[1]], values[names[2]]))
    outward = g.from_axis_angle(FORWARD, -angle if side == "right" else angle)
    turned = g.rotation_vector(g.quat_multiply(outward, current))
    return values | dict(zip(names, turned, strict=True))


def _clearance(
    spec: PhysicsProxySpec, values: dict[str, float], anchor: tuple[str, g.Pose], side: str
) -> float:
    poses = link_poses(spec, values, anchor)
    pairs = [
        (f"{side}_{arm}", body)
        for arm in ARM
        for body in BODY
        if not (arm == "upper_arm" and body == "torso")
    ]
    found = overlaps(spec, poses, pairs, margin=CLEARANCE_SEARCH_M)
    return min((distance for distance, _, _ in found), default=math.inf)


def _smallest_abduction(
    spec: PhysicsProxySpec,
    values: dict[str, float],
    anchor: tuple[str, g.Pose],
    side: str,
    clearance_m: float,
) -> float:
    """Zero when the arm already clears the body; else the smallest outward turn that does, to
    within 0.01 deg: a scan in 1 deg steps, then bisection. Refused when that turn would take the
    shoulder past a joint limit, or when no turn up to 90 deg clears, as for an arm raised over
    the head, which an outward turn brings closer to it."""
    names = [f"{side}_shoulder_{axis}" for axis in "xyz"]
    dofs = {dof.name: dof for link in spec.links if link.joint for dof in link.joint.dofs}

    def clear(angle: float) -> bool:
        turned = _abducted(values, side, angle) if angle else values
        return _clearance(spec, turned, anchor, side) >= clearance_m

    if clear(0.0):
        return 0.0
    low, high = 0.0, SCAN_STEP_RAD
    while not clear(high):
        low, high = high, high + SCAN_STEP_RAD
        if high > MAX_ABDUCTION_RAD:
            raise ValueError(f"{side} arm does not clear the body within 90 deg of abduction")
    while high - low > math.radians(0.01):
        middle = (low + high) / 2
        low, high = (low, middle) if clear(middle) else (middle, high)
    turned = _abducted(values, side, high)
    for name in names:
        if not dofs[name].lower <= turned[name] <= dofs[name].upper:
            raise ValueError(f"clearing the {side} arm takes {name} past its limit")
    return high


def _planted(
    spec: PhysicsProxySpec,
    values: dict[str, float],
    poses: dict[str, g.Pose],
    side: str,
    height: float,
) -> dict[str, float] | None:
    """The leg's DOF values that move the ankle straight down by `height`, keeping the foot's
    rotation: the knee takes the hip-to-ankle distance, the thigh turns the ankle onto its new
    place about the hip, and the ankle undoes the leg's turn. None when out of reach or limits."""
    thigh, shin, foot = (f"{side}_{name}" for name in ("thigh", "shin", "foot"))
    hip, ankle = poses[thigh][0], poses[foot][0]
    target = g.sub(ankle, (0.0, 0.0, height))
    upper = g.norm(g.sub(spec.link(shin).origin, spec.link(thigh).origin))
    lower = g.norm(g.sub(spec.link(foot).origin, spec.link(shin).origin))
    reach = g.norm(g.sub(target, hip))
    cosine = (upper * upper + lower * lower - reach * reach) / (2 * upper * lower)
    if not -1.0 < cosine < 1.0:
        return None
    knee = f"{side}_knee"
    trial = values | {knee: math.pi - math.acos(cosine)}
    moved = link_poses(spec, trial, (thigh, poses[thigh]))
    swing = g.between(g.sub(moved[foot][0], hip), g.sub(target, hip))
    parent = poses[spec.link(thigh).parent or "pelvis"][1]
    thigh_turn = g.quat_multiply(g.conjugate(parent), g.quat_multiply(swing, poses[thigh][1]))
    trial |= dict(
        zip((f"{side}_hip_{a}" for a in "xyz"), g.rotation_vector(thigh_turn), strict=True)
    )
    shin_rotation = link_poses(
        spec, trial, (thigh, (hip, g.quat_multiply(swing, poses[thigh][1])))
    )[shin][1]
    ankle_turn = g.quat_multiply(g.conjugate(shin_rotation), poses[foot][1])
    trial |= dict(
        zip((f"{side}_ankle_{a}" for a in "xyz"), g.rotation_vector(ankle_turn), strict=True)
    )
    dofs = {dof.name: dof for link in spec.links if link.joint for dof in link.joint.dofs}
    if any(not dofs[name].lower <= trial[name] <= dofs[name].upper for name in trial):
        return None
    return trial


def _turns(
    spec: PhysicsProxySpec, before: dict[str, float], after: dict[str, float], side: str
) -> dict[str, float]:
    """How far each leg joint turned between two sets of DOF values."""
    turned: dict[str, float] = {}
    for joint in (f"{side}_hip", f"{side}_knee", f"{side}_ankle"):
        if joint.endswith("_knee"):
            turned[joint] = abs(after[joint] - before[joint])
            continue
        names = [f"{joint}_{axis}" for axis in "xyz"]
        turned[joint] = g.rotation_angle(
            g.from_rotation_vector(tuple(before[n] for n in names)),  # pyright: ignore[reportArgumentType]
            g.from_rotation_vector(tuple(after[n] for n in names)),  # pyright: ignore[reportArgumentType]
        )
    return turned


def _stock_soles(clip: Clip, frame: int, foot: Box) -> dict[str, float]:
    soles: dict[str, float] = {}
    for side in ("right", "left"):
        index = clip.body_names.index(f"{side}_foot")
        pose = (clip.body_positions[frame][index], clip.body_rotations[frame][index])
        soles[side] = min(
            g.transform(pose, g.add(foot.center, (sx * hx, sy * hy, sz * hz)))[2]
            for hx, hy, hz in (foot.half_extents,)
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        )
    return soles


def _with_velocities(
    source: Clip, positions: list[tuple[float, ...]], frames: list[dict[str, g.Pose]]
) -> Clip:
    fps = source.fps
    joint_rates = dof_velocities(source.dof_names, positions, fps)
    body_positions = tuple(tuple(poses[name][0] for name in source.body_names) for poses in frames)
    body_rotations = tuple(tuple(poses[name][1] for name in source.body_names) for poses in frames)
    linear = [
        [finite_difference([row[b][axis] for row in body_positions], fps) for axis in range(3)]
        for b in range(len(source.body_names))
    ]
    angular = [
        angular_velocity([row[b] for row in body_rotations], fps)
        for b in range(len(source.body_names))
    ]
    count = len(frames)
    return Clip(
        fps=fps,
        dof_names=source.dof_names,
        body_names=source.body_names,
        dof_positions=tuple(positions),
        dof_velocities=tuple(joint_rates),
        body_positions=body_positions,
        body_rotations=body_rotations,
        body_linear_velocities=tuple(
            tuple((linear[b][0][f], linear[b][1][f], linear[b][2][f]) for b in range(len(linear)))
            for f in range(count)
        ),
        body_angular_velocities=tuple(
            tuple(angular[b][f] for b in range(len(angular))) for f in range(count)
        ),
    )
