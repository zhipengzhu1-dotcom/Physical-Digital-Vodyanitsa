"""Retarget: the stock dance clip to a PhysicsProxy (CONTRACT.md M3).

The PhysicsProxy's DOFs mean what the stock humanoid's mean (core/proxy.py), so the stock clip's
DOF values carry over, with three changes:

- Frames: every other one, so the clip runs at the control rate.
- Joint limits: a value past a stock limit, which the stock clip has, is clamped to the limit.
- Clearance: where an arm's Colliders would come closer than the rest clearance to her pelvis,
  torso or thighs, the shoulder abducts by the smallest angle that clears them.
- Foot contact: where a stock foot stands, within 1 cm of that frame's lowest stock sole, and
  hers is higher than 1 cm, the hip, knee and ankle turn to set it straight down on the ground
  with its rotation kept, ramped in and out over PLANT_RAMP_FRAMES. Her legs are not the stock
  humanoid's, so the same DOF values leave one foot of a double stance in the air.

The root, the torso, takes the stock torso's rotation and its horizontal travel scaled by leg
length. Its height puts her lowest sole on the ground in every frame: the stock clip always has a
foot down, but its soles sit 2 to 9 cm under the ground by the stock humanoid's foot box.

The ending follows the dance (core/motion.py). The stand has every DOF at zero, her feet a hip's
width apart and flat, with each shoulder abducted by the smallest angle that clears the body, as
above. It faces where the dance's root faces at its last frame, turned on by a third of the turn
its spin would make in the blend, and its feet's midpoint is the last frame's. The blend is a
cubic Hermite curve in each DOF value, in the root's rotation vector from its last rotation and in
its horizontal place: each starts at its value and rate in the dance's last frame, the rate over
the last step, and comes to rest at the stand's. A DOF the curve takes past a limit is clamped to
it. The extra third makes the curve of the heading slow down without turning back. Each frame's
height puts her lowest sole on the ground, as in the dance.
"""

import math
from dataclasses import dataclass
from typing import Final

from rig2sim.core import geometry as g
from rig2sim.core.motion import (
    CONTROL_RATE_HZ,
    ENDING_BLEND_FRAMES,
    ENDING_HOLD_FRAMES,
    Adjustment,
    Clip,
    angular_velocity,
    dof_velocities,
    finite_difference,
    overlaps,
    sole_heights,
)
from rig2sim.core.proxy_spec import Box, PhysicsProxySpec, leg_length, link_poses
from rig2sim.core.thresholds import MOTION_DIRECTION_TOLERANCE_RAD

ARM: Final = ("upper_arm", "lower_arm", "hand")
BODY: Final = ("pelvis", "torso", "right_thigh", "left_thigh")
"""Clearance keeps each arm off these: the hips, which are the pelvis and the tops of the
thighs, and the torso. An upper arm and the torso are joined, so that pair is left out."""
FORWARD: Final[g.Vector] = (1.0, 0.0, 0.0)
"""Her facing direction at the zero pose."""
UP: Final[g.Vector] = (0.0, 0.0, 1.0)
SCAN_STEP_RAD: Final = math.radians(1)
MAX_ABDUCTION_RAD: Final = math.radians(90)
CLEARANCE_SEARCH_M: Final = 0.05
"""Arm-body pairs whose bounding spheres are farther apart than this are clear."""
STANCE_BAND_M: Final = 0.01
PLANT_RAMP_FRAMES: Final = 10
"""Foot contact ramps a foot's drop in and out over this many frames, 0.2 s at 30 fps, so the
hip, knee and ankle turns that set it down never jump within one frame."""
SMOOTH_FRAMES: Final = 5
"""The leg corrections are averaged over this many frames, centred. A frame counts as adjusted
for foot contact where a joint turns more than half the direction check's tolerance, so a
smaller turn stays under that check."""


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
    scale = leg_length(spec) / stock_leg_length_m
    torso = source.body_names.index("torso")
    start = source.body_positions[0][torso]
    root = spec.articulation_root
    positions: list[tuple[float, ...]] = []
    frames: list[dict[str, g.Pose]] = []
    adjustments: list[Adjustment] = []
    double = kept = unplanted = 0
    lift_where_stood = 0.0
    closest = math.inf
    planned: list[tuple[dict[str, float], tuple[str, g.Pose], float, list[str]]] = []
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
        theirs = _stock_soles(source, frame, stock_foot)
        ground = min(theirs.values())
        planned.append(
            (
                values,
                anchor,
                lift,
                [side for side in ("right", "left") if theirs[side] - ground <= STANCE_BAND_M],
            )
        )
    # Foot contact, planned over the whole clip: each foot's drop ramps in and out over
    # PLANT_RAMP_FRAMES on both sides of the frames that need it, so no joint jumps a frame.
    floats: dict[str, list[float]] = {"right": [], "left": []}
    for values, anchor, lift, standing in planned:
        heights = sole_heights(spec, _lifted(link_poses(spec, values, anchor), lift))
        for side in ("right", "left"):
            needed = side in standing and heights[side] > STANCE_BAND_M
            floats[side].append(heights[side] if needed else 0.0)
    planted_values: list[dict[str, float]] = []
    for frame, (values, anchor, lift, standing) in enumerate(planned):
        poses = _lifted(link_poses(spec, values, anchor), lift)
        for side in ("right", "left"):
            drop = min(
                max(
                    floats[side][other] * (1 - abs(other - frame) / PLANT_RAMP_FRAMES)
                    for other in range(
                        max(0, frame - PLANT_RAMP_FRAMES + 1),
                        min(len(planned), frame + PLANT_RAMP_FRAMES),
                    )
                ),
                sole_heights(spec, poses)[side],
            )
            if drop <= 1e-6:
                continue
            planted = _planted(spec, values, poses, side, drop)
            if planted is None:
                unplanted += side in standing
                planted = _deepest_planted(spec, values, poses, side, drop)
                if planted is None:
                    continue
            values = planted
            poses = _lifted(link_poses(spec, values, anchor), lift)
        planted_values.append(values)
    # The corrections the legs need change fastest where a leg is nearly straight; a centred
    # average over SMOOTH_FRAMES keeps their frame-to-frame steps near the stock clip's.
    legs = [
        name for name in source.dof_names if "_hip" in name or "_knee" in name or "_ankle" in name
    ]
    half = SMOOTH_FRAMES // 2
    count = len(planned)
    for frame, (values, anchor, lift, standing) in enumerate(planned):
        window = range(max(0, frame - half), min(count, frame + half + 1))
        smoothed = dict(values)
        for name in legs:
            correction = sum(planted_values[f][name] - planned[f][0][name] for f in window)
            dof = dofs[name]
            smoothed[name] = min(max(values[name] + correction / len(window), dof.lower), dof.upper)
        for side in ("right", "left"):
            turns = _turns(spec, values, smoothed, side)
            if max(turns.values()) > MOTION_DIRECTION_TOLERANCE_RAD / 2:
                for joint, turn in turns.items():
                    adjustments.append(
                        Adjustment(frame=frame, joint=joint, reason="foot contact", amount_rad=turn)
                    )
        poses = link_poses(spec, smoothed, anchor)
        poses = _lifted(poses, max(lift, -min(sole_heights(spec, poses).values())))
        hers = sole_heights(spec, poses)
        for side in standing:
            lift_where_stood = max(lift_where_stood, hers[side])
        if len(standing) == 2:
            double += 1
            kept += all(hers[side] <= STANCE_BAND_M for side in standing)
        positions.append(tuple(smoothed[name] for name in source.dof_names))
        frames.append(poses)
    ending_positions, ending_frames = _ending(
        spec, source.dof_names, positions, frames, source.fps, clearance_m
    )
    return Retargeted(
        clip=_with_velocities(
            source, positions + ending_positions, frames + ending_frames, len(positions)
        ),
        adjustments=tuple(adjustments),
        double_support_frames=double,
        double_support_kept=kept,
        largest_standing_lift_m=lift_where_stood,
        unplanted_foot_frames=unplanted,
        horizontal_scale=scale,
        closest_arm_to_body_m=closest,
    )


def _ending(
    spec: PhysicsProxySpec,
    names: tuple[str, ...],
    positions: list[tuple[float, ...]],
    frames: list[dict[str, g.Pose]],
    fps: int,
    clearance_m: float,
) -> tuple[list[tuple[float, ...]], list[dict[str, g.Pose]]]:
    """The ending's frames, after the dance's last."""
    root = spec.articulation_root
    dofs = {dof.name: dof for link in spec.links if link.joint for dof in link.joint.dofs}
    seconds = ENDING_BLEND_FRAMES / fps
    stand = dict.fromkeys(names, 0.0)
    for side in ("right", "left"):
        angle = _smallest_abduction(spec, stand, (root, (g.ORIGIN, g.IDENTITY)), side, clearance_m)
        stand = _abducted(stand, side, angle)
    last = dict(zip(names, positions[-1], strict=True))
    previous = -2 if len(positions) > 1 else -1
    rates = {
        name: (now - before) * fps
        for name, now, before in zip(names, positions[-1], positions[previous], strict=True)
    }
    (place, rotation), (place_before, rotation_before) = frames[-1][root], frames[previous][root]
    velocity = g.scale(g.sub(place, place_before), fps)
    spin = g.scale(g.rotation_vector(g.quat_multiply(g.conjugate(rotation_before), rotation)), fps)
    facing = g.rotate_by(rotation, FORWARD)
    heading = math.atan2(facing[1], facing[0]) + g.rotate_by(rotation, spin)[2] * seconds / 3
    turned = g.from_axis_angle(UP, heading)
    standing = link_poses(spec, stand, (root, (g.ORIGIN, turned)))
    shift = g.sub(_feet_midpoint(frames[-1]), _feet_midpoint(standing))
    target = g.rotation_vector(g.quat_multiply(g.conjugate(rotation), turned))
    out_positions: list[tuple[float, ...]] = []
    out_frames: list[dict[str, g.Pose]] = []
    for frame in range(1, ENDING_BLEND_FRAMES + 1):
        share = frame / ENDING_BLEND_FRAMES

        def curve(start: float, rate: float, end: float, share: float = share) -> float:
            return _hermite(start, rate * seconds, end, share)

        values: dict[str, float] = {}
        for name in names:
            dof = dofs[name]
            values[name] = min(
                max(curve(last[name], rates[name], stand[name]), dof.lower), dof.upper
            )
        x, y, z = (curve(0.0, spin[axis], target[axis]) for axis in range(3))
        horizontal = (
            curve(place[0], velocity[0], shift[0]),
            curve(place[1], velocity[1], shift[1]),
        )
        anchor = (
            root,
            (
                (*horizontal, 0.0),
                g.quat_multiply(rotation, g.from_rotation_vector((x, y, z))),
            ),
        )
        poses = link_poses(spec, values, anchor)
        out_positions.append(tuple(values[name] for name in names))
        out_frames.append(_lifted(poses, -min(sole_heights(spec, poses).values())))
    out_positions += [out_positions[-1]] * ENDING_HOLD_FRAMES
    out_frames += [out_frames[-1]] * ENDING_HOLD_FRAMES
    return out_positions, out_frames


def _hermite(start: float, slope: float, end: float, share: float) -> float:
    """The cubic from `start`, leaving it at `slope` per unit of `share`, to rest at `end`."""
    return (
        start
        + (share - 2 * share**2 + share**3) * slope
        + (3 * share**2 - 2 * share**3) * (end - start)
    )


def _feet_midpoint(poses: dict[str, g.Pose]) -> g.Vector:
    """On the ground, midway between the two foot Links' origins."""
    middle = g.scale(g.add(poses["right_foot"][0], poses["left_foot"][0]), 0.5)
    return (middle[0], middle[1], 0.0)


def _lifted(poses: dict[str, g.Pose], lift: float) -> dict[str, g.Pose]:
    return {name: (g.add(p, (0.0, 0.0, lift)), q) for name, (p, q) in poses.items()}


def _joint(dof: str) -> str:
    return dof[:-2] if dof[-2:] in ("_x", "_y", "_z") else dof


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


def _deepest_planted(
    spec: PhysicsProxySpec,
    values: dict[str, float],
    poses: dict[str, g.Pose],
    side: str,
    drop: float,
) -> dict[str, float] | None:
    """The largest part of `drop` the leg can make within reach and limits, to 0.1 mm, so a
    foot set down in the frames around keeps as much of it as the leg allows here."""
    low, high, best = 0.0, drop, None
    while high - low > 1e-4:
        middle = (low + high) / 2
        trial = _planted(spec, values, poses, side, middle)
        if trial is None:
            high = middle
        else:
            low, best = middle, trial
    return best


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
    source: Clip,
    positions: list[tuple[float, ...]],
    frames: list[dict[str, g.Pose]],
    dance_frames: int,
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
        dance_frames=dance_frames,
    )
