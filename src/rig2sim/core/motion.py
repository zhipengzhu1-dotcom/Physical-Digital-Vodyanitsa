"""ReferenceMotion: a motion clip retargeted to one PhysicsProxy, in Isaac Lab MotionLoader form.

The file is the .npz the stock AMP task's MotionLoader reads, with the PhysicsProxySpec hash in
it as well (INV-09). Inside core a clip is a `Clip`, with rotations XYZW; the file holds WXYZ, as
MotionLoader documents and the stock dance clip stores them, and core/units.py converts.
`motion_checks` are the validators of CONTRACT.md M3 plus the user's three.

A ReferenceMotion is a dance and its ending (user, 2026-11-30): a 1 s blend from the dance's
last frame to a two-foot stand, then the stand held for the evaluator's 10 s window. The clip
names how many of its frames are the dance; the ending's follow them.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import NonNegativeFloat, NonNegativeInt, PositiveInt

from rig2sim.core import geometry as g
from rig2sim.core.evaluation import EVALUATION_SECONDS
from rig2sim.core.intake import Check
from rig2sim.core.proxy_spec import (
    STOCK_SEGMENTS,
    Box,
    Capsule,
    OrientedBox,
    PhysicsProxySpec,
    Placed,
    Sphere,
    collider_distance,
    link_poses,
    non_adjacent_pairs,
    place,
    thickness,
)
from rig2sim.core.skeleton import Sha256
from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    CONTACT_SOLE_HEIGHT_M,
    GROUND_TOLERANCE_M,
    MOTION_DIRECTION_TOLERANCE_RAD,
    MOTION_FOOT_CONTACT_DIRECTION_TOLERANCE_RAD,
    MOTION_LIMIT_TOLERANCE_RAD,
    MOTION_ROOT_STEP_MARGIN_M,
    MOTION_STEP_EXCESS_RAD,
    MOTION_VELOCITY_TOLERANCE,
)

CONTROL_RATE_HZ: Final = 30
"""The stock task's control rate: a 1/60 s physics step and a decimation of 2. CONTRACT.md M3
asks the clip's frame rate to equal it."""
ENDING_BLEND_FRAMES: Final = CONTROL_RATE_HZ
"""A ReferenceMotion's ending blends from the dance's last frame to the stand over these frames,
1 s, the stand being the last of them."""
ENDING_HOLD_FRAMES: Final = round(EVALUATION_SECONDS * CONTROL_RATE_HZ)
"""Then it holds the stand for these frames, the evaluator's window."""

FIELDS: Final = (
    "dof_positions",
    "dof_velocities",
    "body_positions",
    "body_rotations",
    "body_linear_velocities",
    "body_angular_velocities",
)
"""The arrays of a MotionLoader file, besides fps and the names."""

DOWNSTREAM: Final[dict[str, tuple[str, ...]]] = {
    "abdomen": tuple(STOCK_SEGMENTS),
    "neck": (),
    **{
        f"{side}_{joint}": tuple(f"{side}_{link}" for link in links)
        for side in ("right", "left")
        for joint, links in (
            ("shoulder", ("upper_arm", "lower_arm")),
            ("elbow", ("lower_arm",)),
            ("hip", ("thigh", "shin")),
            ("knee", ("shin",)),
            ("ankle", ()),
        )
    },
}
"""The segments whose direction a joint turns, by the joint's name: its own and those beyond it.
The pelvis is the root and carries no joint. In a frame where the joint was adjusted, the
direction check holds these segments to a tolerance that allows for the adjustment."""


@dataclass(frozen=True)
class Clip:
    """A motion clip in core conventions: metres, radians, Z-up, XYZW, world frame."""

    fps: int
    dof_names: tuple[str, ...]
    body_names: tuple[str, ...]
    dof_positions: tuple[tuple[float, ...], ...]
    dof_velocities: tuple[tuple[float, ...], ...]
    body_positions: tuple[tuple[g.Vector, ...], ...]
    body_rotations: tuple[tuple[g.Quaternion, ...], ...]
    body_linear_velocities: tuple[tuple[g.Vector, ...], ...]
    body_angular_velocities: tuple[tuple[g.Vector, ...], ...]
    dance_frames: int | None = None
    """The frames of the dance, when the ending's follow them; None for a clip with no ending,
    such as the stock clip or a Rollout."""

    @property
    def frames(self) -> int:
        return len(self.dof_positions)

    def every(self, step: int) -> "Clip":
        """Every `step`th frame, at `fps / step`."""
        if self.fps % step:
            raise ValueError(f"{self.fps} fps does not divide by {step}")
        return Clip(
            self.fps // step,
            self.dof_names,
            self.body_names,
            *(getattr(self, name)[::step] for name in FIELDS),
        )


class Adjustment(Frozen):
    """A DOF value of the stock clip the retarget changed in one frame."""

    frame: NonNegativeInt
    joint: str
    """Its stock name, such as right_shoulder or neck."""
    reason: Literal["joint limit", "clearance", "foot contact"]
    amount_rad: NonNegativeFloat
    """How far the joint turned: up to the limit, the abduction that cleared the arm, or the
    hip, knee and ankle turns that set a foot down."""


class ReferenceMotionRecord(Frozen):
    """What built a ReferenceMotion, beside its .npz: build/motion/reference_motion.json."""

    spec_hash: str
    source: str
    """The clip it was retargeted from, as a path under the Isaac Lab interpreter's packages."""
    source_sha256: Sha256
    source_fps: PositiveInt
    fps: PositiveInt
    frames: PositiveInt
    dance_frames: PositiveInt
    """The ending's frames follow these."""
    adjustments: tuple[Adjustment, ...]
    double_support_frames: NonNegativeInt
    """Frames where both stock feet stand: each sole within 1 cm of that frame's lowest one."""
    double_support_kept: NonNegativeInt
    """Of those, frames where both her soles are within 1 cm of the ground."""
    largest_standing_lift_m: float
    """The highest her sole rises where the stock foot stands, after feet are set down."""
    unplanted_foot_frames: NonNegativeInt
    """Foot-frames where a stock foot stands and hers could not be set down within its limits."""
    horizontal_scale: float
    """The stock root's horizontal travel is scaled by this: her leg length over the stock's."""
    closest_arm_to_body_m: float
    """Before clearance: the smallest distance between an arm's Colliders and the pelvis, torso
    or thighs, over every frame."""


def _vectors_close(a: g.Vector, b: g.Vector) -> float:
    return g.norm(g.sub(a, b))


def finite_difference(values: Sequence[float], fps: int) -> list[float]:
    """Central differences inside, one-sided at the ends."""
    count = len(values)
    if count < 2:
        return [0.0] * count
    rate = float(fps)
    return [
        (values[min(i + 1, count - 1)] - values[max(i - 1, 0)])
        * rate
        / (min(i + 1, count - 1) - max(i - 1, 0))
        for i in range(count)
    ]


def dof_velocities(
    dof_names: Sequence[str], dof_positions: Sequence[Sequence[float]], fps: int
) -> list[tuple[float, ...]]:
    """Joint velocities as PhysX holds them, by the same central differences. A hinge's is its
    angle's rate. A 3-DOF joint's is the child's angular velocity relative to its parent, in the
    child's frame, not the rate of its rotation-vector components: measured on the PhysicsProxy at
    three multi-axis poses, 0.00 rad/s apart (build/scratch/param/physx_dofvel.py)."""
    names = list(dof_names)
    count = len(dof_positions)
    columns: list[list[float]] = [
        finite_difference([row[i] for row in dof_positions], fps) for i in range(len(names))
    ]
    for name in names:
        if not name.endswith("_x") or {f"{name[:-2]}_y", f"{name[:-2]}_z"} - set(names):
            continue
        dofs = [names.index(f"{name[:-2]}_{axis}") for axis in "xyz"]
        turns = [
            g.from_rotation_vector((row[dofs[0]], row[dofs[1]], row[dofs[2]]))
            for row in dof_positions
        ]
        for frame in range(count):
            before, after = max(frame - 1, 0), min(frame + 1, count - 1)
            if before == after:
                rate = g.ORIGIN
            else:
                turn = g.quat_multiply(g.conjugate(turns[before]), turns[after])
                rate = g.scale(g.rotation_vector(turn), fps / (after - before))
            for axis, dof in enumerate(dofs):
                columns[dof][frame] = rate[axis]
    return [tuple(column[frame] for column in columns) for frame in range(count)]


def angular_velocity(rotations: Sequence[g.Quaternion], fps: int) -> list[g.Vector]:
    """World-frame angular velocity from successive rotations, by the same differences."""
    count = len(rotations)
    out: list[g.Vector] = []
    for i in range(count):
        before, after = max(i - 1, 0), min(i + 1, count - 1)
        if before == after:
            out.append(g.ORIGIN)
            continue
        turn = g.quat_multiply(rotations[after], g.conjugate(rotations[before]))
        out.append(g.scale(g.rotation_vector(turn), fps / (after - before)))
    return out


def sole_heights(spec: PhysicsProxySpec, poses: dict[str, g.Pose]) -> dict[str, float]:
    """The lowest point of each foot's box Collider."""
    heights: dict[str, float] = {}
    for side in ("right", "left"):
        foot = spec.link(f"{side}_foot")
        box = foot.collider
        assert isinstance(box, Box)
        heights[side] = min(
            g.transform(poses[foot.name], g.add(box.center, corner))[2]
            for corner in _corners(box.half_extents)
        )
    return heights


def sole_corner_heights(
    spec: PhysicsProxySpec, poses: dict[str, g.Pose]
) -> dict[str, tuple[float, ...]]:
    """The four corners of the underside of each foot's box Collider. On a foot that stands flat
    all four are at the ground; on one rolled onto an edge or a corner the others are up."""
    heights: dict[str, tuple[float, ...]] = {}
    for side in ("right", "left"):
        foot = spec.link(f"{side}_foot")
        box = foot.collider
        assert isinstance(box, Box)
        heights[side] = tuple(
            g.transform(poses[foot.name], g.add(box.center, corner))[2]
            for corner in _corners(box.half_extents)
            if corner[2] < 0
        )
    return heights


def _corners(half: g.Vector) -> list[g.Vector]:
    return [
        (sx * half[0], sy * half[1], sz * half[2])
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]


def poses_of(clip: Clip, frame: int) -> dict[str, g.Pose]:
    return {
        name: (clip.body_positions[frame][index], clip.body_rotations[frame][index])
        for index, name in enumerate(clip.body_names)
    }


def overlaps(
    spec: PhysicsProxySpec,
    poses: dict[str, g.Pose],
    pairs: Sequence[tuple[str, str]],
    margin: float = 0.01,
) -> list[tuple[float, str, str]]:
    """Distance between each pair's Colliders. Pairs whose bounding spheres are apart by more
    than `margin` are left out."""
    found: list[tuple[float, str, str]] = []
    for a, b in pairs:
        placed_a = place(spec.link(a).collider, poses[a])
        placed_b = place(spec.link(b).collider, poses[b])
        (centre_a, reach_a), (centre_b, reach_b) = _sphere(placed_a), _sphere(placed_b)
        if g.norm(g.sub(centre_a, centre_b)) - reach_a - reach_b > margin:
            continue
        found.append((collider_distance(placed_a, placed_b), a, b))
    return found


def _sphere(collider: Placed) -> tuple[g.Vector, float]:
    """A sphere that holds the placed Collider."""
    if isinstance(collider, Sphere):
        return collider.center, collider.radius
    if isinstance(collider, Capsule):
        middle = g.scale(g.add(collider.start, collider.end), 0.5)
        return middle, g.norm(g.sub(collider.end, middle)) + collider.radius
    assert isinstance(collider, OrientedBox)
    return collider.center, g.norm(collider.half_extents)


def motion_checks(
    clip: Clip,
    spec: PhysicsProxySpec,
    file_spec_hash: str | None,
    stock: Clip,
    adjustments: Sequence[Adjustment],
) -> tuple[Check, ...]:
    """The validators of a ReferenceMotion. `stock` is the stock clip at the dance's frames."""
    shapes = _shapes(clip, spec)
    if shapes.failures:
        return (shapes,)
    return (
        shapes,
        _frame_rate(clip),
        _spec_hash(spec, file_spec_hash),
        _limits(clip, spec),
        soles_above_ground(clip, spec),
        _velocities(clip),
        _poses_follow_kinematics(clip, spec),
        _directions(clip, stock, adjustments),
        _steps(clip, stock),
        _root_steps(clip, stock, spec.articulation_root),
        no_penetration(clip, spec),
        _ends_in_a_stand(clip, spec),
    )


def _ends_in_a_stand(clip: Clip, spec: PhysicsProxySpec) -> Check:
    """After the dance, ENDING_BLEND_FRAMES whose last is a stand with both soles flat on the
    ground, then that stand held unchanged to the clip's end, for ENDING_HOLD_FRAMES."""
    name = "ends in a 1 s blend to a two-foot stand, held for the evaluator's window"
    if clip.dance_frames is None or clip.frames - clip.dance_frames < ENDING_BLEND_FRAMES:
        return Check(name=name, measured="no ending", failures=("the clip has no ending",))
    ending = clip.frames - clip.dance_frames
    stand = clip.dance_frames + ENDING_BLEND_FRAMES - 1
    held = max(
        max(abs(a - b) for a, b in zip(row, clip.dof_positions[stand], strict=True))
        for row in clip.dof_positions[stand:]
    )
    held = max(
        held,
        *(
            _vectors_close(position, clip.body_positions[stand][index])
            for row in clip.body_positions[stand:]
            for index, position in enumerate(row)
        ),
    )
    corners = [
        height
        for heights in sole_corner_heights(spec, poses_of(clip, stand)).values()
        for height in heights
    ]
    failures: list[str] = []
    if ending != ENDING_BLEND_FRAMES + ENDING_HOLD_FRAMES:
        failures.append(
            f"{ending} frames follow the dance, not {ENDING_BLEND_FRAMES} of blend and "
            f"{ENDING_HOLD_FRAMES} of stand"
        )
    if held > 1e-6:
        failures.append(f"the stand moves by {held:.2g} after the blend")
    if max(abs(height) for height in corners) > GROUND_TOLERANCE_M:
        failures.append(
            f"a sole's corner is {max(corners, key=abs) * 1000:+.1f} mm off the ground in the stand"
        )
    return Check(
        name=name,
        measured=f"{ending} frames after the dance's {clip.dance_frames}; in the stand the soles' "
        f"corners are at {min(corners) * 1000:+.1f} to {max(corners) * 1000:+.1f} mm, tolerance "
        f"{GROUND_TOLERANCE_M * 1000:.0f} mm; held within {held:.1e}",
        failures=tuple(failures),
    )


def _shapes(clip: Clip, spec: PhysicsProxySpec) -> Check:
    dofs = [dof.name for link in spec.links if link.joint for dof in link.joint.dofs]
    links = [link.name for link in spec.links]
    failures: list[str] = []
    if sorted(clip.dof_names) != sorted(dofs):
        failures.append(f"DOF names {list(clip.dof_names)} are not the PhysicsProxy's {dofs}")
    if sorted(clip.body_names) != sorted(links):
        failures.append(f"body names {list(clip.body_names)} are not the PhysicsProxy's {links}")
    widths = {
        "dof_positions": len(clip.dof_names),
        "dof_velocities": len(clip.dof_names),
        "body_positions": len(clip.body_names),
        "body_rotations": len(clip.body_names),
        "body_linear_velocities": len(clip.body_names),
        "body_angular_velocities": len(clip.body_names),
    }
    for name, width in widths.items():
        rows = getattr(clip, name)
        if len(rows) != clip.frames or any(len(row) != width for row in rows):
            failures.append(f"{name} is not {clip.frames} frames of {width}")
        elif not all(math.isfinite(x) for row in rows for item in row for x in _flat(item)):
            failures.append(f"{name} holds a value that is not finite")
    if clip.frames < 2:
        failures.append(f"{clip.frames} frames")
    return Check(
        name="MotionLoader fields and shapes",
        measured=f"{clip.frames} frames, {len(clip.dof_names)} DOFs, {len(clip.body_names)} "
        "bodies, every value finite",
        failures=tuple(failures),
    )


def _flat(item: float | tuple[float, ...]) -> tuple[float, ...]:
    return item if isinstance(item, tuple) else (item,)


def _frame_rate(clip: Clip) -> Check:
    return Check(
        name="frame rate equal to the control rate",
        measured=f"{clip.fps} fps, control rate {CONTROL_RATE_HZ} Hz",
        failures=()
        if clip.fps == CONTROL_RATE_HZ
        else (f"{clip.fps} fps is not the control rate of {CONTROL_RATE_HZ} Hz",),
    )


def _spec_hash(spec: PhysicsProxySpec, found: str | None) -> Check:
    expected = spec.spec_hash()
    failures: tuple[str, ...] = ()
    if found is None:
        failures = ("the file names no PhysicsProxySpec hash",)
    elif found != expected:
        failures = (f"built for PhysicsProxySpec {found[:12]}, not {expected[:12]}",)
    return Check(
        name="PhysicsProxySpec hash present and current",
        measured=f"{(found or 'none')[:12]}",
        failures=failures,
    )


def _limits(clip: Clip, spec: PhysicsProxySpec) -> Check:
    dofs = {dof.name: dof for link in spec.links if link.joint for dof in link.joint.dofs}
    worst = (0.0, "", 0)
    failures: list[str] = []
    for frame, row in enumerate(clip.dof_positions):
        for name, value in zip(clip.dof_names, row, strict=True):
            dof = dofs[name]
            over = max(dof.lower - value, value - dof.upper, 0.0)
            worst = max(worst, (over, name, frame))
            if over > MOTION_LIMIT_TOLERANCE_RAD and len(failures) < 5:
                failures.append(
                    f"{name} is {math.degrees(over):.2f} deg past its limit at frame {frame}"
                )
    return Check(
        name="joint limits respected",
        measured=f"largest overshoot {math.degrees(worst[0]):.2e} deg",
        failures=tuple(failures),
    )


def soles_above_ground(clip: Clip, spec: PhysicsProxySpec) -> Check:
    lowest = min(
        (min(sole_heights(spec, poses_of(clip, frame)).values()), frame)
        for frame in range(clip.frames)
    )
    return Check(
        name="feet no deeper than 1 cm below the ground",
        measured=f"lowest sole {lowest[0] * 1000:+.1f} mm, frame {lowest[1]}",
        failures=()
        if lowest[0] >= -GROUND_TOLERANCE_M
        else (f"a sole is {-lowest[0] * 1000:.1f} mm below the ground at frame {lowest[1]}",),
    )


def only_feet_on_ground(clip: Clip, spec: PhysicsProxySpec) -> Check:
    """Upright means only the feet reach the ground: every other Link's Collider stays more than
    CONTACT_SOLE_HEIGHT_M above it, the height under which a foot counts as standing. A knee or a
    hand put down fails, though the torso stays above the task's termination height."""
    feet = {f"{side}_foot" for side in ("right", "left")}
    lowest = (math.inf, "", 0)
    failures: list[str] = []
    for frame in range(clip.frames):
        poses = poses_of(clip, frame)
        for link in spec.links:
            if link.name in feet:
                continue
            height = lowest_point(place(link.collider, poses[link.name]))
            lowest = min(lowest, (height, link.name, frame))
            if height <= CONTACT_SOLE_HEIGHT_M and len(failures) < 5:
                failures.append(
                    f"{link.name} is {height * 1000:+.1f} mm off the ground at frame {frame}"
                )
    return Check(
        name="only the feet reach the ground",
        measured=f"lowest other Collider {lowest[1]}, {lowest[0] * 1000:+.0f} mm at frame "
        f"{lowest[2]}; limit above {CONTACT_SOLE_HEIGHT_M * 1000:.0f} mm",
        failures=tuple(failures),
    )


def lowest_point(collider: Placed) -> float:
    """The height of a placed Collider's lowest point."""
    if isinstance(collider, Capsule):
        return min(collider.start[2], collider.end[2]) - collider.radius
    if isinstance(collider, Sphere):
        return collider.center[2] - collider.radius
    return min(
        g.add(collider.center, g.rotate_by(collider.rotation, corner))[2]
        for corner in _corners(collider.half_extents)
    )


def _velocities(clip: Clip) -> Check:
    worst = 0.0
    expected_dofs = dof_velocities(clip.dof_names, clip.dof_positions, clip.fps)
    for stored_row, expected_row in zip(clip.dof_velocities, expected_dofs, strict=True):
        worst = max(worst, *(abs(a - b) for a, b in zip(stored_row, expected_row, strict=True)))
    for column in range(len(clip.body_names)):
        for axis in range(3):
            series = [row[column][axis] for row in clip.body_positions]
            for frame, value in enumerate(finite_difference(series, clip.fps)):
                worst = max(worst, abs(clip.body_linear_velocities[frame][column][axis] - value))
    for frame, row in enumerate(clip.body_angular_velocities):
        for column, value in enumerate(row):
            expected = angular_velocity([r[column] for r in clip.body_rotations], clip.fps)[frame]
            worst = max(worst, _vectors_close(value, expected))
    return Check(
        name="stored velocities consistent with finite differences (PhysX's joint velocity)",
        measured=f"largest difference {worst:.2e} (rad/s or m/s)",
        failures=()
        if worst <= MOTION_VELOCITY_TOLERANCE
        else (f"a stored velocity differs from finite differences by {worst:.3g}",),
    )


def _poses_follow_kinematics(clip: Clip, spec: PhysicsProxySpec) -> Check:
    """The body poses are where forward kinematics puts the Links for the DOF values."""
    worst_position = worst_angle = 0.0
    root = spec.articulation_root
    for frame in range(clip.frames):
        stored = poses_of(clip, frame)
        positions = dict(zip(clip.dof_names, clip.dof_positions[frame], strict=True))
        computed = link_poses(spec, positions, (root, stored[root]))
        for name, (position, rotation) in computed.items():
            worst_position = max(worst_position, _vectors_close(position, stored[name][0]))
            worst_angle = max(worst_angle, g.rotation_angle(rotation, stored[name][1]))
    failures: tuple[str, ...] = ()
    if worst_position > 1e-4 or worst_angle > 1e-4:
        failures = (
            f"body poses are {worst_position * 1000:.2f} mm and "
            f"{math.degrees(worst_angle):.3f} deg off the DOF values' forward kinematics",
        )
    return Check(
        name="body poses follow the DOF values",
        measured=f"within {worst_position * 1000:.1e} mm and {math.degrees(worst_angle):.1e} deg",
        failures=failures,
    )


def _direction_tolerances(
    adjustments: Sequence[Adjustment],
) -> tuple[dict[tuple[int, str], float], set[tuple[int, str]]]:
    """How far each adjusted segment may point from the stock clip's in each frame, by (frame,
    segment). Where the leg IK set a foot down, foot contact wins over the direction, up to
    MOTION_FOOT_CONTACT_DIRECTION_TOLERANCE_RAD. Elsewhere a joint limit or clearance turned the
    joints moving the segment by known amounts, and a rotation-vector change of size a turns a
    segment by at most a, so the segment may point the base tolerance plus their sum away. Also
    returns the (frame, segment) pairs the leg IK set."""
    contact: set[tuple[int, str]] = set()
    turned: dict[tuple[int, str], float] = {}
    for adjustment in adjustments:
        for segment in DOWNSTREAM[adjustment.joint]:
            key = (adjustment.frame, segment)
            if adjustment.reason == "foot contact":
                contact.add(key)
            else:
                turned[key] = turned.get(key, 0.0) + adjustment.amount_rad
    tolerances = {key: MOTION_DIRECTION_TOLERANCE_RAD + amount for key, amount in turned.items()}
    return tolerances | dict.fromkeys(contact, MOTION_FOOT_CONTACT_DIRECTION_TOLERANCE_RAD), contact


def _directions(clip: Clip, stock: Clip, adjustments: Sequence[Adjustment]) -> Check:
    tolerances, contact_keys = _direction_tolerances(adjustments)
    contact: list[float] = []
    failures: list[str] = []
    worst = (0.0, "", 0)
    for frame in range(clip.dance_frames or clip.frames):
        hers, theirs = poses_of(clip, frame), poses_of(stock, frame)
        for link, (child, _) in STOCK_SEGMENTS.items():
            mine = g.unit(g.sub(hers[child][0], hers[link][0]))
            stock_way = g.unit(g.sub(theirs[child][0], theirs[link][0]))
            angle = math.acos(max(-1.0, min(1.0, g.dot(mine, stock_way))))
            tolerance = tolerances.get((frame, link), MOTION_DIRECTION_TOLERANCE_RAD)
            if (frame, link) in contact_keys:
                contact.append(angle)
            elif (frame, link) not in tolerances:
                worst = max(worst, (angle, link, frame))
            if angle > tolerance and len(failures) < 5:
                failures.append(
                    f"{link} is {math.degrees(angle):.2f} deg off the stock clip's at frame "
                    f"{frame}, tolerance {math.degrees(tolerance):.2f} deg"
                )
    ranked = sorted(contact)

    def quantile(share: float) -> float:
        return math.degrees(ranked[min(len(ranked) - 1, int(share * len(ranked)))]) if ranked else 0

    return Check(
        name="each limb segment points the stock clip's way in the dance",
        measured=f"unadjusted: largest {math.degrees(worst[0]):.3f} deg ({worst[1]}, frame "
        f"{worst[2]}), tolerance {math.degrees(MOTION_DIRECTION_TOLERANCE_RAD):g} deg; "
        f"{len(tolerances) - len(contact)} segment-frames turned by a limit or clearance, held "
        f"to the tolerance plus the turn; {len(contact)} leg segment-frames the IK set a foot "
        f"down in: median {quantile(0.5):.2f}, p90 {quantile(0.9):.2f}, p99 {quantile(0.99):.2f}, "
        f"largest {quantile(1.0):.2f} deg, tolerance "
        f"{math.degrees(MOTION_FOOT_CONTACT_DIRECTION_TOLERANCE_RAD):g} deg",
        failures=tuple(failures),
    )


def _root_steps(clip: Clip, stock: Clip, root: str) -> Check:
    """The root Link moves no further between two frames than the stock clip's root at its
    largest, plus MOTION_ROOT_STEP_MARGIN_M."""

    def steps(motion: Clip) -> list[float]:
        index = motion.body_names.index(root)
        path = [row[index] for row in motion.body_positions]
        return [g.norm(g.sub(b, a)) for a, b in itertools.pairwise(path)]

    hers, theirs = steps(clip), steps(stock)
    allowed = max(theirs) + MOTION_ROOT_STEP_MARGIN_M
    frame = max(range(len(hers)), key=lambda i: hers[i])
    return Check(
        name="the root moves no further in one frame than the stock clip's root",
        measured=f"largest step {hers[frame] * 1000:.1f} mm (frames {frame} to {frame + 1}); the "
        f"stock root's largest {max(theirs) * 1000:.1f} mm, allowed {allowed * 1000:.1f} mm",
        failures=tuple(
            f"{root} moves {step * 1000:.1f} mm from frame {i} to {i + 1}, more than "
            f"{allowed * 1000:.1f} mm"
            for i, step in enumerate(hers)
            if step > allowed
        )[:5],
    )


def joint_steps(clip: Clip) -> dict[str, float]:
    """Each joint's largest turn between two frames: a hinge's angle change, a 3-DOF joint's
    rotation angle."""
    names = list(clip.dof_names)
    largest: dict[str, float] = {}
    for name in names:
        joint = name[:-2] if name[-2:] in ("_x", "_y", "_z") else name
        if joint in largest:
            continue
        columns = [names.index(n) for n in names if n == joint or n[:-2] == joint]
        steps = 0.0
        for before, after in zip(clip.dof_positions, clip.dof_positions[1:], strict=False):
            if len(columns) == 1:
                step = abs(after[columns[0]] - before[columns[0]])
            else:
                step = g.rotation_angle(
                    g.from_rotation_vector(
                        (before[columns[0]], before[columns[1]], before[columns[2]])
                    ),
                    g.from_rotation_vector(
                        (after[columns[0]], after[columns[1]], after[columns[2]])
                    ),
                )
            steps = max(steps, step)
        largest[joint] = steps
    return largest


def _steps(clip: Clip, stock: Clip) -> Check:
    hers, theirs = joint_steps(clip), joint_steps(stock)
    excess = {joint: hers[joint] - theirs[joint] for joint in hers}
    worst = max(excess, key=lambda joint: excess[joint])
    return Check(
        name="no joint turns further between two frames than the stock clip's",
        measured=f"largest excess {math.degrees(excess[worst]):+.1f} deg ({worst}: "
        f"{math.degrees(hers[worst]):.1f} against {math.degrees(theirs[worst]):.1f}), "
        f"allowed {math.degrees(MOTION_STEP_EXCESS_RAD):g} deg",
        failures=tuple(
            f"{joint} turns {math.degrees(hers[joint]):.1f} deg in one frame, the stock clip "
            f"{math.degrees(theirs[joint]):.1f}"
            for joint, over in excess.items()
            if over > MOTION_STEP_EXCESS_RAD
        ),
    )


def no_penetration(clip: Clip, spec: PhysicsProxySpec, tolerance: float = 0.0) -> Check:
    """Two non-adjacent Colliders fail when they overlap deeper than `tolerance` times the thinner
    one's full thickness."""
    pairs = [(a.name, b.name) for a, b in non_adjacent_pairs(spec)]
    thinner = {
        (a, b): min(thickness(spec.link(a).collider), thickness(spec.link(b).collider))
        for a, b in pairs
    }
    worst = (math.inf, "", "", 0)
    failures: list[str] = []
    for frame in range(clip.frames):
        for distance, a, b in overlaps(spec, poses_of(clip, frame), pairs):
            if distance < worst[0]:
                worst = (distance, a, b, frame)
            if -distance > tolerance * thinner[a, b] and len(failures) < 5:
                failures.append(
                    f"{a} and {b} overlap by {-distance * 1000:.2g} mm "
                    f"({-distance / thinner[a, b]:.2g} of a thickness) at frame {frame}"
                )
    measured = (
        "no pair came within 1 cm"
        if worst[0] == math.inf
        else f"closest {worst[1]} and {worst[2]}, {worst[0] * 1000:+.2g} mm "
        f"({worst[0] / thinner[worst[1], worst[2]]:+.2g} of a thickness) at frame {worst[3]}"
    )
    return Check(
        name="no Penetration between non-adjacent Links, replayed kinematically"
        + (f", beyond {tolerance:g} of the thinner Collider's thickness" if tolerance else ""),
        measured=measured,
        failures=tuple(failures),
    )
