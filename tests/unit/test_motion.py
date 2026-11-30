"""The Retarget of a stock-shaped clip to the synthetic PhysicsProxy, and the validators of a
ReferenceMotion (M3). The stock clip stays out of git (C2), so the clip here is made from the
synthetic proxy's own forward kinematics, with the stock clip's names and 60 fps."""

import dataclasses
import math

import pytest
from proxy_rigs import body

from rig2sim.core import geometry as g
from rig2sim.core.bone_map import propose_bone_map
from rig2sim.core.config import load_config
from rig2sim.core.motion import (
    ENDING_BLEND_FRAMES,
    ENDING_HOLD_FRAMES,
    Adjustment,
    Clip,
    dof_velocities,
    motion_checks,
    no_penetration,
    overlaps,
    poses_of,
    sole_corner_heights,
    sole_heights,
)
from rig2sim.core.proxy import build_proxy
from rig2sim.core.proxy_spec import (
    Box,
    PhysicsProxySpec,
    link_poses,
    rest_positions,
    thickness,
)
from rig2sim.core.retarget import Retargeted, retarget
from rig2sim.core.thresholds import ROLLOUT_PENETRATION_TOLERANCE
from rig2sim.core.units import motion_loader_from_quaternion, quaternion_from_motion_loader
from rig2sim.verify.repo import CONFIG

PROXY = load_config(CONFIG).proxy


def proxy() -> PhysicsProxySpec:
    rig, vertices = body()
    return build_proxy(rig, propose_bone_map(rig), vertices, PROXY)[0]


def stock_like(spec: PhysicsProxySpec, frames: list[dict[str, float]]) -> Clip:
    """A 60 fps clip of the spec's own Links for these DOF values, the torso placed so that the
    lowest sole stays where it is in the first frame, as a stock clip keeps a foot down."""
    dofs = tuple(rest_positions(spec))
    bodies = tuple(link.name for link in spec.links)
    poses = [
        link_poses(spec, values, ("torso", ((0.0, 0.0, 1.0), g.IDENTITY))) for values in frames
    ]
    soles = [min(sole_heights(spec, p).values()) for p in poses]
    poses = [
        {name: (g.add(at, (0.0, 0.0, soles[0] - sole)), turn) for name, (at, turn) in p.items()}
        for p, sole in zip(poses, soles, strict=True)
    ]
    zero_dofs = tuple(tuple(0.0 for _ in dofs) for _ in frames)
    still = tuple(tuple(g.ORIGIN for _ in bodies) for _ in frames)
    return Clip(
        fps=60,
        dof_names=dofs,
        body_names=bodies,
        dof_positions=tuple(tuple(values[name] for name in dofs) for values in frames),
        dof_velocities=zero_dofs,
        body_positions=tuple(tuple(p[name][0] for name in bodies) for p in poses),
        body_rotations=tuple(tuple(p[name][1] for name in bodies) for p in poses),
        body_linear_velocities=still,
        body_angular_velocities=still,
    )


def run(spec: PhysicsProxySpec, frames: list[dict[str, float]]) -> Retargeted:
    foot = spec.link("left_foot").collider
    assert isinstance(foot, Box)
    return retarget(stock_like(spec, frames), spec, foot, 0.8, PROXY.rest_clearance_m)


def swaying(spec: PhysicsProxySpec) -> list[dict[str, float]]:
    """Six frames of the rest pose with the torso leaning and a knee bending further."""
    rest = rest_positions(spec)
    return [
        rest | {"abdomen_y": 0.05 * i, "right_knee": 0.1 * i, "right_hip_y": -0.05 * i}
        for i in range(6)
    ]


def test_the_clip_runs_at_the_control_rate_with_her_lowest_sole_on_the_ground() -> None:
    spec = proxy()
    result = run(spec, swaying(spec))
    assert (result.clip.fps, result.clip.dance_frames) == (30, 3)
    for frame in range(result.clip.frames):
        soles = sole_heights(spec, poses_of(result.clip, frame))
        assert min(soles.values()) == pytest.approx(0.0, abs=1e-12)


def settling(spec: PhysicsProxySpec) -> list[dict[str, float]]:
    """The sway, come to rest at its end. The sway stops at its fastest, and the blend that
    carries its knee on at 6 rad/s moves the root faster than the still stock root ever does."""
    frames = swaying(spec)
    return frames + frames[-1:] * 2


def test_a_retargeted_clip_passes_every_validator() -> None:
    spec = proxy()
    stock = stock_like(spec, settling(spec))
    result = run(spec, settling(spec))
    checks = motion_checks(result.clip, spec, spec.spec_hash(), stock.every(2), result.adjustments)
    assert [failure for check in checks for failure in check.failures] == []


def test_the_dance_ends_in_a_blend_to_a_two_foot_stand_held_for_the_evaluators_window() -> None:
    spec = proxy()
    clip = run(spec, swaying(spec)).clip
    assert clip.dance_frames is not None
    stand = clip.dance_frames + ENDING_BLEND_FRAMES - 1
    assert clip.frames == stand + 1 + ENDING_HOLD_FRAMES
    corners = sole_corner_heights(spec, poses_of(clip, stand))
    assert max(abs(height) for heights in corners.values() for height in heights) < 1e-9
    assert set(clip.dof_positions[stand:]) == {clip.dof_positions[stand]}
    assert set(clip.body_positions[stand:]) == {clip.body_positions[stand]}


def test_the_blend_leaves_the_dance_at_the_rate_of_its_last_step() -> None:
    """The sway is at its fastest in its last frame; the ending carries it on, then stops."""
    spec = proxy()
    clip = run(spec, swaying(spec)).clip
    assert clip.dance_frames is not None
    before, last, after = clip.dof_positions[clip.dance_frames - 2 : clip.dance_frames + 1]
    moving = [i for i, (a, b) in enumerate(zip(before, last, strict=True)) if abs(b - a) > 0.05]
    assert moving
    for i in moving:
        assert after[i] - last[i] == pytest.approx(last[i] - before[i], rel=0.15)


def test_a_clip_with_no_ending_or_a_stand_that_moves_fails() -> None:
    spec = proxy()
    stock = stock_like(spec, swaying(spec)).every(2)
    clip = run(spec, swaying(spec)).clip
    hash_ = spec.spec_hash()
    assert "the clip has no ending" in failures_of(stock, spec, stock, hash_)
    shifted = (*clip.dof_positions[:-1], tuple(v + 0.01 for v in clip.dof_positions[-1]))
    assert "the stand moves by" in failures_of(
        broken(clip, dof_positions=shifted), spec, stock, hash_
    )


def test_a_value_past_a_stock_limit_is_clamped_and_reported() -> None:
    spec = proxy()
    frames = [rest_positions(spec) | {"neck_z": math.radians(52)} for _ in range(2)]
    result = run(spec, frames)
    neck_z = result.clip.dof_names.index("neck_z")
    assert result.clip.dof_positions[0][neck_z] == pytest.approx(math.radians(45))
    first = result.adjustments[0]
    assert (first.frame, first.joint, first.reason) == (0, "neck", "joint limit")
    assert first.amount_rad == pytest.approx(math.radians(7))


def test_an_arm_hanging_into_the_hips_abducts_by_the_smallest_angle_that_clears_them() -> None:
    """At zero the arms hang straight down, into the synthetic rig's wide pelvis."""
    spec = proxy()
    hanging = rest_positions(spec) | {
        f"{s}_shoulder_{a}": 0.0 for s in ("right", "left") for a in "xyz"
    }
    result = run(spec, [hanging, hanging])
    shoulders = [a for a in result.adjustments if a.reason == "clearance"]
    assert {a.joint for a in shoulders} == {"right_shoulder", "left_shoulder"}
    angle = shoulders[0].amount_rad
    poses = poses_of(result.clip, 0)
    pairs = [(f"right_{arm}", "pelvis") for arm in ("upper_arm", "lower_arm", "hand")]
    clearance = min(d for d, _, _ in overlaps(spec, poses, pairs))
    assert clearance >= PROXY.rest_clearance_m
    smaller = result.clip.dof_positions[0]
    names = result.clip.dof_names
    x = smaller[names.index("right_shoulder_x")]
    assert x == pytest.approx(-angle, abs=1e-6)
    assert math.radians(1) < angle < math.radians(60)


def broken(clip: Clip, **changes: object) -> Clip:
    return dataclasses.replace(clip, **changes)  # pyright: ignore[reportArgumentType]


def failures_of(clip: Clip, spec: PhysicsProxySpec, stock: Clip, hash_: str | None) -> str:
    checks = motion_checks(clip, spec, hash_, stock, ())
    return "; ".join(failure for check in checks for failure in check.failures)


def test_each_validator_fails_on_what_it_guards() -> None:
    spec = proxy()
    stock = stock_like(spec, swaying(spec)).every(2)
    clip = run(spec, swaying(spec)).clip
    hash_ = spec.spec_hash()
    sunk = tuple(tuple(g.sub(p, (0.0, 0.0, 0.02)) for p in row) for row in clip.body_positions)
    in_degrees = tuple(tuple(v * 180 / math.pi for v in row) for row in clip.dof_velocities)
    past = tuple(
        tuple(
            math.radians(170) if name == "right_knee" else v
            for name, v in zip(clip.dof_names, row, strict=True)
        )
        for row in clip.dof_positions
    )
    cases = {
        "a sole is 20.0 mm below the ground": broken(clip, body_positions=sunk),
        "a stored velocity differs from finite differences": broken(
            clip, dof_velocities=in_degrees
        ),
        "right_knee is 10.00 deg past its limit": broken(clip, dof_positions=past),
        "fps is not the control rate": broken(clip, fps=60),
    }
    for expected, case in cases.items():
        assert expected in failures_of(case, spec, stock, hash_), expected
    assert "built for PhysicsProxySpec" in failures_of(clip, spec, stock, "0" * 64)
    assert "names no PhysicsProxySpec hash" in failures_of(clip, spec, stock, None)


def test_a_segment_turned_away_from_the_stock_clip_fails() -> None:
    spec = proxy()
    stock = stock_like(spec, swaying(spec)).every(2)
    bent = swaying(spec)
    bent = [values | {"left_elbow": -1.0} for values in bent]
    clip = run(spec, bent).clip
    assert "left_lower_arm is" in failures_of(clip, spec, stock, spec.spec_hash())


def test_the_motion_loader_stores_rotations_scalar_first() -> None:
    xyzw = (0.1, 0.2, 0.3, math.sqrt(1 - 0.14))
    assert motion_loader_from_quaternion(xyzw) == (xyzw[3], 0.1, 0.2, 0.3)
    assert quaternion_from_motion_loader(motion_loader_from_quaternion(xyzw)) == xyzw


def test_arms_left_inside_the_hips_fail_the_penetration_check() -> None:
    spec = proxy()
    hanging = rest_positions(spec) | {
        f"{s}_shoulder_{a}": 0.0 for s in ("right", "left") for a in "xyz"
    }
    unretargeted = stock_like(spec, [hanging] * 4).every(2)
    assert "pelvis and right_lower_arm overlap by" in failures_of(
        unretargeted, spec, unretargeted, spec.spec_hash()
    )


def feet_overlapping(spec: PhysicsProxySpec, depth_m: float) -> Clip:
    """The rest pose with the right foot moved left until the two feet overlap by `depth_m`."""
    clip = stock_like(spec, [rest_positions(spec)])
    pair = [("right_foot", "left_foot")]
    gap = overlaps(spec, poses_of(clip, 0), pair, margin=1.0)[0][0]
    right = clip.body_names.index("right_foot")
    moved = tuple(
        g.add(at, (0.0, gap + depth_m, 0.0)) if index == right else at
        for index, at in enumerate(clip.body_positions[0])
    )
    clip = broken(clip, body_positions=(moved,))
    assert overlaps(spec, poses_of(clip, 0), pair)[0][0] == pytest.approx(-depth_m, abs=1e-9)
    return clip


def test_a_rollout_overlap_within_the_penetration_tolerance_passes() -> None:
    """The tracking Rollout's feet touched by under 0.05 mm at frame 141 (user, 2026-11-30)."""
    spec = proxy()
    touching = feet_overlapping(spec, 0.05e-3)
    assert no_penetration(touching, spec, ROLLOUT_PENETRATION_TOLERANCE).failures == ()
    assert no_penetration(touching, spec).failures, "the ReferenceMotion keeps no tolerance"
    feet = [thickness(spec.link(f"{side}_foot").collider) for side in ("right", "left")]
    deeper = feet_overlapping(spec, 1.5 * ROLLOUT_PENETRATION_TOLERANCE * min(feet))
    failures = no_penetration(deeper, spec, ROLLOUT_PENETRATION_TOLERANCE).failures
    assert len(failures) == 1
    assert "right_foot and left_foot overlap by" in failures[0]


def test_body_poses_off_the_dof_values_fail() -> None:
    spec = proxy()
    stock = stock_like(spec, swaying(spec)).every(2)
    clip = run(spec, swaying(spec)).clip
    turn = g.from_axis_angle((0.0, 0.0, 1.0), math.radians(5))
    head = clip.body_names.index("head")
    rotations = tuple(
        tuple(g.quat_multiply(turn, q) if i == head else q for i, q in enumerate(row))
        for row in clip.body_rotations
    )
    failures = failures_of(broken(clip, body_rotations=rotations), spec, stock, spec.spec_hash())
    assert "off the DOF values' forward kinematics" in failures


def test_joint_velocities_are_child_frame_angular_velocity_as_physx_reads_them() -> None:
    """A steady turn about a fixed axis of the child frame, from a pose turned about all three
    axes, reads as that angular velocity, not as the rate of the rotation-vector components."""
    start = g.from_rotation_vector((0.6, -0.8, 0.5))
    rate = (1.0, 0.5, -0.7)
    frames = [
        g.rotation_vector(g.quat_multiply(start, g.from_rotation_vector(g.scale(rate, t / 30))))
        for t in range(5)
    ]
    names = ("right_shoulder_x", "right_shoulder_y", "right_shoulder_z", "right_elbow")
    rows = [(*vector, 0.1 * t) for t, vector in enumerate(frames)]
    middle = dof_velocities(names, rows, 30)[2]
    assert middle == pytest.approx((*rate, 3.0), abs=1e-9)
    component_rate = [(frames[3][i] - frames[1][i]) * 15 for i in range(3)]
    assert max(abs(a - b) for a, b in zip(component_rate, rate, strict=True)) > 0.1


def test_a_knee_that_jumps_in_one_frame_fails_the_step_check() -> None:
    spec = proxy()
    stock = stock_like(spec, swaying(spec)).every(2)
    clip = run(spec, swaying(spec)).clip
    knee = clip.dof_names.index("right_knee")
    popped = tuple(
        tuple(v + 0.5 if (frame == 1 and i == knee) else v for i, v in enumerate(row))
        for frame, row in enumerate(clip.dof_positions)
    )
    failures = failures_of(broken(clip, dof_positions=popped), spec, stock, spec.spec_hash())
    assert "right_knee turns" in failures


def bent_knee_failures(degrees: float, adjustments: tuple[Adjustment, ...]) -> str:
    """The stock clip's frames with the right knee of frame 1 bent `degrees` further."""
    spec = proxy()
    stock = stock_like(spec, swaying(spec)).every(2)
    frames = swaying(spec)
    frames[2] = frames[2] | {"right_knee": frames[2]["right_knee"] + math.radians(degrees)}
    clip = stock_like(spec, frames).every(2)
    checks = motion_checks(clip, spec, spec.spec_hash(), stock, adjustments)
    return "; ".join(failure for check in checks for failure in check.failures)


def test_a_leg_the_ik_set_down_may_point_away_up_to_the_foot_contact_tolerance() -> None:
    contact = (Adjustment(frame=1, joint="right_knee", reason="foot contact", amount_rad=0.2),)
    assert "right_shin is" not in bent_knee_failures(15, contact)
    assert "right_shin is 25.00 deg off" in bent_knee_failures(25, contact)
    assert "right_shin is 15.00 deg off" in bent_knee_failures(15, ())


def test_a_segment_a_limit_turned_may_point_away_by_the_turn_and_no_more() -> None:
    limit = (Adjustment(frame=1, joint="right_knee", reason="joint limit", amount_rad=0.1),)
    assert "right_shin is" not in bent_knee_failures(math.degrees(0.1), limit)
    assert "right_shin is" in bent_knee_failures(math.degrees(0.1) + 1, limit)


def test_a_root_that_jumps_in_one_frame_fails_the_root_step_check() -> None:
    spec = proxy()
    stock = stock_like(spec, swaying(spec)).every(2)
    clip = run(spec, swaying(spec)).clip
    moved = tuple(
        tuple(g.add(p, (0.1, 0.0, 0.0)) if frame == 1 else p for p in row)
        for frame, row in enumerate(clip.body_positions)
    )
    failures = failures_of(broken(clip, body_positions=moved), spec, stock, spec.spec_hash())
    assert "torso moves 100.0 mm from frame 0 to 1" in failures
