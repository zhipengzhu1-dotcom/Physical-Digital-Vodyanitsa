"""How much of a ReferenceMotion a Rollout covers, on a synthetic clip whose pose never repeats."""

import dataclasses
import math

import pytest
from pydantic import ValidationError

from rig2sim.core import geometry as g
from rig2sim.core.motion import Clip
from rig2sim.core.rollout import (
    COVERAGE_DISTANCE_M,
    ENV_CHOICE_RULE,
    INITIAL_STATE_RULE,
    RolloutRecord,
    choose_env,
    coverage,
    tracking_error,
)

FRAMES = 451
FPS = 30
BODIES = ("torso", "right_hand", "left_foot")


def clip(frames: list[int], offset: g.Vector = (0.0, 0.0, 0.0), heading: float = 0.0) -> Clip:
    """The reference pose at each of `frames`, the whole body moved by `offset` and turned by
    `heading` about the vertical."""
    turn = g.from_axis_angle((0.0, 0.0, 1.0), heading)
    positions: list[tuple[g.Vector, ...]] = []
    for frame in frames:
        torso: g.Vector = (0.01 * frame, 0.0, 1.0)
        hand: g.Vector = (0.3 * math.cos(frame / 10), 0.3 * math.sin(frame / 10), 0.2)
        foot: g.Vector = (4.0 * frame / FRAMES, 0.1, -0.9)
        positions.append(
            tuple(
                g.add(g.rotate_by(turn, point), offset)
                for point in (torso, g.add(torso, hand), g.add(torso, foot))
            )
        )
    zeros = tuple((0.0, 0.0, 0.0) for _ in BODIES)
    return Clip(
        fps=FPS,
        dof_names=("knee",),
        body_names=BODIES,
        dof_positions=tuple((0.0,) for _ in frames),
        dof_velocities=tuple((0.0,) for _ in frames),
        body_positions=tuple(positions),
        body_rotations=tuple(tuple(turn for _ in BODIES) for _ in frames),
        body_linear_velocities=tuple(zeros for _ in frames),
        body_angular_velocities=tuple(zeros for _ in frames),
    )


REFERENCE = clip(list(range(FRAMES)))


def played(frames: int, offset: g.Vector = (0.0, 0.0, 0.0), heading: float = 0.0) -> Clip:
    """A Rollout of the clip from its start for `frames` control steps: each frame is the state
    after a step, so the first is the clip's frame 1."""
    return clip(list(range(1, frames + 1)), offset, heading)


def test_a_rollout_that_plays_the_clip_moves_through_it() -> None:
    measured = coverage(REFERENCE, clip(list(range(300))), COVERAGE_DISTANCE_M)
    assert measured.covered_share == pytest.approx(300 / FRAMES, abs=0.02)
    assert measured.matched_share == 1.0
    assert measured.nearest_frames == tuple(range(300))
    assert measured.windows_visited == 10
    assert measured.backward_jumps == 0
    assert measured.verdict == "moves through the clip"


def test_a_rollout_that_repeats_one_second_loops_a_fragment() -> None:
    measured = coverage(REFERENCE, clip(list(range(30)) * 10), COVERAGE_DISTANCE_M)
    assert measured.covered_share < 40 / FRAMES
    assert measured.windows_visited <= 2
    assert measured.backward_jumps == 9
    assert measured.verdict == "loops a fragment"


def test_where_the_body_stands_and_which_way_it_faces_do_not_count() -> None:
    moved = clip(list(range(300)), offset=(5.0, -3.0, 0.0), heading=math.radians(90))
    measured = coverage(REFERENCE, moved, COVERAGE_DISTANCE_M)
    assert max(measured.nearest_distances_m) == pytest.approx(0.0, abs=1e-9)


def test_a_rollout_in_other_poses_matches_too_little_to_say() -> None:
    far = clip(list(range(300)))
    raised = Clip(
        far.fps,
        far.dof_names,
        far.body_names,
        far.dof_positions,
        far.dof_velocities,
        tuple(
            (frame[0], g.add(frame[1], (0.0, 0.0, 1.0)), frame[2]) for frame in far.body_positions
        ),
        far.body_rotations,
        far.body_linear_velocities,
        far.body_angular_velocities,
    )
    measured = coverage(REFERENCE, raised, COVERAGE_DISTANCE_M)
    assert measured.matched_share == 0.0
    assert measured.covered_share == 0.0
    assert measured.verdict == "too few matches"


def test_the_env_rule_keeps_the_upright_env_pushed_hardest_and_ties_go_low() -> None:
    assert choose_env([True, False, True, True], [0.5, 2.0, 0.9, 0.9]) == 2
    assert choose_env([True, True], [0.0, 0.0]) == 0
    assert choose_env([False, False], [1.0, 2.0]) is None


def record(chosen: int, pushes_on: bool = True) -> dict[str, object]:
    return {
        "task_id": "task",
        "checkpoint": "agent.pt",
        "spec_hash": "0" * 64,
        "pushes_on": pushes_on,
        "candidates": 3,
        "initial_state_rule": INITIAL_STATE_RULE,
        "env_choice_rule": ENV_CHOICE_RULE,
        "upright": (True, False, True),
        "push_speed_totals_m_s": (0.2, 0.9, 0.4),
        "chosen_env": chosen,
        "pushes": ({"step": 10, "speed_m_s": 0.4, "direction_rad": 1.0},) if pushes_on else (),
    }


def test_a_rollout_record_holds_only_the_env_the_rule_chooses() -> None:
    assert RolloutRecord.model_validate(record(2)).chosen_env == 2
    with pytest.raises(ValidationError, match="not the one the rule chooses"):
        RolloutRecord.model_validate(record(1))


def test_tracking_error_is_zero_for_the_clip_itself() -> None:
    measured = tracking_error(REFERENCE, played(300))

    assert measured.frames == 300
    assert measured.mean_joint_error_rad == 0.0
    assert measured.largest_root_drift_m == 0.0
    assert measured.mean_root_turn_rad == 0.0


def test_a_rollout_a_step_behind_the_clip_drifts_by_that_step() -> None:
    """A Rollout that held the clip's frames at its own frame numbers, its first the clip's
    start, would trail the clip by one step: here the torso's 0.01 m per frame."""
    behind = tracking_error(REFERENCE, clip(list(range(300))))

    assert behind.mean_root_drift_m == pytest.approx(0.01)


def test_tracking_error_measures_drift_turn_and_joint_error_frame_by_frame() -> None:
    """A Rollout standing 0.3 m to the side, turned 0.5 rad, with its one DOF 0.2 rad off, and
    lifted: the lift is not drift, which is horizontal."""
    moved = played(300, offset=(0.0, 0.3, 0.5), heading=0.0)
    turned = played(300, heading=0.5)
    bent = dataclasses.replace(moved, dof_positions=tuple((0.2,) for _ in range(300)))

    assert tracking_error(REFERENCE, moved).mean_root_drift_m == pytest.approx(0.3)
    assert tracking_error(REFERENCE, moved).final_root_drift_m == pytest.approx(0.3)
    assert tracking_error(REFERENCE, turned).mean_root_turn_rad == pytest.approx(0.5)
    assert tracking_error(REFERENCE, bent).mean_joint_error_rad == pytest.approx(0.2)
    assert tracking_error(REFERENCE, bent).worst_frame_joint_error_rad == pytest.approx(0.2)


def test_a_rollout_out_of_step_with_the_clip_drifts_from_it() -> None:
    """The clip played from frame 100 holds every pose of the clip and none at its time."""
    late = tracking_error(REFERENCE, clip(list(range(101, 401))))

    assert late.mean_root_drift_m == pytest.approx(1.0)
    assert late.mean_joint_error_rad == 0.0


def test_tracking_error_matches_dofs_by_name() -> None:
    """A Rollout lists its DOFs in the articulation's order, not the ReferenceMotion's."""
    reference = dataclasses.replace(
        clip([0, 1]), dof_names=("knee", "elbow"), dof_positions=((0.1, 0.7), (0.1, 0.7))
    )
    rollout = dataclasses.replace(
        clip([0, 1]), dof_names=("elbow", "knee"), dof_positions=((0.7, 0.1), (0.7, 0.1))
    )

    assert tracking_error(reference, rollout).mean_joint_error_rad == pytest.approx(0.0)


def test_tracking_error_over_a_part_of_the_clip_measures_that_part_alone() -> None:
    """The dance and the ending are measured apart: a Rollout that drifts from frame 250 shows no
    drift over the frames before 200, and its largest drift's frame counts from 200."""
    rows = tuple(
        tuple(g.add(p, (0.0, 0.3, 0.0)) if frame >= 250 else p for p in row)
        for frame, row in enumerate(REFERENCE.body_positions[:301])
    )[1:]
    later = dataclasses.replace(played(300), body_positions=rows)

    before = tracking_error(REFERENCE, later, 0, 200)
    after = tracking_error(REFERENCE, later, 200)
    assert (before.frames, before.largest_root_drift_m) == (199, 0.0)
    assert (after.frames, after.largest_root_drift_frame) == (101, 50)
    assert after.final_root_drift_m == pytest.approx(0.3)
    with pytest.raises(ValueError, match="no frames"):
        tracking_error(REFERENCE, later, 301)
