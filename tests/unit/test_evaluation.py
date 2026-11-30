"""Evaluation: one M4 measurement, as sim/evaluate.py writes it."""

from typing import Any

import pytest
from pydantic import ValidationError

from rig2sim.core.evaluation import (
    EVALUATION_ENVS,
    EVALUATION_SECONDS,
    INITIAL_STATE_RULE,
    UPRIGHT_RULE,
    Evaluation,
    judge_evaluation,
    upright_by_start,
)


def evaluation(**changes: Any) -> Evaluation:
    fields: dict[str, Any] = {
        "task_id": "IsaacContrib-Humanoid-AMP-Dance-Direct",
        "checkpoint": "best_agent.pt",
        "pushes": True,
        "envs": EVALUATION_ENVS,
        "seconds": EVALUATION_SECONDS,
        "control_steps": 300,
        "reference_body": "torso",
        "termination_height_m": 0.5,
        "upright_envs": 215,
        "pushes_applied": 735,
        "initial_state_rule": INITIAL_STATE_RULE,
        "upright_rule": UPRIGHT_RULE,
        "torque_peak_n_m": {"right_knee": 210.0},
        "torque_rms_n_m": {"right_knee": 60.0},
        "torque_rule": "peak and RMS while upright",
        "at_position_limit_share": {"right_knee": 0.02},
        "at_effort_limit_share": {"right_knee": 0.1},
        "limit_rule": "share of samples at a limit while upright",
    }
    merged = fields | changes
    upright = min(merged["upright_envs"], merged["envs"])
    merged.setdefault("fell_at_step", (None,) * upright + (120,) * (merged["envs"] - upright))
    return Evaluation(**merged)


def test_result_round_trips_through_json() -> None:
    result = evaluation()
    assert Evaluation.model_validate_json(result.model_dump_json()) == result
    assert result.upright_fraction == 215 / 256


def test_more_upright_envs_than_envs_is_refused() -> None:
    with pytest.raises(ValidationError, match="257 upright envs out of 256"):
        evaluation(upright_envs=257)


def test_pushes_in_a_measurement_without_pushes_are_refused() -> None:
    with pytest.raises(ValidationError, match="without pushes"):
        evaluation(pushes=False)
    assert evaluation(pushes=False, pushes_applied=0).upright_envs == 215


def test_m4_passes_at_80_percent_upright_under_pushes() -> None:
    assert judge_evaluation(evaluation(upright_envs=205)) == []
    assert judge_evaluation(evaluation(upright_envs=256)) == []


def test_m4_fails_under_80_percent_upright_under_pushes() -> None:
    assert judge_evaluation(evaluation(upright_envs=204)) == [
        "dance: 204 of 256 envs upright under pushes, 79.7%, is under 80%"
    ]
    assert judge_evaluation(evaluation(upright_envs=204, segment="ending")) == [
        "ending: 204 of 256 envs upright under pushes, 79.7%, is under 80%"
    ]


def test_m4_judges_only_the_measurement_with_pushes() -> None:
    with pytest.raises(ValueError, match="with pushes"):
        judge_evaluation(evaluation(pushes=False, pushes_applied=0))


def test_the_upright_share_is_read_by_start_time() -> None:
    """Env i starts at i*T/N, so the last envs start near the clip's end."""
    result = evaluation(fell_at_step=(None,) * 215 + (120,) * 41)
    early, middle, late = upright_by_start(result)
    assert (early, middle) == (1.0, 1.0)
    assert late == pytest.approx(1 - 41 / 85)


def test_falls_that_do_not_add_up_to_the_count_are_refused() -> None:
    with pytest.raises(ValidationError):
        evaluation(fell_at_step=(None,) * 256)
