"""ExportedPolicy parity: it must hold for the Policy and fail for a mismatched Policy."""

from hypothesis import given
from hypothesis import strategies as st

from rig2sim.core.export import ExportedPolicySpec, judge_export
from rig2sim.core.thresholds import EXPORT_ACTION_TOLERANCE


def spec(*, error: float, mismatched_error: float) -> ExportedPolicySpec:
    return ExportedPolicySpec(
        task_id="IsaacContrib-Humanoid-AMP-Dance-Direct",
        checkpoint="agent_6400.pt",
        observation_size=81,
        action_size=28,
        control_dt_s=1 / 30,
        parity_samples=4800,
        max_abs_action_error=error,
        mismatched_policy_max_abs_action_error=mismatched_error,
    )


def test_export_that_matches_its_policy_and_not_a_mismatched_one_is_accepted() -> None:
    assert judge_export(spec(error=3.6e-7, mismatched_error=2e-2)) == []


def test_export_that_differs_from_its_policy_is_refused() -> None:
    failures = judge_export(spec(error=2 * EXPORT_ACTION_TOLERANCE, mismatched_error=2e-2))
    assert len(failures) == 1
    assert "differs from the Policy" in failures[0]


def test_parity_that_a_mismatched_policy_also_passes_is_refused_as_vacuous() -> None:
    failures = judge_export(spec(error=0.0, mismatched_error=EXPORT_ACTION_TOLERANCE))
    assert len(failures) == 1
    assert "vacuous" in failures[0]


@given(error=st.floats(0.0, 1.0), mismatched_error=st.floats(0.0, 1.0))
def test_export_is_accepted_exactly_when_only_the_real_policy_passes(
    error: float, mismatched_error: float
) -> None:
    accepted = judge_export(spec(error=error, mismatched_error=mismatched_error)) == []
    real_passes = error <= EXPORT_ACTION_TOLERANCE
    mismatched_passes = mismatched_error <= EXPORT_ACTION_TOLERANCE
    assert accepted == (real_passes and not mismatched_passes)
