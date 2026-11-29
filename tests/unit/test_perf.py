"""PerfRecord: the history file round-trips, and a run is judged against the right baseline."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rig2sim.core.perf import PerfRecord, append_record, find_baseline, judge, load_history
from rig2sim.core.stack import StackPin
from rig2sim.core.thresholds import MAX_PEAK_VRAM_MIB, SPEED_TOLERANCE

PIN = StackPin.model_validate(
    {
        "isaaclab": {"version": "3.0.0", "commit": "39394453ceaac256349ad822e675a93485373667"},
        "isaacsim": {"version": "6.2.0.0"},
        "python": {"version": "3.12.14"},
        "nvidia_driver": {"version": "610.88"},
        "blender": {"version": "5.2.3"},
    }
)


def record(**changes: Any) -> PerfRecord:
    fields: dict[str, Any] = {
        "recorded_at": datetime(2026, 11, 29, 6, 0, tzinfo=UTC),
        "task": "stock",
        "task_id": "IsaacContrib-Humanoid-AMP-Dance-Direct",
        "num_envs": 4096,
        "timesteps": 3200,
        "seed": 42,
        "train_wall_s": 100.0,
        "total_wall_s": 150.0,
        "peak_vram_mib": 12000,
        "pre_launch_vram_mib": 5000,
        "vram_samples": 700,
        "gpu": "NVIDIA GeForce RTX 5090",
        "stack": PIN,
        "git_commit": None,
        "baseline": False,
        "failures": (),
    }
    return PerfRecord(**(fields | changes))


def test_history_round_trips_through_the_file(tmp_path: Path) -> None:
    history = tmp_path / "perf" / "history.jsonl"
    first = record(baseline=True)
    second = record(train_wall_s=101.5, failures=("too slow",))
    append_record(history, first)
    append_record(history, second)
    assert load_history(history) == [first, second]


def test_missing_history_is_empty(tmp_path: Path) -> None:
    assert load_history(tmp_path / "history.jsonl") == []


def test_history_lines_carry_the_derived_rates(tmp_path: Path) -> None:
    history = tmp_path / "history.jsonl"
    append_record(history, record())
    line = history.read_text(encoding="utf-8")
    assert '"env_steps_per_s":131072.0' in line
    assert '"s_per_1000_steps":31.25' in line


@given(
    num_envs=st.integers(1, 65536),
    timesteps=st.integers(1, 1_000_000),
    wall=st.floats(0.01, 1e6),
)
def test_rates_agree_with_the_work_done(num_envs: int, timesteps: int, wall: float) -> None:
    run = record(num_envs=num_envs, timesteps=timesteps, train_wall_s=wall)
    assert run.env_steps_per_s * wall == pytest.approx(num_envs * timesteps)  # pyright: ignore[reportUnknownMemberType]
    assert run.s_per_1000_steps * timesteps == pytest.approx(1000 * wall)  # pyright: ignore[reportUnknownMemberType]


def test_baseline_is_the_newest_comparable_baseline_record() -> None:
    old = record(baseline=True, train_wall_s=90.0)
    new = record(baseline=True, train_wall_s=95.0)
    not_a_baseline = record(train_wall_s=80.0)
    assert find_baseline([old, new, not_a_baseline], record()) == new


@pytest.mark.parametrize(
    "difference",
    [
        {"num_envs": 8192},
        {"timesteps": 1600},
        {"gpu": "NVIDIA GeForce RTX 4090"},
        {"task_id": "Another-Task"},
    ],
)
def test_baseline_of_a_different_measurement_is_not_used(difference: dict[str, Any]) -> None:
    assert find_baseline([record(baseline=True, **difference)], record()) is None


def test_run_under_the_vram_limit_and_as_fast_as_baseline_passes() -> None:
    assert judge(record(), record(baseline=True)) == []


def test_first_run_without_a_baseline_is_judged_on_vram_only() -> None:
    assert judge(record(train_wall_s=10_000.0), None) == []


def test_peak_vram_at_the_limit_fails() -> None:
    assert len(judge(record(peak_vram_mib=MAX_PEAK_VRAM_MIB), None)) == 1
    assert judge(record(peak_vram_mib=MAX_PEAK_VRAM_MIB - 1), None) == []


@given(slowdown=st.floats(0.0, 5.0))
def test_run_fails_on_speed_exactly_when_it_exceeds_the_tolerance(slowdown: float) -> None:
    baseline = record(baseline=True, train_wall_s=100.0)
    run = record(train_wall_s=100.0 * (1 + slowdown))
    exceeds = run.s_per_1000_steps > baseline.s_per_1000_steps * (1 + SPEED_TOLERANCE)
    assert bool(judge(run, baseline)) == exceeds


@given(speedup=st.floats(0.01, 1.0))
def test_run_no_slower_than_baseline_never_fails_on_speed(speedup: float) -> None:
    baseline = record(baseline=True, train_wall_s=100.0)
    assert judge(record(train_wall_s=100.0 * speedup), baseline) == []
