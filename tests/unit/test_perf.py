"""PerfRecord: the history file round-trips, and a run is judged against the right baseline."""

import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rig2sim.core.perf import (
    PerfRecord,
    RecordedStack,
    append_record,
    baseline_runs,
    baseline_s_per_1000_steps,
    find_noise,
    judge,
    load_history,
)
from rig2sim.core.thresholds import (
    BASELINE_RUNS,
    MAX_PEAK_VRAM_MIB,
    QUIET_MAX_GPU_UTILISATION,
    QUIET_MAX_VRAM_IN_USE_MIB,
    SPEED_TOLERANCE,
)
from rig2sim.verify.cpu import CpuTimes, cpu_utilisation
from rig2sim.verify.repo import PERF_HISTORY

PIN = RecordedStack.model_validate(
    {
        "isaaclab": {"version": "3.0.0", "commit": "39394453ceaac256349ad822e675a93485373667"},
        "isaacsim": {"version": "6.2.0.0"},
        "python": {"version": "3.12.14"},
        "nvidia_driver": {"version": "610.88"},
        "blender": {"version": "5.2.3"},
        "mmd_tools": {"version": "4.5.14"},
    }
)
OTHER_PIN = RecordedStack.model_validate(
    PIN.model_dump() | {"nvidia_driver": {"version": "595.97"}}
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
        "pre_launch_gpu_utilisation": 17.0,
        "vram_samples": 700,
        "gpu": "NVIDIA GeForce RTX 5090",
        "stack": PIN,
        "git_commit": None,
        "rebaseline_reason": None,
        "noise": (),
        "failures": (),
    }
    return PerfRecord(**(fields | changes))


def runs(*train_wall_s: float, **changes: Any) -> list[PerfRecord]:
    return [record(train_wall_s=seconds, **changes) for seconds in train_wall_s]


def test_history_round_trips_through_the_file(tmp_path: Path) -> None:
    history = tmp_path / "perf" / "history.jsonl"
    first = record()
    second = record(train_wall_s=101.5, failures=("too slow",), rebaseline_reason="new driver")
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


def test_baseline_is_the_median_of_the_first_five_runs() -> None:
    history = runs(96.0, 94.0, 100.0, 101.0, 102.0)
    assert baseline_runs(history, record()) == history
    assert baseline_s_per_1000_steps(history) == record(train_wall_s=100.0).s_per_1000_steps


@given(
    first_five=st.lists(st.floats(1.0, 1e4), min_size=BASELINE_RUNS, max_size=BASELINE_RUNS),
    later=st.lists(st.floats(1.0, 1e4), max_size=6),
)
def test_later_runs_never_move_a_baseline(first_five: list[float], later: list[float]) -> None:
    history = runs(*first_five, *later)
    baseline = baseline_s_per_1000_steps(baseline_runs(history, record()))
    expected = statistics.median(run.s_per_1000_steps for run in history[:BASELINE_RUNS])
    assert baseline == expected


def test_baseline_is_still_forming_with_fewer_than_five_runs() -> None:
    history = runs(96.0, 94.0, 100.0, 101.0)
    assert baseline_runs(history, record()) == history
    assert baseline_s_per_1000_steps(history) is None


def test_failed_runs_do_not_set_a_baseline() -> None:
    failed = record(train_wall_s=10.0, failures=("the policy export did not finish",))
    passing = runs(96.0, 94.0, 100.0, 101.0, 102.0)
    assert baseline_runs([failed, *passing], record()) == passing


@pytest.mark.parametrize(
    "difference",
    [
        {"num_envs": 8192},
        {"timesteps": 1600},
        {"gpu": "NVIDIA GeForce RTX 4090"},
        {"task_id": "Another-Task"},
        {"stack": OTHER_PIN},
    ],
)
def test_runs_of_another_measurement_or_stack_pin_do_not_set_the_baseline(
    difference: dict[str, Any],
) -> None:
    history = runs(96.0, 94.0, 100.0, 101.0, 102.0, **difference)
    assert baseline_runs(history, record()) == []


@pytest.mark.parametrize(
    "stack",
    [
        RecordedStack.model_validate(PIN.model_dump() | {"blender": {"version": "5.2.4"}}),
        RecordedStack.model_validate(PIN.model_dump() | {"mmd_tools": None}),
    ],
)
def test_runs_on_another_blender_side_pin_still_set_the_baseline(stack: RecordedStack) -> None:
    history = runs(96.0, 94.0, 100.0, 101.0, 102.0, stack=stack)
    assert baseline_runs(history, record()) == history


def test_rebaseline_starts_the_baseline_again_from_that_run() -> None:
    before = runs(96.0, 94.0, 100.0, 101.0, 102.0)
    rebaseline = record(train_wall_s=120.0, rebaseline_reason="driver 610.88 to 620.10")
    after = runs(121.0, 119.0, 122.0, 118.0, 150.0)
    history = [*before, rebaseline, *after]
    assert baseline_runs(history, record()) == [rebaseline, *after[:4]]


def test_run_that_asks_for_a_rebaseline_has_no_baseline_itself() -> None:
    history = runs(96.0, 94.0, 100.0, 101.0, 102.0)
    assert baseline_runs(history, record(rebaseline_reason="quieter machine")) == []


def test_machine_is_quiet_up_to_both_limits_and_noisy_past_either() -> None:
    assert find_noise(QUIET_MAX_GPU_UTILISATION, QUIET_MAX_VRAM_IN_USE_MIB) == []
    assert len(find_noise(QUIET_MAX_GPU_UTILISATION + 0.1, QUIET_MAX_VRAM_IN_USE_MIB)) == 1
    assert len(find_noise(QUIET_MAX_GPU_UTILISATION, QUIET_MAX_VRAM_IN_USE_MIB + 1)) == 1
    assert len(find_noise(100.0, 3 * QUIET_MAX_VRAM_IN_USE_MIB)) == 2


def test_noisy_runs_do_not_set_a_baseline() -> None:
    noisy = record(train_wall_s=300.0, noise=("GPU utilisation 80% before launch is over 30%",))
    quiet = runs(96.0, 94.0, 100.0, 101.0, 102.0)
    assert baseline_runs([noisy, *quiet], record()) == quiet


@given(slowdown=st.floats(0.0, 5.0))
def test_noisy_run_neither_passes_nor_fails_on_speed(slowdown: float) -> None:
    baseline = record(train_wall_s=100.0).s_per_1000_steps
    noisy = record(train_wall_s=100.0 * (1 + slowdown), noise=("another program held the GPU",))
    assert judge(noisy, baseline) == []


def test_noisy_run_still_fails_on_vram() -> None:
    noisy = record(peak_vram_mib=MAX_PEAK_VRAM_MIB, noise=("another program held the GPU",))
    assert len(judge(noisy, None)) == 1


def test_run_under_the_vram_limit_and_as_fast_as_baseline_passes() -> None:
    assert judge(record(), record().s_per_1000_steps) == []


def test_run_without_a_baseline_is_judged_on_vram_only() -> None:
    assert judge(record(train_wall_s=10_000.0), None) == []


def test_peak_vram_at_the_limit_fails() -> None:
    assert len(judge(record(peak_vram_mib=MAX_PEAK_VRAM_MIB), None)) == 1
    assert judge(record(peak_vram_mib=MAX_PEAK_VRAM_MIB - 1), None) == []


@given(slowdown=st.floats(0.0, 5.0))
def test_run_fails_on_speed_exactly_when_it_exceeds_the_tolerance(slowdown: float) -> None:
    baseline = record(train_wall_s=100.0).s_per_1000_steps
    run = record(train_wall_s=100.0 * (1 + slowdown))
    exceeds = run.s_per_1000_steps > baseline * (1 + SPEED_TOLERANCE)
    assert bool(judge(run, baseline)) == exceeds


@given(speedup=st.floats(0.01, 1.0))
def test_run_no_slower_than_baseline_never_fails_on_speed(speedup: float) -> None:
    baseline = record(train_wall_s=100.0).s_per_1000_steps
    assert judge(record(train_wall_s=100.0 * speedup), baseline) == []


def test_records_from_before_cpu_load_and_power_plan_still_load() -> None:
    first = PERF_HISTORY.read_text(encoding="utf-8").splitlines()[0]
    record = PerfRecord.model_validate_json(first)
    assert record.pre_launch_cpu_utilisation is None
    assert record.power_plan is None


def test_cpu_utilisation_is_busy_time_over_all_time_between_readings() -> None:
    assert cpu_utilisation(CpuTimes(idle=100, total=1000), CpuTimes(idle=400, total=2000)) == 70
    assert cpu_utilisation(None, CpuTimes(idle=0, total=1)) is None
