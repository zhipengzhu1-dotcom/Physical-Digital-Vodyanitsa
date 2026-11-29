"""One record per `verify train` run in perf/history.jsonl, and the comparison with the baseline."""

from pathlib import Path
from typing import Any

from pydantic import (
    AwareDatetime,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    computed_field,
    model_validator,
)

from rig2sim.core.stack import Frozen, StackPin
from rig2sim.core.thresholds import MAX_PEAK_VRAM_MIB, SPEED_TOLERANCE

_DERIVED_FIELDS = ("env_steps_per_s", "s_per_1000_steps")


class PerfRecord(Frozen):
    """A measured training run. Every number is measured, except the two derived rates."""

    recorded_at: AwareDatetime
    task: str
    task_id: str
    num_envs: PositiveInt
    timesteps: PositiveInt
    """Training steps. Each one steps every env once."""
    seed: int
    train_wall_s: PositiveFloat
    """Wall time of the training loop as Isaac Lab reports it. Excludes simulator startup."""
    total_wall_s: PositiveFloat
    """Wall time of the whole training process, startup included."""
    peak_vram_mib: NonNegativeInt
    """Highest whole-device memory use NVML reported while the training process ran."""
    pre_launch_vram_mib: NonNegativeInt
    """Whole-device memory use just before launch: what other programs already held."""
    vram_samples: PositiveInt
    gpu: str
    stack: StackPin
    git_commit: str | None
    baseline: bool
    failures: tuple[str, ...]

    @model_validator(mode="before")
    @classmethod
    def _drop_derived(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {
                key: value
                for key, value in data.items()  # pyright: ignore[reportUnknownVariableType]
                if key not in _DERIVED_FIELDS
            }
        return data

    @computed_field
    @property
    def env_steps_per_s(self) -> float:
        return self.num_envs * self.timesteps / self.train_wall_s

    @computed_field
    @property
    def s_per_1000_steps(self) -> float:
        return 1000 * self.train_wall_s / self.timesteps

    def is_comparable_to(self, other: "PerfRecord") -> bool:
        return (self.task_id, self.num_envs, self.timesteps, self.gpu) == (
            other.task_id,
            other.num_envs,
            other.timesteps,
            other.gpu,
        )


def find_baseline(history: list[PerfRecord], record: PerfRecord) -> PerfRecord | None:
    """The newest baseline record that measured the same task, env count, steps and GPU."""
    baselines = [past for past in history if past.baseline and past.is_comparable_to(record)]
    return baselines[-1] if baselines else None


def judge(record: PerfRecord, baseline: PerfRecord | None) -> list[str]:
    """The INV-08 failures of a run: peak VRAM, and speed against the baseline when one exists."""
    failures: list[str] = []
    if record.peak_vram_mib >= MAX_PEAK_VRAM_MIB:
        failures.append(
            f"peak VRAM {record.peak_vram_mib} MiB is not under the {MAX_PEAK_VRAM_MIB} MiB limit"
        )
    if baseline is not None:
        slowest_allowed = baseline.s_per_1000_steps * (1 + SPEED_TOLERANCE)
        if record.s_per_1000_steps > slowest_allowed:
            failures.append(
                f"{record.s_per_1000_steps:.2f} s per 1000 steps is slower than the baseline "
                f"{baseline.s_per_1000_steps:.2f} s by more than {SPEED_TOLERANCE:.0%}"
            )
    return failures


def load_history(path: Path) -> list[PerfRecord]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [PerfRecord.model_validate_json(line) for line in lines if line.strip()]


def append_record(path: Path, record: PerfRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(record.model_dump_json() + "\n")
