"""One record per `verify train` run in perf/history.jsonl, and the comparison with the baseline."""

import statistics
from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    AwareDatetime,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    computed_field,
    model_validator,
)

from rig2sim.core.stack import Frozen, IsaacLabPin, PatchVersionPin, StackPin, VersionPin
from rig2sim.core.thresholds import (
    BASELINE_RUNS,
    MAX_PEAK_VRAM_MIB,
    QUIET_MAX_GPU_UTILISATION,
    QUIET_MAX_VRAM_IN_USE_MIB,
    SPEED_TOLERANCE,
)

_DERIVED_FIELDS = ("env_steps_per_s", "s_per_1000_steps")


class RecordedStack(Frozen):
    """The StackPin a run was recorded at. Records from before MMD Tools became a pin have none."""

    isaaclab: IsaacLabPin
    isaacsim: VersionPin
    python: PatchVersionPin
    nvidia_driver: VersionPin
    blender: PatchVersionPin
    mmd_tools: PatchVersionPin | None = None

    @classmethod
    def of(cls, pin: StackPin) -> "RecordedStack":
        return cls.model_validate(pin.model_dump())

    def trains_like(self, other: "RecordedStack") -> bool:
        """The same components run the training. Blender and MMD Tools never do."""
        return (self.isaaclab, self.isaacsim, self.python, self.nvidia_driver) == (
            other.isaaclab,
            other.isaacsim,
            other.python,
            other.nvidia_driver,
        )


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
    pre_launch_gpu_utilisation: Annotated[float, Field(ge=0, le=100)]
    """Mean GPU utilisation in percent over the seconds before launch."""
    pre_launch_cpu_utilisation: Annotated[float, Field(ge=0, le=100)] | None = None
    """Mean CPU utilisation in percent over all cores, over the same seconds. None in records
    from before it was recorded."""
    power_plan: str | None = None
    """The active Windows power plan at launch, `name (GUID)`. None in records from before it
    was recorded."""
    vram_samples: PositiveInt
    gpu: str
    stack: RecordedStack
    git_commit: str | None
    rebaseline_reason: str | None
    """Set by `verify train --rebaseline`: why the baseline starts again from this run."""
    noise: tuple[str, ...]
    """Why the machine was not quiet before launch. A noisy run is not judged on speed and
    sets no baseline."""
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
        """Same task, env count, steps and GPU, on the same training stack."""
        return (self.task_id, self.num_envs, self.timesteps, self.gpu) == (
            other.task_id,
            other.num_envs,
            other.timesteps,
            other.gpu,
        ) and self.stack.trains_like(other.stack)


def find_noise(gpu_utilisation: float, vram_in_use_mib: int) -> list[str]:
    """Why a machine with this load before launch is not quiet. Empty when it is quiet."""
    noise: list[str] = []
    if gpu_utilisation > QUIET_MAX_GPU_UTILISATION:
        noise.append(
            f"GPU utilisation {gpu_utilisation:.0f}% before launch is over "
            f"{QUIET_MAX_GPU_UTILISATION:.0f}%"
        )
    if vram_in_use_mib > QUIET_MAX_VRAM_IN_USE_MIB:
        noise.append(
            f"{vram_in_use_mib} MiB of VRAM in use before launch is over "
            f"{QUIET_MAX_VRAM_IN_USE_MIB} MiB"
        )
    return noise


def baseline_runs(history: list[PerfRecord], record: PerfRecord) -> list[PerfRecord]:
    """The past runs that set the baseline `record` is judged against.

    They are the first BASELINE_RUNS quiet, passing runs comparable to `record` since the last
    rebaseline, so later runs never move a baseline. Fewer runs mean it is still forming.
    A run that asks for a rebaseline has none: it is the first run of the next baseline.
    """
    if record.rebaseline_reason is not None:
        return []
    comparable = [past for past in history if past.is_comparable_to(record)]
    rebaselines = [
        index for index, past in enumerate(comparable) if past.rebaseline_reason is not None
    ]
    since_rebaseline = comparable[rebaselines[-1] :] if rebaselines else comparable
    usable = [past for past in since_rebaseline if not past.failures and not past.noise]
    return usable[:BASELINE_RUNS]


def baseline_s_per_1000_steps(runs: list[PerfRecord]) -> float | None:
    """The median speed of a complete set of baseline runs, or None while it is forming."""
    if len(runs) < BASELINE_RUNS:
        return None
    return statistics.median(run.s_per_1000_steps for run in runs)


def judge(record: PerfRecord, baseline: float | None) -> list[str]:
    """The INV-08 failures of a run: peak VRAM, and speed against the baseline when one exists.

    `baseline` is in seconds per 1000 training steps. A noisy run is not judged on speed.
    """
    failures: list[str] = []
    if record.peak_vram_mib >= MAX_PEAK_VRAM_MIB:
        failures.append(
            f"peak VRAM {record.peak_vram_mib} MiB is not under the {MAX_PEAK_VRAM_MIB} MiB limit"
        )
    too_slow = baseline is not None and record.s_per_1000_steps > baseline * (1 + SPEED_TOLERANCE)
    if too_slow and not record.noise:
        failures.append(
            f"{record.s_per_1000_steps:.2f} s per 1000 steps is slower than the baseline "
            f"{baseline:.2f} s by more than {SPEED_TOLERANCE:.0%}"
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
