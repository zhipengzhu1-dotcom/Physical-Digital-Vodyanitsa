"""`verify train`: a fixed-seed short training run, measured against perf/history.jsonl. One
training run at a time: a run refuses to start while another holds TRAIN_LOCK."""

import msvcrt
import os
import re
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from rig2sim.core.clip import ClipFraming, judge_framing
from rig2sim.core.export import ExportedPolicySpec, judge_export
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
from rig2sim.core.stack import StackPin
from rig2sim.core.thresholds import (
    BASELINE_RUNS,
    EXPORT_ACTION_TOLERANCE,
    EXPORT_MISMATCH_WEIGHT_SCALE,
    MAX_PEAK_VRAM_MIB,
    QUIET_MAX_GPU_UTILISATION,
    QUIET_MAX_VRAM_IN_USE_MIB,
    SPEED_TOLERANCE,
)
from rig2sim.verify.cpu import cpu_utilisation, read_cpu_times, read_power_plan
from rig2sim.verify.host import check_stack_pin, git_commit
from rig2sim.verify.nvml import Gpu, VramSampler, read_gpu, read_gpu_load
from rig2sim.verify.process import run_logged
from rig2sim.verify.repo import BUILD_DIR, PERF_HISTORY, REPO_ROOT, environment_script
from rig2sim.verify.simulator import TASKS, Task, sim_environment, sync_sim_group

TRAIN_LOCK: Final = BUILD_DIR / "train.lock"
LOCKED_BYTE: Final = 1 << 20
"""The byte the lock holds, past the holder's note: Windows keeps other processes from reading a
locked byte."""

CLIP_SECONDS = 10
CLIP_CAMERA_EYE_M = (2.5, 2.5, 0.6)
"""Where the clip camera sits relative to the robot's root Link, which it follows and looks at."""
DEFAULT_NUM_ENVS = 4096
ROLLOUTS = 16
"""Timesteps per training iteration in the stock dance task's skrl agent config."""
FULL_RUN_ENV_STEPS = 80_000 * DEFAULT_NUM_ENVS
"""The full run: the stock dance task's agent config trains 80000 timesteps, at 4096 envs. At
another env count a full run keeps these env-steps, so more envs finish it sooner instead of
training longer (user, 2026-11-30: use more VRAM to speed up)."""


def full_run_iterations(num_envs: int) -> int:
    iterations, remainder = divmod(FULL_RUN_ENV_STEPS, num_envs * ROLLOUTS)
    if remainder or not iterations:
        raise ValueError(
            f"{FULL_RUN_ENV_STEPS:,} env-steps are not a whole number of iterations at "
            f"{num_envs} envs"
        )
    return iterations


class TrainingLockedError(Exception):
    """Another training run holds the lock. The message is its note."""


@contextmanager
def training_lock(note: str, path: Path) -> Generator[None]:
    """Hold the training lock, with `note` in the file to name the holder. The operating system
    releases the lock when the holding process ends, so the file a crashed run leaves behind does
    not block the next one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        file.seek(LOCKED_BYTE)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            file.seek(0)
            raise TrainingLockedError(file.read().decode("utf-8").strip()) from None
        try:
            file.seek(0)
            file.truncate()
            file.write(note.encode("utf-8"))
            file.flush()
            yield
        finally:
            file.seek(LOCKED_BYTE)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def run_train(
    *, task: str, num_envs: int, rebaseline_reason: str | None, clip: bool, full: bool
) -> int:
    """`full` trains for the stock task's full run, FULL_RUN_ENV_STEPS, instead of the task's
    short fixed run. Its PerfRecord compares only with other runs of the same length and envs."""
    started = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    note = f"verify train --task {task}, process {os.getpid()}, started {started}"
    try:
        with training_lock(note, TRAIN_LOCK):
            return _train(
                task=task,
                num_envs=num_envs,
                rebaseline_reason=rebaseline_reason,
                clip=clip,
                full=full,
            )
    except TrainingLockedError as holder:
        print(f"FAIL: another training run holds {TRAIN_LOCK}: {holder}")
        return 1


def _train(
    *, task: str, num_envs: int, rebaseline_reason: str | None, clip: bool, full: bool
) -> int:
    spec = TASKS[task]
    iterations = full_run_iterations(num_envs) if full else spec.iterations
    environment = sim_environment()
    if environment is None or not sync_sim_group():
        return 1
    pin, _, drift = check_stack_pin(gpu_required=True)
    gpu = read_gpu()
    if drift or gpu is None:
        for line in drift:
            print(f"StackPin drift: {line}")
        return 1

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = BUILD_DIR / "train" / task / stamp
    run_dir.mkdir(parents=True)
    cpu_before = read_cpu_times()
    load = read_gpu_load()
    cpu_load = cpu_utilisation(cpu_before, read_cpu_times())
    power_plan = read_power_plan()
    noise = find_noise(load.utilisation_percent, load.vram_in_use_mib)
    print(f"training {spec.gym_id} with {num_envs} envs; log: {run_dir / 'train.log'}", flush=True)
    with VramSampler() as vram:
        started = time.perf_counter()
        trained = run_logged(
            [
                sys.executable,
                *("-m", "rig2sim.sim.train"),
                *("--rl_library", spec.rl_library),
                *("--task", spec.gym_id),
                *("--algorithm", spec.algorithm),
                *("--num_envs", str(num_envs)),
                *("--max_iterations", str(iterations)),
                *("--seed", str(spec.seed)),
            ],
            cwd=run_dir,
            environment=environment,
            log=run_dir / "train.log",
        )
        total_wall_s = time.perf_counter() - started
    if not trained:
        return 1

    checkpoint = _final_checkpoint(run_dir)
    failures: list[str] = []
    record = PerfRecord(
        recorded_at=datetime.now(UTC),
        task=task,
        task_id=spec.gym_id,
        num_envs=_trained_num_envs(checkpoint),
        timesteps=_timesteps(checkpoint),
        seed=spec.seed,
        train_wall_s=_training_loop_seconds(run_dir / "train.log"),
        total_wall_s=total_wall_s,
        peak_vram_mib=vram.peak_mib,
        pre_launch_vram_mib=load.vram_in_use_mib,
        pre_launch_gpu_utilisation=load.utilisation_percent,
        pre_launch_cpu_utilisation=cpu_load,
        power_plan=power_plan,
        vram_samples=vram.samples,
        gpu=gpu.name,
        stack=RecordedStack.of(pin),
        git_commit=git_commit(),
        rebaseline_reason=rebaseline_reason,
        noise=tuple(noise),
        failures=(),
    )
    if record.num_envs != num_envs:
        failures.append(f"asked for {num_envs} envs but the run trained {record.num_envs}")

    baseline = baseline_runs(load_history(PERF_HISTORY), record)
    failures += judge(record, baseline_s_per_1000_steps(baseline))

    export_dir = BUILD_DIR / "export" / task / stamp
    exported = _export_policy(spec, checkpoint, export_dir, environment)
    if exported is None:
        failures.append("the policy export did not finish")
    else:
        failures += judge_export(exported)

    clip_path = None
    framing = None
    if clip and exported is not None:
        clip_steps = round(CLIP_SECONDS / exported.control_dt_s)
        clip_path = _record_clip(spec, checkpoint, environment, clip_steps)
    if clip_path is not None:
        framing = _measure_clip_framing(clip_path, environment)
    if framing is not None:
        failures += judge_framing(framing)
    elif clip:
        failures.append("no clip was recorded and measured")

    record = record.model_copy(update={"failures": tuple(failures)})
    append_record(PERF_HISTORY, record)
    _print_summary(task, spec, gpu, pin, record, baseline, exported, clip_path, framing)
    return 1 if failures else 0


def _final_checkpoint(run_dir: Path) -> Path:
    """The checkpoint Isaac Lab writes after the last training step, named agent_<timesteps>.pt."""
    checkpoints = list(run_dir.glob("logs/*/*/*/checkpoints/agent_*.pt"))
    if not checkpoints:
        raise RuntimeError(f"training exited 0 but wrote no checkpoint under {run_dir}")
    return max(checkpoints, key=_timesteps)


def _timesteps(checkpoint: Path) -> int:
    return int(checkpoint.stem.removeprefix("agent_"))


def _trained_num_envs(checkpoint: Path) -> int:
    """The env count Isaac Lab recorded for the run, in the config beside the checkpoints."""
    env_yaml = checkpoint.parent.parent / "params" / "env.yaml"
    match = re.search(r"^\s+num_envs: (\d+)$", env_yaml.read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise RuntimeError(f"no num_envs in {env_yaml}")
    return int(match.group(1))


def _training_loop_seconds(log: Path) -> float:
    match = re.search(
        r"^Training time: ([0-9.]+) seconds", log.read_text(encoding="utf-8"), re.MULTILINE
    )
    if match is None:
        raise RuntimeError(f"no 'Training time' line in {log}")
    return float(match.group(1))


def _export_policy(
    spec: Task, checkpoint: Path, export_dir: Path, environment: dict[str, str]
) -> ExportedPolicySpec | None:
    export_dir.mkdir(parents=True)
    exported = run_logged(
        [
            sys.executable,
            *("-m", "rig2sim.sim.export_policy"),
            *("--task", spec.gym_id),
            *("--algorithm", spec.algorithm),
            *("--checkpoint", str(checkpoint)),
            *("--out", str(export_dir)),
        ],
        cwd=export_dir,
        environment=environment,
        log=export_dir / "export.log",
    )
    spec_file = export_dir / "exported_policy.json"
    if not exported or not spec_file.exists():
        return None
    return ExportedPolicySpec.model_validate_json(spec_file.read_text(encoding="utf-8"))


def _record_clip(
    spec: Task, checkpoint: Path, environment: dict[str, str], steps: int
) -> Path | None:
    """Play the Policy for `steps` env steps with Isaac Lab's own player; return its video.

    One env, filmed by a camera that follows the root Link of the task's `robot` asset. Isaac Lab
    forwards the `env.viewer` overrides to its Kit visualizer.
    """
    eye = ",".join(f"{value:g}" for value in CLIP_CAMERA_EYE_M)
    run_dir = checkpoint.parent.parent
    played = run_logged(
        [
            str(environment_script("isaaclab")),
            "play",
            *("--rl_library", spec.rl_library),
            *("--task", spec.gym_id),
            *("--algorithm", spec.algorithm),
            *("--checkpoint", str(checkpoint)),
            *("--num_envs", "1"),
            "--video",
            *("--video_length", str(steps)),
            "env.viewer.origin_type=asset_root",
            "env.viewer.asset_name=robot",
            f"env.viewer.eye=[{eye}]",
            "env.viewer.lookat=[0,0,0]",
        ],
        cwd=run_dir,
        environment=environment,
        log=run_dir / "play.log",
    )
    videos = sorted(run_dir.glob("videos/play/*.mp4"))
    return videos[-1] if played and videos else None


def _measure_clip_framing(clip_path: Path, environment: dict[str, str]) -> ClipFraming | None:
    """Decode the clip with the Isaac Lab interpreter's packages and measure its framing."""
    framing_file = clip_path.with_suffix(".framing.json")
    measured = run_logged(
        [
            sys.executable,
            *("-m", "rig2sim.sim.clip_framing"),
            *("--clip", str(clip_path)),
            *("--out", str(framing_file)),
        ],
        cwd=clip_path.parent,
        environment=environment,
        log=clip_path.with_suffix(".framing.log"),
    )
    if not measured or not framing_file.exists():
        return None
    return ClipFraming.model_validate_json(framing_file.read_text(encoding="utf-8"))


def _baseline_summary(record: PerfRecord, baseline: list[PerfRecord]) -> str:
    speed = baseline_s_per_1000_steps(baseline)
    if speed is not None:
        judged = (
            "not judged, the machine was not quiet"
            if record.noise
            else f"tolerance +{SPEED_TOLERANCE:.0%}"
        )
        return (
            f"{speed:.2f} s per 1000 steps, the median of {BASELINE_RUNS} runs from "
            f"{baseline[0].recorded_at:%Y-%m-%d %H:%M}Z to {baseline[-1].recorded_at:%H:%M}Z; "
            f"this run {record.s_per_1000_steps / speed - 1:+.1%} ({judged})"
        )
    counted = len(baseline) + (0 if record.failures or record.noise else 1)
    forming = f"forming, {counted} of {BASELINE_RUNS} runs so far; speed not judged"
    if record.rebaseline_reason is None:
        return forming
    return f"{forming}. Rebaselined: {record.rebaseline_reason}"


def _print_summary(
    task: str,
    spec: Task,
    gpu: Gpu,
    pin: StackPin,
    record: PerfRecord,
    baseline: list[PerfRecord],
    exported: ExportedPolicySpec | None,
    clip_path: Path | None,
    framing: ClipFraming | None,
) -> None:
    rows = [
        ("GPU", f"{gpu.name}, {gpu.total_mib} MiB, driver {gpu.driver}"),
        (
            "StackPin",
            f"Isaac Lab {pin.isaaclab.version} ({pin.isaaclab.commit[:7]}), "
            f"Isaac Sim {pin.isaacsim.version}, Python {pin.python.version}, "
            f"NVIDIA driver {pin.nvidia_driver.version}, Blender {pin.blender.version}, "
            f"MMD Tools {pin.mmd_tools.version}",
        ),
        ("Task", f"{spec.gym_id}, {spec.rl_library} {spec.algorithm}, seed {record.seed}"),
        (
            "Run",
            f"{record.num_envs} envs x {record.timesteps} steps = "
            f"{record.num_envs * record.timesteps:,} env-steps",
        ),
        (
            "Training loop",
            f"{record.train_wall_s:.1f} s, {record.env_steps_per_s:,.0f} env-steps/s, "
            f"{record.s_per_1000_steps:.2f} s per 1000 steps (measured)",
        ),
        ("Whole process", f"{record.total_wall_s:.1f} s, startup included (measured)"),
        (
            "Peak VRAM",
            f"{record.peak_vram_mib} MiB whole device over {record.vram_samples} NVML samples "
            f"(limit {MAX_PEAK_VRAM_MIB})",
        ),
        (
            "Before launch",
            f"GPU utilisation {record.pre_launch_gpu_utilisation:.0f}% "
            f"(quiet up to {QUIET_MAX_GPU_UTILISATION:.0f}%), "
            f"{record.pre_launch_vram_mib} MiB in use (quiet up to {QUIET_MAX_VRAM_IN_USE_MIB}): "
            f"{'noisy' if record.noise else 'quiet'}; CPU utilisation "
            + (
                "unknown"
                if record.pre_launch_cpu_utilisation is None
                else f"{record.pre_launch_cpu_utilisation:.0f}%"
            )
            + f", power plan {record.power_plan or 'unknown'}",
        ),
    ]
    rows.append(("Baseline", _baseline_summary(record, baseline)))
    if exported is not None:
        rows.append(
            (
                "ExportedPolicy",
                f"max action error {exported.max_abs_action_error:.2e} over "
                f"{exported.parity_samples} recorded observations "
                f"(limit {EXPORT_ACTION_TOLERANCE:.0e}); a Policy with weights scaled by "
                f"{EXPORT_MISMATCH_WEIGHT_SCALE} differs by "
                f"{exported.mismatched_policy_max_abs_action_error:.2e}",
            )
        )
    if clip_path is not None:
        rows.append(("Clip", str(clip_path)))
    if framing is not None:
        rows.append(
            (
                "Clip framing",
                f"subject clear of the frame border in {framing.frames_framed} of "
                f"{framing.frames} frames looked at",
            )
        )
    rows.append(("Record", f"appended to {PERF_HISTORY.relative_to(REPO_ROOT)}"))

    print(f"\n== verify train --task {task} ==")
    for label, value in rows:
        print(f"{label:<15}{value}")
    for reason in record.noise:
        print(f"NOISY: {reason}")
    for failure in record.failures:
        print(f"FAIL: {failure}")
    print("FAIL" if record.failures else "PASS")
