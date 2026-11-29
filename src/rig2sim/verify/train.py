"""`verify train`: a fixed-seed short training run, measured against perf/history.jsonl."""

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rig2sim.core.clip import ClipFraming, judge_framing
from rig2sim.core.export import ExportedPolicySpec, judge_export
from rig2sim.core.perf import (
    PerfRecord,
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
from rig2sim.verify.host import check_stack_pin, git_commit
from rig2sim.verify.nvml import Gpu, VramSampler, read_gpu, read_gpu_load
from rig2sim.verify.repo import BUILD_DIR, DOTENV, PERF_HISTORY, REPO_ROOT, environment_script

EULA_URL = "https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html"
CLIP_SECONDS = 10


@dataclass(frozen=True)
class Task:
    gym_id: str
    rl_library: str
    algorithm: str
    iterations: int
    seed: int


TASKS = {
    "stock": Task(
        gym_id="IsaacContrib-Humanoid-AMP-Dance-Direct",
        rl_library="skrl",
        algorithm="AMP",
        iterations=400,
        seed=42,
    ),
}
DEFAULT_NUM_ENVS = 4096


def run_train(*, task: str, num_envs: int, rebaseline_reason: str | None, clip: bool) -> int:
    spec = TASKS[task]
    environment = _sim_environment()
    if environment is None or not _sync_sim_group():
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
    load = read_gpu_load()
    noise = find_noise(load.utilisation_percent, load.vram_in_use_mib)
    print(f"training {spec.gym_id} with {num_envs} envs; log: {run_dir / 'train.log'}", flush=True)
    with VramSampler() as vram:
        started = time.perf_counter()
        trained = _run_logged(
            [
                str(environment_script("isaaclab")),
                "train",
                *("--rl_library", spec.rl_library),
                *("--task", spec.gym_id),
                *("--algorithm", spec.algorithm),
                *("--num_envs", str(num_envs)),
                *("--max_iterations", str(spec.iterations)),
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
        vram_samples=vram.samples,
        gpu=gpu.name,
        stack=pin,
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


def _sim_environment() -> dict[str, str] | None:
    """The environment for Isaac Sim processes, or None when the EULA has not been accepted."""
    environment = dict(os.environ)
    if DOTENV.exists():
        for line in DOTENV.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator and not key.lstrip().startswith("#"):
                environment[key.strip()] = value.strip()
    if environment.get("OMNI_KIT_ACCEPT_EULA", "").lower() not in ("yes", "y", "1"):
        print(
            "Isaac Sim needs the NVIDIA Omniverse License Agreement accepted before it runs.\n"
            f"Read {EULA_URL}\n"
            f"and, if you accept it, put OMNI_KIT_ACCEPT_EULA=YES in {DOTENV}"
        )
        return None
    # Isaac Lab prints box-drawing characters; a redirected stdout on Windows is cp1252 otherwise.
    environment["PYTHONUTF8"] = "1"
    return environment


def _sync_sim_group() -> bool:
    """Install the Isaac Lab interpreter's packages, exactly as locked."""
    uv = os.environ.get("UV") or shutil.which("uv")
    if uv is None:
        print("uv is not on PATH; cannot install the sim dependency group")
        return False
    synced = subprocess.run([uv, "sync", "--group", "sim", "--locked"], cwd=REPO_ROOT, check=False)
    return synced.returncode == 0


def _run_logged(command: list[str], *, cwd: Path, environment: dict[str, str], log: Path) -> bool:
    """Run a command with its output in a log file. On failure, print the end of the log."""
    with log.open("wb") as output:
        finished = subprocess.run(
            command, cwd=cwd, env=environment, stdout=output, stderr=subprocess.STDOUT, check=False
        )
    if finished.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        print(f"{command[0]} exited with {finished.returncode}. End of {log}:")
        print("\n".join(tail))
    return finished.returncode == 0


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
    exported = _run_logged(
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

    One env only: the default camera looks at the world origin, which is where a single env sits.
    """
    run_dir = checkpoint.parent.parent
    played = _run_logged(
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
    measured = _run_logged(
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
            f"NVIDIA driver {pin.nvidia_driver.version}, Blender {pin.blender.version}",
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
            f"{'noisy' if record.noise else 'quiet'}",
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
