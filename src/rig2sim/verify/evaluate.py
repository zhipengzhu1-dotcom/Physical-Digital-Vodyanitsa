"""`verify evaluate`: the M4 measurement of one Policy, without and with pushes, over the
ReferenceMotion's dance and, where it has one, its ending, each on its own. For a task on the
PhysicsProxy it also records a 10 s Rollout, measures how much of the ReferenceMotion it covers,
and renders it beside the ReferenceMotion's replay, both with the camera following the torso. Then
it records a Rollout over the whole clip, without and with pushes, and measures how far each is
from the ReferenceMotion frame by frame (D1)."""

import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from rig2sim.core.evaluation import (
    SEGMENTS,
    Evaluation,
    Segment,
    judge_evaluation,
    upright_by_start,
)
from rig2sim.core.motion import Clip
from rig2sim.core.proxy_spec import PhysicsProxySpec
from rig2sim.core.rollout import (
    COVERAGE_DISTANCE_M,
    REPORTED_DISTANCES_M,
    Coverage,
    TrackingError,
    coverage,
    tracking_error,
)
from rig2sim.verify.host import check_stack_pin
from rig2sim.verify.motion import MOTION_FILE, REPLAY_FILE, read_clip, render_replay
from rig2sim.verify.process import run_logged
from rig2sim.verify.proxy import SPEC_FILE
from rig2sim.verify.repo import BUILD_DIR, REPO_ROOT
from rig2sim.verify.simulator import TASKS, Task, sim_environment, sync_sim_group


def run_evaluate(*, task: str, checkpoint: Path) -> int:
    spec = TASKS[task]
    if not checkpoint.is_file():
        print(f"no checkpoint at {checkpoint}")
        return 1
    proxy = (
        PhysicsProxySpec.model_validate_json(SPEC_FILE.read_text(encoding="utf-8"))
        if spec.on_proxy
        else None
    )
    if proxy is not None:
        trained_for = policy_spec_hash(checkpoint)
        if trained_for != proxy.spec_hash():
            named = (trained_for or "none")[:12]
            print(
                f"FAIL: {checkpoint} was trained for PhysicsProxySpec {named}, "
                f"not {proxy.spec_hash()[:12]} (INV-09)"
            )
            return 1
    environment = sim_environment()
    if environment is None or not sync_sim_group():
        return 1
    _, _, drift = check_stack_pin(gpu_required=True)
    for line in drift:
        print(f"StackPin drift: {line}")
    if drift:
        return 1

    out_dir = BUILD_DIR / "evaluate" / task / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True)
    print(f"evaluating {checkpoint}; logs in {out_dir}", flush=True)
    segments: tuple[Segment, ...] = (
        SEGMENTS if proxy is not None and read_clip(MOTION_FILE)[0].dance_frames else ("dance",)
    )
    measured: dict[Segment, tuple[Evaluation, Evaluation]] = {}
    for segment in segments:
        calm = _measure(spec, checkpoint, False, segment, out_dir, environment)
        pushed = _measure(spec, checkpoint, True, segment, out_dir, environment)
        if calm is None or pushed is None:
            return 1
        measured[segment] = (calm, pushed)

    print(f"\n== verify evaluate --task {task} ==")
    print(f"Checkpoint     {checkpoint}")
    first = measured["dance"][0]
    print(f"Initial states {first.initial_state_rule}")
    print(f"Upright        {first.upright_rule}")
    print(f"Torque         {first.torque_rule}")
    print(f"At a limit     {first.limit_rule}")
    for segment, (calm, pushed) in measured.items():
        print(f"-- {segment}")
        for result in (calm, pushed):
            condition = (
                f"with pushes ({result.pushes_applied} applied)"
                if result.pushes
                else "without pushes"
            )
            print(
                f"{result.upright_envs} of {result.envs} envs upright for {result.seconds:g} s "
                f"{condition}: {result.upright_fraction:.1%}; by start time, the {segment}'s "
                f"first, middle and last third: "
                f"{', '.join(f'{share:.0%}' for share in upright_by_start(result))}"
            )
        print(
            f"{'Joint':<18}{'peak N m':>10}{'RMS N m':>9}{'at pos':>8}{'at eff':>8}"
            f"{'| pushes: peak':>15}{'RMS':>8}{'at pos':>8}{'at eff':>8}"
        )
        for joint in calm.torque_peak_n_m:
            print(
                f"{joint:<18}{calm.torque_peak_n_m[joint]:>10.1f}"
                f"{calm.torque_rms_n_m[joint]:>9.1f}{calm.at_position_limit_share[joint]:>8.1%}"
                f"{calm.at_effort_limit_share[joint]:>8.1%}"
                f"{pushed.torque_peak_n_m[joint]:>15.1f}{pushed.torque_rms_n_m[joint]:>8.1f}"
                f"{pushed.at_position_limit_share[joint]:>8.1%}"
                f"{pushed.at_effort_limit_share[joint]:>8.1%}"
            )
    if proxy is not None and not (
        _rollout(spec, proxy, checkpoint, out_dir, environment)
        and _tracking(spec, proxy, checkpoint, out_dir, environment)
    ):
        return 1
    print(f"Results        {out_dir.relative_to(REPO_ROOT).as_posix()}")
    failures = [failure for _, pushed in measured.values() for failure in judge_evaluation(pushed)]
    for failure in failures:
        print(f"FAIL: {failure}")
    print("FAIL" if failures else "PASS")
    return 1 if failures else 0


def policy_spec_hash(checkpoint: Path) -> str | None:
    """The PhysicsProxySpec hash in the task config Isaac Lab keeps beside the checkpoints."""
    env_yaml = checkpoint.parent.parent / "params" / "env.yaml"
    if not env_yaml.exists():
        return None
    match = re.search(r"^spec_hash: (\S+)$", env_yaml.read_text(encoding="utf-8"), re.MULTILINE)
    return None if match is None else match.group(1).strip("'\"")


def _measure(
    spec: Task,
    checkpoint: Path,
    pushes: bool,
    segment: Segment,
    out_dir: Path,
    environment: dict[str, str],
) -> Evaluation | None:
    """One condition over one segment in its own Isaac Lab process."""
    name = f"{segment}-{'pushes' if pushes else 'no-pushes'}"
    result_file = out_dir / f"{name}.json"
    measured = run_logged(
        [
            sys.executable,
            *("-m", "rig2sim.sim.evaluate"),
            *("--task", spec.gym_id),
            *("--algorithm", spec.algorithm),
            *("--checkpoint", str(checkpoint.resolve())),
            *(["--pushes"] if pushes else []),
            *("--segment", segment),
            *("--out", str(result_file)),
        ],
        cwd=out_dir,
        environment=environment,
        log=out_dir / f"{name}.log",
    )
    if not measured or not result_file.exists():
        return None
    return Evaluation.model_validate_json(result_file.read_text(encoding="utf-8"))


def _rollout(
    spec: Task,
    proxy: PhysicsProxySpec,
    checkpoint: Path,
    out_dir: Path,
    environment: dict[str, str],
) -> bool:
    """Record the Rollout, measure its coverage of the ReferenceMotion, render the clip pair."""
    reference, _ = read_clip(MOTION_FILE)
    rollout = _record(spec, proxy, checkpoint, out_dir, environment, "rollout", [])
    if rollout is None:
        return False
    coverages = [coverage(reference, rollout, distance) for distance in REPORTED_DISTANCES_M]
    (out_dir / "coverage.json").write_text(
        "[" + ",\n".join(entry.model_dump_json() for entry in coverages) + "]\n", encoding="utf-8"
    )
    _print_coverage(coverages)
    clip = out_dir / "rollout.mp4"
    pair = out_dir / "rollout-beside-reference.mp4"
    if not render_replay(proxy, rollout, {}, clip) or not run_logged(
        [
            sys.executable,
            *("-m", "rig2sim.sim.side_by_side"),
            *("--left", str(clip), "--right", str(REPLAY_FILE), "--out", str(pair)),
        ],
        cwd=out_dir,
        environment=environment,
        log=out_dir / "side_by_side.log",
    ):
        print("FAIL: the clip pair was not rendered")
        return False
    print(
        f"Clip pair      {pair.relative_to(REPO_ROOT).as_posix()} (Rollout left, reference right)"
    )
    return True


def _record(
    spec: Task,
    proxy: PhysicsProxySpec,
    checkpoint: Path,
    out_dir: Path,
    environment: dict[str, str],
    name: str,
    options: list[str],
) -> Clip | None:
    """Record a Rollout as `name`.npz in its own Isaac Lab process and read it back. When no
    candidate env stays upright it is the fall of the env that stood longest, and this says so."""
    rollout_file = out_dir / f"{name}.npz"
    recorded = run_logged(
        [
            sys.executable,
            *("-m", "rig2sim.sim.rollout"),
            *("--task", spec.gym_id),
            *("--algorithm", spec.algorithm),
            *("--checkpoint", str(checkpoint.resolve())),
            *options,
            "--or-a-fall",
            *("--out", str(rollout_file)),
            *("--record", str(out_dir / f"{name}.json")),
        ],
        cwd=out_dir,
        environment=environment,
        log=out_dir / f"{name}.log",
    )
    if not recorded or not rollout_file.exists():
        print(f"FAIL: no Rollout was recorded ({name})")
        return None
    for line in (out_dir / f"{name}.log").read_text(encoding="utf-8").splitlines():
        if line.startswith("[rollout] FELL"):
            print(f"Rollout        {name}: {line.removeprefix('[rollout] ')}")
    rollout, rollout_hash = read_clip(rollout_file)
    _, reference_hash = read_clip(MOTION_FILE)
    if {reference_hash, rollout_hash} != {proxy.spec_hash()}:
        print("FAIL: the Rollout and the ReferenceMotion name different PhysicsProxySpecs (INV-09)")
        return None
    return rollout


def _tracking(
    spec: Task,
    proxy: PhysicsProxySpec,
    checkpoint: Path,
    out_dir: Path,
    environment: dict[str, str],
) -> bool:
    """How far a Rollout over the whole clip is from the ReferenceMotion frame by frame, without
    and with pushes (D1)."""
    reference, _ = read_clip(MOTION_FILE)
    seconds = (reference.frames - 1) / reference.fps
    dance = reference.dance_frames or reference.frames
    parts = {"dance": (0, dance), "ending": (dance, reference.frames)}
    if dance == reference.frames:
        del parts["ending"]
    errors: dict[str, TrackingError] = {}
    for name, pushes in (("without pushes", []), ("with pushes", ["--pushes"])):
        rollout = _record(
            spec,
            proxy,
            checkpoint,
            out_dir,
            environment,
            f"clip-{name.replace(' ', '-')}",
            [*pushes, "--seconds", repr(seconds)],
        )
        if rollout is None:
            return False
        for part, (first, stop) in parts.items():
            errors[f"{name}, {part}"] = tracking_error(reference, rollout, first, stop)
    (out_dir / "tracking.json").write_text(
        "{"
        + ",\n".join(f'"{name}": {entry.model_dump_json()}' for name, entry in errors.items())
        + "}\n",
        encoding="utf-8",
    )
    print(
        f"Tracking       one Rollout over the clip's {seconds:g} s from its start, the env the "
        "Rollout rule chooses, against the ReferenceMotion frame by frame"
    )
    for name, entry in errors.items():
        print(
            f"  {name}: joint error mean {math.degrees(entry.mean_joint_error_rad):.1f} deg "
            f"(worst frame {math.degrees(entry.worst_frame_joint_error_rad):.1f}), root drift "
            f"mean {entry.mean_root_drift_m * 100:.1f} cm, largest "
            f"{entry.largest_root_drift_m * 100:.1f} cm at frame {entry.largest_root_drift_frame}, "
            f"{entry.final_root_drift_m * 100:.1f} cm at the end, root turned "
            f"{math.degrees(entry.mean_root_turn_rad):.1f} deg on average"
        )
    return True


def _print_coverage(coverages: list[Coverage]) -> None:
    first = coverages[0]
    print(
        f"Coverage       a {first.rollout_frames / 30:g} s Rollout from the clip's start against "
        f"the ReferenceMotion's {first.reference_frames} frames; a pose is every Link relative to "
        "the torso, facing +x, two poses the mean Link distance apart"
    )
    for entry in coverages:
        stated = " (stated)" if entry.distance_m == COVERAGE_DISTANCE_M else ""
        print(
            f"  within {entry.distance_m * 100:.0f} cm{stated}: {entry.covered_share:.1%} of the "
            f"clip's frames covered, {entry.matched_share:.1%} of the Rollout's frames matched, "
            f"{entry.windows_visited} one-second windows visited, "
            f"{entry.backward_jumps} jumps back: {entry.verdict}"
        )
    stated = next(entry for entry in coverages if entry.distance_m == COVERAGE_DISTANCE_M)
    timeline = ", ".join(
        f"{frame}@{stated.nearest_distances_m[index] * 100:.0f}cm"
        for index, frame in enumerate(stated.nearest_frames)
        if index % 30 == 0
    )
    print(f"  nearest reference frame each second, with its distance: {timeline}")
