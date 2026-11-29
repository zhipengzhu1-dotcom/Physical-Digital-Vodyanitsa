"""`verify evaluate`: the M4 measurement of one Policy, without and with pushes."""

import sys
from datetime import UTC, datetime
from pathlib import Path

from rig2sim.core.evaluation import Evaluation
from rig2sim.verify.host import check_stack_pin
from rig2sim.verify.process import run_logged
from rig2sim.verify.repo import BUILD_DIR, REPO_ROOT
from rig2sim.verify.simulator import TASKS, Task, sim_environment, sync_sim_group


def run_evaluate(*, task: str, checkpoint: Path) -> int:
    spec = TASKS[task]
    if not checkpoint.is_file():
        print(f"no checkpoint at {checkpoint}")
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
    results: list[Evaluation] = []
    for pushes in (False, True):
        result = _measure(spec, checkpoint, pushes, out_dir, environment)
        if result is None:
            return 1
        results.append(result)

    print(f"\n== verify evaluate --task {task} ==")
    print(f"Checkpoint     {checkpoint}")
    print(f"Initial states {results[0].initial_state_rule}")
    print(f"Upright        {results[0].upright_rule}")
    for result in results:
        condition = (
            f"with pushes ({result.pushes_applied} applied)" if result.pushes else "without pushes"
        )
        print(
            f"{result.upright_envs} of {result.envs} envs upright for {result.seconds:g} s "
            f"{condition}: {result.upright_fraction:.1%}"
        )
    print(f"Torque         {results[0].torque_rule}")
    print(f"{'Joint':<18}{'peak N m':>12}{'RMS N m':>12}{'peak, pushes':>16}{'RMS, pushes':>14}")
    calm, pushed = results
    for joint in calm.torque_peak_n_m:
        print(
            f"{joint:<18}{calm.torque_peak_n_m[joint]:>12.1f}{calm.torque_rms_n_m[joint]:>12.1f}"
            f"{pushed.torque_peak_n_m[joint]:>16.1f}{pushed.torque_rms_n_m[joint]:>14.1f}"
        )
    print(f"Results        {out_dir.relative_to(REPO_ROOT).as_posix()}")
    return 0


def _measure(
    spec: Task, checkpoint: Path, pushes: bool, out_dir: Path, environment: dict[str, str]
) -> Evaluation | None:
    """One condition in its own Isaac Lab process."""
    name = "pushes" if pushes else "no-pushes"
    result_file = out_dir / f"{name}.json"
    measured = run_logged(
        [
            sys.executable,
            *("-m", "rig2sim.sim.evaluate"),
            *("--task", spec.gym_id),
            *("--algorithm", spec.algorithm),
            *("--checkpoint", str(checkpoint.resolve())),
            *(["--pushes"] if pushes else []),
            *("--out", str(result_file)),
        ],
        cwd=out_dir,
        environment=environment,
        log=out_dir / f"{name}.log",
    )
    if not measured or not result_file.exists():
        return None
    return Evaluation.model_validate_json(result_file.read_text(encoding="utf-8"))
