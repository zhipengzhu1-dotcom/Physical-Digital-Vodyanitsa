"""`verify bake`, the last part of `verify all` (M5): a 10 s Rollout with pushes from the final
checkpoint, its Bake onto the VisualRig with SecondaryMotion, the ReferenceMotion baked and
rendered the same way to compare, and build/report/.

The final checkpoint is the last checkpoint of the newest full training run (`final_checkpoint`).
blender/bake.py keys and renders each BakePlan; core/bake.py and core/secondary.py judge what it
measured. M5's checks gate both Bakes (user, 2026-11-30); the checks of the PhysicsProxy's own
motion (soles, only the feet on the ground, no Penetration) run on the Rollout, since `verify fast`
already holds the ReferenceMotion to them. The SecondaryMotion chains are reported, never failed.
VisualClipping is left to the eye: nothing here tests it.
"""

import dataclasses
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from rig2sim.core import geometry as g
from rig2sim.core.bake import (
    BakeMeasurements,
    BakePlan,
    bake_arguments,
    bake_checks,
    plan_bake,
    planned_motions,
    proxy_poses,
    segments,
)
from rig2sim.core.bone_map import BoneMap
from rig2sim.core.config import load_config
from rig2sim.core.intake import Check
from rig2sim.core.mesh import DominantVertices, MeshStatistics
from rig2sim.core.motion import Clip, no_penetration, only_feet_on_ground, soles_above_ground
from rig2sim.core.perf import PerfRecord
from rig2sim.core.proxy_spec import PhysicsProxySpec
from rig2sim.core.rollout import RolloutRecord
from rig2sim.core.secondary import Chain, RigidBodies, judge_chains
from rig2sim.core.skeleton import VisualSkeleton
from rig2sim.core.stack import load_stack_pin
from rig2sim.core.thresholds import (
    ROLLOUT_PENETRATION_TOLERANCE,
    SECONDARY_LIMIT_MARGIN_M,
    SECONDARY_LIMIT_MARGIN_RAD,
    SECONDARY_MAX_SPEED_M_S,
)
from rig2sim.core.units import quaternion_from_motion_loader
from rig2sim.verify.evaluate import policy_spec_hash
from rig2sim.verify.host import blender_executable, check_stack_pin
from rig2sim.verify.intake import INTAKE_DIR, blender_environment
from rig2sim.verify.motion import MOTION_FILE, read_clip
from rig2sim.verify.process import run_logged
from rig2sim.verify.proxy import PROXY_DIR, SPEC_FILE
from rig2sim.verify.repo import BUILD_DIR, CONFIG, PERF_HISTORY, REPO_ROOT, STACK_TOML
from rig2sim.verify.simulator import TASKS, sim_environment, sync_sim_group
from rig2sim.verify.train import FULL_RUN_ENV_STEPS

M5_TASK = "proxy"
"""The task `verify all` bakes: the Policy M5 was accepted with."""


@dataclasses.dataclass(frozen=True)
class BakeRun:
    """Which task's final checkpoint is baked, and where its files go. The M5 task keeps
    build/bake/ and build/report/; another task gets its own pair beside them."""

    task: str

    @property
    def bake_dir(self) -> Path:
        return BUILD_DIR / ("bake" if self.task == M5_TASK else f"bake-{self.task}")

    @property
    def report_dir(self) -> Path:
        return BUILD_DIR / ("report" if self.task == M5_TASK else f"report-{self.task}")


BAKE_SCRIPT = REPO_ROOT / "src" / "rig2sim" / "blender" / "bake.py"


def final_checkpoint(runs: Path) -> Path | None:
    """The last checkpoint of the newest full run under `runs`: a run whose env count times its
    last checkpoint's timestep reaches FULL_RUN_ENV_STEPS, the stock task's full run."""
    for stamp in sorted((path for path in runs.iterdir() if path.is_dir()), reverse=True):
        for run in stamp.glob("logs/skrl/*/*"):
            env_yaml = run / "params" / "env.yaml"
            envs = (
                re.search(r"^\s*num_envs: (\d+)$", env_yaml.read_text(encoding="utf-8"), re.M)
                if env_yaml.exists()
                else None
            )
            steps = {
                int(match.group(1)): path
                for path in (run / "checkpoints").glob("agent_*.pt")
                if (match := re.fullmatch(r"agent_(\d+)\.pt", path.name))
            }
            if envs and steps and int(envs.group(1)) * max(steps) >= FULL_RUN_ENV_STEPS:
                return steps[max(steps)]
    return None


def run_bake(task: str = M5_TASK) -> int:
    run = BakeRun(task)
    bake_dir = run.bake_dir
    checkpoint = final_checkpoint(BUILD_DIR / "train" / task)
    if checkpoint is None:
        print(f"FAIL: no full training run of {task} under build/train/{task}/")
        return 1
    spec = PhysicsProxySpec.model_validate_json(SPEC_FILE.read_text(encoding="utf-8"))
    if policy_spec_hash(checkpoint) != spec.spec_hash():
        print(f"FAIL: {checkpoint} was not trained for PhysicsProxySpec {spec.spec_hash()[:12]}")
        return 1
    blender = blender_executable(load_stack_pin(STACK_TOML).blender.version)
    environment = sim_environment()
    if blender is None or environment is None or not sync_sim_group():
        print("FAIL: the Bake needs Blender and the Isaac Lab interpreter on this host")
        return 1
    _, _, drift = check_stack_pin(gpu_required=True)
    for line in drift:
        print(f"StackPin drift: {line}")
    if drift:
        return 1

    if bake_dir.exists():
        shutil.rmtree(bake_dir)
    bake_dir.mkdir(parents=True)
    print(f"Rollout from {checkpoint.relative_to(REPO_ROOT).as_posix()}", flush=True)
    rollout_file = bake_dir / "rollout.npz"
    if not run_logged(
        [
            sys.executable,
            *("-m", "rig2sim.sim.rollout"),
            *("--task", TASKS[task].gym_id, "--algorithm", TASKS[task].algorithm),
            *("--checkpoint", str(checkpoint.resolve()), "--pushes"),
            *("--out", str(rollout_file), "--record", str(bake_dir / "rollout.json")),
        ],
        cwd=bake_dir,
        environment=environment,
        log=bake_dir / "rollout.log",
    ):
        print("FAIL: no Rollout was recorded")
        return 1
    rollout, rollout_hash = read_clip(rollout_file)
    reference, reference_hash = read_clip(MOTION_FILE)
    if {rollout_hash, reference_hash} != {spec.spec_hash()}:
        print("FAIL: the Rollout and the ReferenceMotion name different PhysicsProxySpecs (INV-09)")
        return 1
    record = RolloutRecord.model_validate_json(
        (bake_dir / "rollout.json").read_text(encoding="utf-8")
    )
    _print_rollout(record, rollout)

    skeleton = VisualSkeleton.model_validate_json(_intake("skeleton.json"))
    bone_map = BoneMap.model_validate_json(_intake("bone_map.json"))
    mesh = MeshStatistics.model_validate_json(_intake("mesh_statistics.json"))
    vertices = DominantVertices.model_validate_json(_intake("vertices.json"))
    config = load_config(CONFIG)
    limbs = segments(skeleton, bone_map, config.proxy)
    shown = first_frames(reference, rollout.frames)
    results: dict[str, tuple[list[Check], tuple[Chain, ...]]] = {}
    for name, clip, rest_frame in (
        ("rollout", rollout, rest_frame_of(rollout_file)),
        ("reference", shown, None),
    ):
        out = bake_dir / name
        out.mkdir()
        plan = plan_bake(name, clip, skeleton, bone_map, config.proxy, spec, mesh, rest_frame)
        (out / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
        print(
            f"Baking the {name}: {plan.lead_in} lead-in and {clip.frames} clip frames", flush=True
        )
        if not run_logged(
            [
                str(blender),
                *("--background", "--factory-startup", "--python-use-system-env"),
                *("--python-exit-code", "1", "--python", str(BAKE_SCRIPT), "--"),
                *bake_arguments(skeleton.source, config, out / "plan.json", out),
            ],
            cwd=REPO_ROOT,
            environment=blender_environment(),
            log=out / "blender.log",
        ):
            print(f"FAIL: Blender did not bake the {name}")
            return 1
        measured = BakeMeasurements.model_validate_json(
            (out / "measurements.json").read_text(encoding="utf-8")
        )
        checks = list(bake_checks(plan, measured, clip, reference, spec, limbs, vertices))
        if name == "rollout":
            checks += [
                soles_above_ground(clip, spec),
                only_feet_on_ground(clip, spec),
                no_penetration(clip, spec, ROLLOUT_PENETRATION_TOLERANCE),
            ]
        results[name] = (checks, chains_of_bake(out, plan, clip, spec))

    if not _report(run, checkpoint, record, results, environment):
        return 1
    failed = False
    for name, (checks, chains) in results.items():
        print(f"\n== Bake of the {name} ==")
        for check in checks:
            print(f"{'FAIL' if check.failures else 'PASS'}  {check.name}: {check.measured}")
            for failure in check.failures:
                print(f"      {failure}")
            failed |= bool(check.failures)
        for line in chain_lines(chains):
            print(line)
    print(f"\nReport         {run.report_dir.relative_to(REPO_ROOT).as_posix()}/report.md")
    print("VisualClipping is left to a review by eye of the clips; nothing here tests it.")
    print("FAIL" if failed else "PASS")
    return 1 if failed else 0


def _intake(name: str) -> str:
    return (INTAKE_DIR / name).read_text(encoding="utf-8")


def first_frames(clip: Clip, frames: int) -> Clip:
    """The clip cut to its first `frames` frames."""
    return dataclasses.replace(
        clip,
        dof_positions=clip.dof_positions[:frames],
        dof_velocities=clip.dof_velocities[:frames],
        body_positions=clip.body_positions[:frames],
        body_rotations=clip.body_rotations[:frames],
        body_linear_velocities=clip.body_linear_velocities[:frames],
        body_angular_velocities=clip.body_angular_velocities[:frames],
    )


def rest_frame_of(rollout_file: Path) -> dict[str, g.Pose]:
    """The Link poses PhysX gave at the default joint positions, recorded with the Rollout."""
    with np.load(rollout_file) as data:
        names = [str(name) for name in data["body_names"]]
        positions = data["rest_body_positions"].astype(np.float64).tolist()
        rotations = data["rest_body_rotations"].astype(np.float64).tolist()
    return {
        name: ((p[0], p[1], p[2]), quaternion_from_motion_loader(q))
        for name, p, q in zip(names, positions, rotations, strict=True)
    }


def chains_of_bake(
    out: Path, plan: BakePlan, clip: Clip, spec: PhysicsProxySpec
) -> tuple[Chain, ...]:
    with np.load(out / "rigid_bodies.npz") as data:
        bodies = RigidBodies(
            names=tuple(str(name) for name in data["names"]),
            dynamic=tuple(bool(flag) for flag in data["dynamic"]),
            joints=tuple((int(a), int(b)) for a, b in data["joints"]),
            joint_frames=data["joint_frames"].astype(np.float64),
            linear_limits=data["linear_limits"].astype(np.float64),
            angular_limits=data["angular_limits"].astype(np.float64),
            centres=data["centres"].astype(np.float64),
            rotations=data["rotations"].astype(np.float64),
        )
    poses = [proxy_poses(motions, spec) for motions in planned_motions(clip, spec)]
    if len(poses) != len(bodies.centres) or len(poses) != len(plan.keys):
        raise SystemExit(
            f"{len(bodies.centres)} frames of rigid bodies for {len(poses)} planned frames"
        )
    return judge_chains(bodies, poses, spec, plan.fps, plan.lead_in)


def chain_lines(chains: tuple[Chain, ...]) -> list[str]:
    exploded = [chain for chain in chains if chain.explodes]
    through = [chain for chain in chains if chain.passes_through]
    lines = [
        f"SecondaryMotion  {len(chains)} chains of {sum(c.bodies for c in chains)} rigid bodies; "
        f"{len(exploded)} explode (a joint past its own limits by "
        f"{SECONDARY_LIMIT_MARGIN_M * 1000:g} mm or {math.degrees(SECONDARY_LIMIT_MARGIN_RAD):g} "
        f"deg, a body over {SECONDARY_MAX_SPEED_M_S:g} m/s, or out of the numbers), "
        f"{len(through)} pass into the body in the clip (reported, not failed; thresholds guessed)"
    ]
    for chain in exploded:
        lines.append(
            f"  explodes  {chain.name}: {_linear(chain)}; {_angular(chain)}; "
            f"{chain.speed_m_s:.1f} m/s at clip frame {chain.speed_frame}"
            + (", left the numbers" if chain.non_finite else "")
        )
    for chain in through:
        lines.append(
            f"  passes through  {chain.name}: {chain.pass_through_m * 1000:.0f} mm into "
            f"{chain.pass_through_link} at clip frame {chain.pass_through_frame}"
        )
    return lines


def _linear(chain: Chain) -> str:
    return (
        f"{chain.linear.amount * 1000:.1f} mm past a linear limit ({chain.linear.joint or '-'}, "
        f"clip frame {chain.linear.frame})"
    )


def _angular(chain: Chain) -> str:
    return (
        f"{math.degrees(chain.angular.amount):.1f} deg past an angular limit "
        f"({chain.angular.joint or '-'}, clip frame {chain.angular.frame})"
    )


def _print_rollout(record: RolloutRecord, clip: Clip) -> None:
    print(f"Env choice     {record.env_choice_rule}")
    print(
        f"Chosen env     {record.chosen_env} of {record.candidates} "
        f"({sum(record.upright)} upright), {len(record.pushes)} pushes adding "
        f"{record.push_speed_totals_m_s[record.chosen_env]:.2f} m/s, {clip.frames} frames at "
        f"{clip.fps} fps"
    )


def _report(
    run: BakeRun,
    checkpoint: Path,
    record: RolloutRecord,
    results: dict[str, tuple[list[Check], tuple[Chain, ...]]],
    environment: dict[str, str],
) -> bool:
    """build/report/: the asset report, the training curves, the perf records, the clips and
    report.md, which ties them together."""
    bake_dir, report_dir = run.bake_dir, run.report_dir
    if report_dir.exists():
        shutil.rmtree(report_dir)
    report_dir.mkdir(parents=True)
    shutil.copy(INTAKE_DIR / "report.md", report_dir / "asset-report.md")
    shutil.copy(PROXY_DIR / "report.md", report_dir / "proxy-report.md")
    for name in results:
        shutil.copy(bake_dir / name / "clip.mp4", report_dir / f"{name}.mp4")
    shutil.copy(bake_dir / "rollout.json", report_dir / "rollout.json")
    tools = [
        (
            "rig2sim.sim.curves",
            ("--run", str(checkpoint.parent.parent), "--out", str(report_dir / "curves.png")),
        ),
        (
            "rig2sim.sim.side_by_side",
            (
                *("--left", str(report_dir / "rollout.mp4")),
                *("--right", str(report_dir / "reference.mp4")),
                *("--out", str(report_dir / "rollout-beside-reference.mp4")),
            ),
        ),
    ]
    for module, arguments in tools:
        if not run_logged(
            [sys.executable, "-m", module, *arguments],
            cwd=report_dir,
            environment=environment,
            log=bake_dir / f"{module.rsplit('.', 1)[1]}.log",
        ):
            print(f"FAIL: {module} wrote nothing")
            return False
    records = perf_records(PERF_HISTORY.read_text(encoding="utf-8").splitlines(), run.task)
    (report_dir / "perf.jsonl").write_text(
        "".join(entry.model_dump_json() + "\n" for entry in records.values()), encoding="utf-8"
    )
    (report_dir / "report.md").write_text(
        render_report(checkpoint, record, results, records), encoding="utf-8", newline="\n"
    )
    return True


def perf_records(lines: list[str], task: str = M5_TASK) -> dict[str, PerfRecord]:
    """The newest PerfRecord of a full run of `task`, the one that trained the Policy, and the
    newest of any run of it."""
    records = [PerfRecord.model_validate_json(line) for line in lines if line.strip()]
    ours = [entry for entry in records if entry.task == task]
    full = [entry for entry in ours if entry.num_envs * entry.timesteps >= FULL_RUN_ENV_STEPS]
    out: dict[str, PerfRecord] = {}
    if full:
        out["full run"] = full[-1]
    if ours:
        out["latest run"] = ours[-1]
    return out


def render_report(
    checkpoint: Path,
    record: RolloutRecord,
    results: dict[str, tuple[list[Check], tuple[Chain, ...]]],
    records: dict[str, PerfRecord],
) -> str:
    rows = [
        "# M5 report",
        "",
        "Written by `uv run verify all` (or `verify bake`). Measured values come from this run.",
        "",
        "## Files",
        "",
        "- `asset-report.md`: the intake report of the VisualRig. `proxy-report.md`: its "
        "PhysicsProxySpec.",
        "- `curves.png`: the training curves of the full run that trained the Policy.",
        "- `perf.jsonl`: the PerfRecords of that full run and of the newest training run.",
        "- `rollout.mp4`: the Rollout baked onto the VisualRig with SecondaryMotion. "
        "`reference.mp4`: the ReferenceMotion over the same frames, baked the same way. Each "
        "Bake's frame count check gives its clip file's frames and rate. "
        "`rollout-beside-reference.mp4`: both, the Rollout on the left.",
        "- `rollout.json`: how the Rollout's env was chosen, and its pushes.",
        "",
        "## Rollout",
        "",
        f"- Checkpoint: `{checkpoint.relative_to(REPO_ROOT).as_posix()}`",
        f"- Initial state: {record.initial_state_rule}",
        f"- Env choice: {record.env_choice_rule}",
        f"- Chosen: env {record.chosen_env} of {record.candidates}, {sum(record.upright)} upright; "
        f"pushes at steps {', '.join(str(p.step) for p in record.pushes) or 'none'}, adding "
        f"{record.push_speed_totals_m_s[record.chosen_env]:.2f} m/s in total.",
        "",
    ]
    for name, (checks, chains) in results.items():
        rows += [
            f"## Bake of the {name}",
            "",
            "| Check | Result | Measured |",
            "|---|---|---|",
        ]
        for check in checks:
            verdict = "FAIL: " + "; ".join(check.failures) if check.failures else "PASS"
            rows.append(f"| {check.name} | {verdict} | {check.measured} |")
        rows += ["", *(f"    {line}" for line in chain_lines(chains)), ""]
        rows += [
            "| Chain | Bodies | Hangs from | Past a linear limit | Past an angular limit | "
            "Fastest m/s | Into the body |",
            "|---|---|---|---|---|---|---|",
        ]
        for chain in chains:
            rows.append(
                f"| {chain.name} | {chain.bodies} | {', '.join(chain.hangs_from) or '-'} | "
                f"{_linear(chain)} | {_angular(chain)} | {chain.speed_m_s:.2f} | "
                f"{chain.pass_through_m * 1000:.0f} mm {chain.pass_through_link} |"
            )
        rows.append("")
    rows += [
        "## Perf records",
        "",
        "| Run | Envs | Timesteps | Train s | Peak VRAM MiB | s per 1000 |",
    ]
    rows.append("|---|---|---|---|---|---|")
    for label, entry in records.items():
        rows.append(
            f"| {label} ({entry.recorded_at:%Y-%m-%d %H:%M}) | {entry.num_envs} | "
            f"{entry.timesteps} | {entry.train_wall_s:.0f} | {entry.peak_vram_mib} | "
            f"{entry.s_per_1000_steps:.1f} |"
        )
    rows += [
        "",
        "## VisualClipping",
        "",
        "Left to a review by eye of the clips: nothing in this report tests it. The frames the "
        "SecondaryMotion tables name are a place to start looking.",
        "",
    ]
    return "\n".join(rows) + "\n"
