"""What `verify bake` chooses and gates: the final checkpoint of the newest full training run, the
PerfRecords it reports, a BakePlan with a frame for every key, lead-in first, the frame count of
the rendered clip, and a Rollout in which only the feet reach the ground."""

import dataclasses
import re
from pathlib import Path

from proxy_rigs import body
from test_motion import stock_like
from test_perf import record
from visual_rigs import mesh

from rig2sim.core import geometry as g
from rig2sim.core.bake import (
    LEAD_IN_FRAMES,
    RENDER_FRAMES,
    BakeMeasurements,
    bake_arguments,
    bake_checks,
    plan_bake,
)
from rig2sim.core.bone_map import BoneMap, propose_bone_map
from rig2sim.core.config import ProxyConfig, SecondaryConfig, load_config
from rig2sim.core.motion import Clip, only_feet_on_ground
from rig2sim.core.proxy import build_proxy
from rig2sim.core.proxy_spec import PhysicsProxySpec, rest_positions
from rig2sim.core.skeleton import VisualSkeleton
from rig2sim.verify.bake import BAKE_SCRIPT, final_checkpoint, perf_records
from rig2sim.verify.repo import CONFIG
from rig2sim.verify.train import FULL_RUN_ENV_STEPS


def training_run(runs: Path, stamp: str, envs: int, checkpoints: list[int]) -> Path:
    run = runs / stamp / "logs" / "skrl" / "task" / "run"
    (run / "params").mkdir(parents=True)
    (run / "params" / "env.yaml").write_text(f"scene:\n  num_envs: {envs}\n", encoding="utf-8")
    (run / "checkpoints").mkdir()
    for step in checkpoints:
        (run / "checkpoints" / f"agent_{step}.pt").write_bytes(b"")
    (run / "checkpoints" / "best_agent.pt").write_bytes(b"")
    return run / "checkpoints"


def test_the_newest_full_run_gives_its_last_checkpoint(tmp_path: Path) -> None:
    envs = 4096
    full_steps = FULL_RUN_ENV_STEPS // envs
    older = training_run(tmp_path, "20261130T010000Z", envs, [100, full_steps])
    newer = training_run(tmp_path, "20261130T020000Z", envs * 2, [100, full_steps // 2])
    training_run(tmp_path, "20261130T030000Z", envs, [100, 6400])
    assert final_checkpoint(tmp_path) == newer / f"agent_{full_steps // 2}.pt"
    assert older.exists()


def test_no_full_run_gives_no_checkpoint(tmp_path: Path) -> None:
    training_run(tmp_path, "20261130T030000Z", 4096, [100, 6400])
    assert final_checkpoint(tmp_path) is None


def test_a_plan_keys_the_lead_in_and_every_clip_frame_and_frames_the_clip() -> None:
    rig, vertices = body()
    bone_map = propose_bone_map(rig)
    proxy = load_config(CONFIG).proxy
    spec = build_proxy(rig, bone_map, vertices, proxy)[0]
    clip = stock_like(spec, [rest_positions(spec)] * 12)
    plan = plan_bake("clip", clip, rig, bone_map, proxy, spec, mesh(), None)
    assert (plan.lead_in, len(plan.keys), len(plan.camera)) == (LEAD_IN_FRAMES, 12 + 90, 12)
    assert plan.rest_keys is None
    assert set(plan.foot_bones) == {"left", "right"}


def test_the_bake_is_started_with_the_configs_rigid_body_world() -> None:
    config = load_config(CONFIG).model_copy(
        update={"secondary": SecondaryConfig(substeps_per_frame=37, solver_iterations=13)}
    )
    arguments = bake_arguments("rig.pmx", config, Path("plan.json"), Path("out"))
    named = dict(zip(arguments[::2], arguments[1::2], strict=True))
    assert named == {
        "--source": "rig.pmx",
        "--metres-per-mmd-unit": repr(config.intake.metres_per_mmd_unit),
        "--substeps-per-frame": "37",
        "--solver-iterations": "13",
        "--plan": "plan.json",
        "--out": "out",
    }
    script = BAKE_SCRIPT.read_text(encoding="utf-8")
    required = set(re.findall(r'add_argument\("(--[a-z-]+)", [^)]*required=True', script))
    assert required == set(named)
    for setting in ("substeps_per_frame", "solver_iterations"):
        assert f"world.{setting} = arguments.{setting}" in script


def perf_line(task: str, timesteps: int, commit: str) -> str:
    return record(
        task=task, num_envs=4096, timesteps=timesteps, git_commit=commit
    ).model_dump_json()


def test_the_report_names_the_newest_full_run_and_the_newest_run_of_the_task() -> None:
    full = FULL_RUN_ENV_STEPS // 4096
    lines = [
        perf_line("proxy", full, "a"),
        perf_line("proxy", 100, "b"),
        perf_line("stock", full, "c"),
        "",
    ]
    records = perf_records(lines)
    assert {name: record.git_commit for name, record in records.items()} == {
        "full run": "a",
        "latest run": "b",
    }
    assert perf_records([perf_line("stock", full, "c")]) == {}


def standing() -> tuple[VisualSkeleton, BoneMap, ProxyConfig, PhysicsProxySpec, Clip]:
    rig, vertices = body()
    bone_map = propose_bone_map(rig)
    proxy = load_config(CONFIG).proxy
    spec = build_proxy(rig, bone_map, vertices, proxy)[0]
    clip = dataclasses.replace(stock_like(spec, [rest_positions(spec)] * RENDER_FRAMES), fps=30)
    return rig, bone_map, proxy, spec, clip


def test_the_frame_count_fails_on_a_clip_file_with_frames_missing() -> None:
    rig, bone_map, proxy, spec, clip = standing()
    plan = plan_bake("clip", clip, rig, bone_map, proxy, spec, mesh(), None)
    frames = len(plan.keys)
    measured = BakeMeasurements(
        muted=(),
        active_ik=(),
        rest_position_error_m=None,
        rest_angle_error_rad=None,
        rest_worst_bone=None,
        rotations=((g.IDENTITY,) * len(plan.keyed),) * frames,
        heads=((g.ORIGIN,) * len(plan.measured_bones),) * frames,
        copies=(),
        foot_lowest_m={"left": (0.0,) * frames, "right": (0.0,) * frames},
        rendered_frames=RENDER_FRAMES - 1,
        rendered_fps=30.0,
    )
    (check,) = bake_checks(plan, measured, clip, clip, spec, ())
    assert check.failures == (
        f"the clip file has {RENDER_FRAMES - 1} frames at 30 fps, not 300 at 30",
    )


def test_only_the_feet_may_reach_the_ground() -> None:
    spec, clip = standing()[3:]
    assert only_feet_on_ground(clip, spec).failures == ()
    sunk = dataclasses.replace(
        clip,
        body_positions=tuple(
            tuple(g.add(at, (0.0, 0.0, -0.2)) for at in frame) for frame in clip.body_positions
        ),
    )
    failures = only_feet_on_ground(sunk, spec).failures
    assert failures
    assert all("shin" in failure for failure in failures)
