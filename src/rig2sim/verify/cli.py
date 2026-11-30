"""Entry point of `uv run verify`. AGENTS.md section 5 lists the tiers."""

import argparse
import io
import os
import sys
from pathlib import Path

from rig2sim.core.thresholds import SMOKE_BASELINE_SEEDS
from rig2sim.verify.bake import M5_TASK, run_bake
from rig2sim.verify.evaluate import run_evaluate
from rig2sim.verify.fast import run_fast
from rig2sim.verify.sim import run_sim
from rig2sim.verify.simulator import TASKS
from rig2sim.verify.train import DEFAULT_NUM_ENVS, run_train


def _reason(text: str) -> str:
    if not text.strip():
        raise argparse.ArgumentTypeError("say why the baseline starts again")
    return text.strip()


def _print_utf8() -> None:
    """SourceAsset and bone names are not ASCII. A redirected Windows stream would otherwise
    use the ANSI code page and fail on them, here and in the tools `verify` starts."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    os.environ["PYTHONUTF8"] = "1"


def run_all() -> int:
    """Each tier in turn, stopping at the first that fails."""
    tiers = (
        ("fast", run_fast),
        ("sim", lambda: run_sim(seed=0, baseline_reason=None)),
        (
            "train --task proxy",
            lambda: run_train(
                task="proxy",
                num_envs=DEFAULT_NUM_ENVS,
                rebaseline_reason=None,
                clip=False,
                full=False,
            ),
        ),
        ("bake", run_bake),
    )
    for name, tier in tiers:
        print(f"\n==== verify {name} ====", flush=True)
        if tier() != 0:
            print(f"verify all stops: verify {name} failed")
            return 1
    print("\nverify all: every tier passed")
    return 0


def main() -> None:
    _print_utf8()
    parser = argparse.ArgumentParser(prog="verify", description="Run one verification tier.")
    tiers = parser.add_subparsers(dest="tier", required=True)

    tiers.add_parser(
        "fast",
        help="Lint, types, import contracts, tests, StackPin, SourceAsset manifest and intake.",
    )

    train = tiers.add_parser(
        "train",
        help="Fixed-seed short training run, measured against the baseline in perf/history.jsonl.",
    )
    train.add_argument("--task", choices=sorted(TASKS), required=True)
    train.add_argument("--num-envs", type=int, default=DEFAULT_NUM_ENVS)
    train.add_argument(
        "--rebaseline",
        metavar="REASON",
        type=_reason,
        help="Start the speed baseline again from this run. The reason is kept in the PerfRecord.",
    )
    train.add_argument(
        "--clip",
        action="store_true",
        help="Also record a 10 s clip of the trained Policy.",
    )
    train.add_argument(
        "--full",
        action="store_true",
        help="Train for the stock task's full run, 80000 timesteps at 4096 envs, in env-steps: "
        "more envs finish it sooner.",
    )

    sim = tiers.add_parser(
        "sim", help="SmokeTest of the PhysicsProxy, after its USD round-trip into Isaac Lab."
    )
    sim_seeds = sim.add_mutually_exclusive_group()
    sim_seeds.add_argument("--seed", type=int, default=0, help="Seeds the Drop phase's tilts.")
    sim_seeds.add_argument(
        "--baseline",
        metavar="REASON",
        type=_reason,
        help=f"Run seeds 1 to {SMOKE_BASELINE_SEEDS} and, if they pass everything but the "
        "regression gate, append a SmokeTest regression baseline built from them. The reason is "
        "kept with it.",
    )

    evaluate = tiers.add_parser(
        "evaluate",
        help="Share of 256 envs a Policy keeps upright for 10 s, without and with pushes.",
    )
    evaluate.add_argument("--task", choices=sorted(TASKS), required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)

    bake = tiers.add_parser(
        "bake",
        help="10 s Rollout with pushes from the final checkpoint, its Bake onto the VisualRig with "
        "SecondaryMotion, the 300-frame render beside the ReferenceMotion's, and build/report/.",
    )
    bake.add_argument(
        "--task",
        choices=sorted(name for name, task in TASKS.items() if task.on_proxy),
        default=M5_TASK,
        help="Whose final checkpoint to bake. Another task than M5's writes build/bake-<task>/ "
        "and build/report-<task>/.",
    )
    tiers.add_parser("all", help="fast, sim, train --task proxy, then bake: M5's Done-when.")

    arguments = parser.parse_args()
    if arguments.tier == "all":
        sys.exit(run_all())
    if arguments.tier == "bake":
        sys.exit(run_bake(arguments.task))
    if arguments.tier == "fast":
        sys.exit(run_fast())
    if arguments.tier == "sim":
        sys.exit(run_sim(seed=arguments.seed, baseline_reason=arguments.baseline))
    if arguments.tier == "evaluate":
        sys.exit(run_evaluate(task=arguments.task, checkpoint=arguments.checkpoint))
    sys.exit(
        run_train(
            task=arguments.task,
            num_envs=arguments.num_envs,
            rebaseline_reason=arguments.rebaseline,
            clip=arguments.clip,
            full=arguments.full,
        )
    )
