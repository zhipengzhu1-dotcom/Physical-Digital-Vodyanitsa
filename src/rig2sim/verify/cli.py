"""Entry point of `uv run verify`. AGENTS.md section 5 lists the tiers."""

import argparse
import sys

from rig2sim.verify.fast import run_fast
from rig2sim.verify.train import DEFAULT_NUM_ENVS, TASKS, run_train


def _reason(text: str) -> str:
    if not text.strip():
        raise argparse.ArgumentTypeError("say why the baseline starts again")
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(prog="verify", description="Run one verification tier.")
    tiers = parser.add_subparsers(dest="tier", required=True)

    tiers.add_parser(
        "fast", help="Lint, types, import contracts, tests and the StackPin check. No GPU."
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

    arguments = parser.parse_args()
    if arguments.tier == "fast":
        sys.exit(run_fast())
    sys.exit(
        run_train(
            task=arguments.task,
            num_envs=arguments.num_envs,
            rebaseline_reason=arguments.rebaseline,
            clip=arguments.clip,
        )
    )
