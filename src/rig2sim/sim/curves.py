"""Plot a training run's curves from its TensorBoard events, with the Isaac Lab interpreter's
tensorboard and matplotlib:

    python -m rig2sim.sim.curves --run <skrl run directory> --out <curves.png>
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

CURVES = (
    ("Reward / Total reward (mean)", "Total reward, mean"),
    ("Episode / Total timesteps (mean)", "Episode length, mean (steps)"),
    ("Reward / Style reward (mean)", "Style reward, mean"),
    ("Loss / Discriminator loss", "Discriminator loss"),
    ("Loss / Policy loss", "Policy loss"),
    ("Loss / Value loss", "Value loss"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a training run's curves.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    events = sorted(args.run.glob("events.out.tfevents.*"))
    if not events:
        raise SystemExit(f"no TensorBoard events in {args.run}")
    accumulator = EventAccumulator(str(events[-1]), size_guidance={"scalars": 0})
    accumulator.Reload()
    found = set(accumulator.Tags()["scalars"])
    missing = [tag for tag, _ in CURVES if tag not in found]
    if missing:
        raise SystemExit(f"the run logged no {', '.join(missing)}")
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for axis, (tag, title) in zip(axes.flat, CURVES, strict=True):
        scalars = accumulator.Scalars(tag)
        axis.plot([s.step for s in scalars], [s.value for s in scalars], color="#3b6ea8")
        axis.set_title(title)
        axis.set_xlabel("timestep")
        axis.grid(alpha=0.3)
    figure.suptitle(args.run.name)
    figure.savefig(args.out, dpi=110)
    print(f"[curves] {len(CURVES)} curves of {args.run} to {args.out}")


if __name__ == "__main__":
    main()
