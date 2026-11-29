"""Decode a recorded clip and measure whether it keeps its subject in frame.

Runs with the Isaac Lab interpreter's packages for their video decoder. It never starts the
simulator.

    python -m rig2sim.sim.clip_framing --clip <clip.mp4> --out <clip_framing.json>
"""

import argparse
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from rig2sim.core.clip import measure_framing


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure whether a clip frames its subject.")
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=10, help="Look at every Nth frame.")
    args = parser.parse_args()

    decoded = imageio_ffmpeg.read_frames(str(args.clip))
    width, height = next(decoded)["size"]
    frames = np.stack(
        [
            np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
            for index, frame in enumerate(decoded)
            if index % args.every == 0
        ]
    )
    framing = measure_framing(frames)
    args.out.write_text(framing.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"[clip_framing] {args.clip}: {framing.model_dump_json()}")


if __name__ == "__main__":
    main()
