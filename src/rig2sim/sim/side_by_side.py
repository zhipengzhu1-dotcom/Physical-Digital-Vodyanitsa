"""Put two clips of one size and frame rate side by side, the first on the left, cut to the
shorter one, with the ffmpeg that the Isaac Lab interpreter's imageio carries:

    python -m rig2sim.sim.side_by_side --left <a.mp4> --right <b.mp4> --out <out.mp4>
"""

import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg


def main() -> None:
    parser = argparse.ArgumentParser(description="Put two clips side by side.")
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            *("-y", "-loglevel", "error"),
            *("-i", str(args.left), "-i", str(args.right)),
            *("-filter_complex", "[0:v][1:v]hstack=inputs=2:shortest=1"),
            *("-c:v", "libx264", "-pix_fmt", "yuv420p", str(args.out)),
        ],
        check=True,
    )
    print(f"[side_by_side] {args.out}")


if __name__ == "__main__":
    main()
