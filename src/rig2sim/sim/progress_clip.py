"""Progress renders: clips for the user to watch while work goes on, in renders/progress/, which
git ignores. Each clip puts its panels side by side, the ReferenceMotion first, names each panel,
and burns a caption under them with the stage, the checkpoint or setting, and the date. H.264 at
30 fps. INDEX.md beside the clips gets one line per clip: what it shows, the commit, and what to
look for. The reel joins the numbered clips in order.

Runs with the Isaac Lab interpreter's packages for their ffmpeg. It never starts the simulator.

    python -m rig2sim.sim.progress_clip clip --name 01-<what> --panel "ReferenceMotion=<a.mp4>" \
        --panel "<label>=<b.mp4>" --stage <stage> --setting <setting> --shows <text> \
        --look-for <text>
    python -m rig2sim.sim.progress_clip reel
"""

import argparse
import datetime
import re
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg

REPO_ROOT = Path(__file__).resolve().parents[3]
PROGRESS_DIR = REPO_ROOT / "renders" / "progress"
INDEX = PROGRESS_DIR / "INDEX.md"
INDEX_HEADER = (
    "# Progress renders\n\nOne line per clip: what it shows, the commit, what to look for.\n"
)
REEL = "99-reel"
FPS = 30
PANEL = (960, 540)
CAPTION_HEIGHT = 44
REEL_SIZE = (2 * PANEL[0], PANEL[1] + CAPTION_HEIGHT)
"""A two-panel clip's size. Every clip of the reel is fitted into it and centred, so clips of two
and three panels join."""
FONT = "C\\:/Windows/Fonts/arial.ttf"
ENCODE = ("-r", str(FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-an")


def ffmpeg(arguments: list[str], cwd: Path) -> None:
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *arguments],
        cwd=cwd,
        check=True,
    )


def commit() -> str:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + (
        "+changes" if git("status", "--porcelain", "--untracked-files=no") else ""
    )


def write_clip(
    name: str, panels: list[tuple[str, Path]], stage: str, setting: str, date: str
) -> Path:
    PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    out = PROGRESS_DIR / f"{name}.mp4"
    width, height = PANEL
    with tempfile.TemporaryDirectory() as scratch:
        texts = Path(scratch)
        chains = []
        for number, (label, _) in enumerate(panels):
            (texts / f"label{number}.txt").write_text(label, encoding="utf-8")
            chains.append(
                f"[{number}:v]fps={FPS},scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
                f"drawtext=fontfile='{FONT}':expansion=none:textfile=label{number}.txt:fontsize=26:"
                f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8:x=14:y=14[p{number}]"
            )
        (texts / "caption.txt").write_text(f"{stage}   |   {setting}   |   {date}", "utf-8")
        row = "".join(f"[p{number}]" for number in range(len(panels)))
        chains.append(
            f"{row}hstack=inputs={len(panels)}:shortest=1,"
            f"pad=iw:ih+{CAPTION_HEIGHT}:0:0:color=black,"
            f"drawtext=fontfile='{FONT}':expansion=none:textfile=caption.txt:fontsize=24:fontcolor=white:"
            f"x=14:y=h-{CAPTION_HEIGHT}+10[out]"
        )
        inputs = [part for _, path in panels for part in ("-i", str(path.resolve()))]
        ffmpeg(
            [*inputs, "-filter_complex", ";".join(chains), "-map", "[out]", *ENCODE, str(out)],
            texts,
        )
    return out


def index_clip(name: str, shows: str, look_for: str) -> None:
    """Write or replace the clip's line, and keep the lines in clip order."""
    lines = INDEX.read_text(encoding="utf-8").splitlines() if INDEX.exists() else []
    entries = {
        match.group(1): line for line in lines if (match := re.match(r"- `([^`]+)\.mp4`", line))
    }
    entries[name] = f"- `{name}.mp4`: {shows} Commit {commit()}. Look for: {look_for}"
    body = "\n".join(entries[key] for key in sorted(entries))
    INDEX.write_text(f"{INDEX_HEADER}\n{body}\n", encoding="utf-8", newline="\n")


def write_reel() -> Path:
    clips = sorted(path for path in PROGRESS_DIR.glob("[0-9][0-9]-*.mp4") if path.stem != REEL)
    if not clips:
        raise SystemExit(f"no numbered clip in {PROGRESS_DIR}")
    width, height = REEL_SIZE
    chains = [
        f"[{number}:v]fps={FPS},scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1[c{number}]"
        for number in range(len(clips))
    ]
    row = "".join(f"[c{number}]" for number in range(len(clips)))
    chains.append(f"{row}concat=n={len(clips)}:v=1:a=0[out]")
    inputs = [part for path in clips for part in ("-i", str(path))]
    out = PROGRESS_DIR / f"{REEL}.mp4"
    ffmpeg(
        [*inputs, "-filter_complex", ";".join(chains), "-map", "[out]", *ENCODE, str(out)],
        PROGRESS_DIR,
    )
    names = ", ".join(path.stem for path in clips)
    index_clip(REEL, f"The reel: {names}, joined in order.", "the whole run in one sitting.")
    return out


def panel(text: str) -> tuple[str, Path]:
    label, separator, path = text.partition("=")
    if not separator or not Path(path).is_file():
        raise argparse.ArgumentTypeError(f"give a panel as label=clip.mp4, not {text!r}")
    return label, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a progress render or the reel.")
    commands = parser.add_subparsers(dest="command", required=True)
    clip = commands.add_parser("clip")
    clip.add_argument("--name", required=True, help="NN-<what>, without .mp4")
    clip.add_argument("--panel", type=panel, action="append", required=True)
    clip.add_argument("--stage", required=True)
    clip.add_argument("--setting", required=True, help="The checkpoint or setting shown.")
    clip.add_argument("--date", default=datetime.date.today().isoformat())
    clip.add_argument("--shows", required=True)
    clip.add_argument("--look-for", required=True)
    commands.add_parser("reel")
    args = parser.parse_args()
    if args.command == "reel":
        out = write_reel()
    else:
        if not re.fullmatch(r"\d\d-[a-z0-9-]+", args.name):
            raise SystemExit("name a clip NN-<what>, lower case with hyphens")
        out = write_clip(args.name, args.panel, args.stage, args.setting, args.date)
        index_clip(args.name, args.shows, args.look_for)
    print(f"[progress_clip] {out}")


if __name__ == "__main__":
    main()
