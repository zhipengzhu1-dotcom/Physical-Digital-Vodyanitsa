"""How `verify` runs the other programs it drives."""

import os
import shutil
import subprocess
from pathlib import Path


def uv_executable() -> str | None:
    """The uv that started `verify`, else the one on PATH."""
    return os.environ.get("UV") or shutil.which("uv")


def run_logged(command: list[str], *, cwd: Path, environment: dict[str, str], log: Path) -> bool:
    """Run a command with its output in a log file. On failure, print the end of the log."""
    with log.open("wb") as output:
        finished = subprocess.run(
            command, cwd=cwd, env=environment, stdout=output, stderr=subprocess.STDOUT, check=False
        )
    if finished.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        print(f"{command[0]} exited with {finished.returncode}. End of {log}:")
        print("\n".join(tail))
    return finished.returncode == 0
