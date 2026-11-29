"""Where things live in this repo and in the environment `verify` runs in."""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
STACK_TOML = REPO_ROOT / "stack.toml"
PERF_HISTORY = REPO_ROOT / "perf" / "history.jsonl"
BUILD_DIR = REPO_ROOT / "build"
DOTENV = REPO_ROOT / ".env"


def environment_script(name: str) -> Path:
    """A console script installed beside the Python that runs `verify`."""
    return Path(sys.executable).with_name(name + (".exe" if os.name == "nt" else ""))
