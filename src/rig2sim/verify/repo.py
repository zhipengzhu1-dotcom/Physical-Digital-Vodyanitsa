"""Where things live in this repo and in the environment `verify` runs in."""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
STACK_TOML = REPO_ROOT / "stack.toml"
CONFIG = REPO_ROOT / "config" / "vodyanitsa.toml"
PERF_HISTORY = REPO_ROOT / "perf" / "history.jsonl"
STOCK_SMOKE = REPO_ROOT / "perf" / "stock-smoke.jsonl"
"""The stock body's SmokeTest results, measured by `verify sim` once per StackPin, stock spec hash
and SmokeTest code hash."""
SMOKE_BASELINE = REPO_ROOT / "perf" / "smoke-baseline.jsonl"
"""The PhysicsProxy's SmokeTest regression baselines, appended by `verify sim --baseline`."""
BUILD_DIR = REPO_ROOT / "build"
DOTENV = REPO_ROOT / ".env"
ASSETS_DIR = REPO_ROOT / "assets"
MANIFEST = ASSETS_DIR / "MANIFEST.sha256"
SOURCE_ASSETS_DIR = ASSETS_DIR / "source"
VISUAL_RIG_SOURCE = SOURCE_ASSETS_DIR / "vodyanitsa" / "沃雅妮莎.pmx"
"""The SourceAsset file that holds the VisualRig: the form of Vodyanitsa that has legs."""


def environment_script(name: str) -> Path:
    """A console script installed beside the Python that runs `verify`."""
    return Path(sys.executable).with_name(name + (".exe" if os.name == "nt" else ""))
