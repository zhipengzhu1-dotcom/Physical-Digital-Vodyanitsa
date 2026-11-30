"""Reads the stack that the repo files and this host actually hold, to compare with the StackPin."""

import os
import platform
import re
import shutil
import subprocess
import tomllib
from importlib.metadata import PackageNotFoundError, requires
from pathlib import Path
from typing import Any

from rig2sim.core.stack import ObservedStack, StackPin, find_drift, load_stack_pin
from rig2sim.verify.nvml import read_gpu
from rig2sim.verify.repo import (
    PERF_HISTORY,
    REPO_ROOT,
    SMOKE_BASELINE,
    STACK_TOML,
    STOCK_SMOKE,
)


def check_stack_pin(*, gpu_required: bool) -> tuple[StackPin, ObservedStack, list[str]]:
    """The StackPin, what this repo and host hold, and every way they drift from the pin."""
    pin = load_stack_pin(STACK_TOML)
    observed = observe_stack(pin)
    return pin, observed, find_drift(pin, observed, gpu_required=gpu_required)


def observe_stack(pin: StackPin) -> ObservedStack:
    lock = _load_toml(REPO_ROOT / "uv.lock")
    locked = {package["name"]: package for package in lock["package"]}
    project = _load_toml(REPO_ROOT / "pyproject.toml")
    gpu = read_gpu()
    return ObservedStack(
        isaaclab_source_commit=project["tool"]["uv"]["sources"]["isaaclab"]["rev"],
        isaaclab_locked_commit=locked["isaaclab"]["source"]["git"].rpartition("#")[2],
        isaaclab_locked_version=locked["isaaclab"]["version"],
        isaacsim_locked_version=locked["isaacsim"]["version"],
        isaacsim_declared_by_isaaclab=_isaacsim_declared_by_isaaclab(),
        python_version_file=(REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip(),
        python=platform.python_version(),
        nvidia_driver=gpu.driver if gpu else None,
        blender=_blender_version(pin.blender.version),
        mmd_tools=_mmd_tools_version(pin.blender.version),
    )


def git_commit() -> str | None:
    """The checked-out commit, with a "-dirty" suffix when tracked files differ from it.

    The perf history, the stock SmokeTest results and the SmokeTest baselines are left out:
    `verify train` and `verify sim` append to them themselves.
    """
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    if head.returncode != 0:
        return None
    status = subprocess.run(
        [
            *("git", "status", "--porcelain", "--untracked-files=no", "--", "."),
            f":(exclude){PERF_HISTORY.relative_to(REPO_ROOT).as_posix()}",
            f":(exclude){STOCK_SMOKE.relative_to(REPO_ROOT).as_posix()}",
            f":(exclude){SMOKE_BASELINE.relative_to(REPO_ROOT).as_posix()}",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return head.stdout.strip() + ("-dirty" if status.stdout.strip() else "")


def _load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        return tomllib.load(file)


def _isaacsim_declared_by_isaaclab() -> str | None:
    """The Isaac Sim version the installed Isaac Lab requires, or None without Isaac Lab."""
    try:
        requirements = requires("isaaclab") or []
    except PackageNotFoundError:
        return None
    for requirement in requirements:
        match = re.fullmatch(r'isaacsim(\[[^\]]*\])?==(\S+); extra == "isaacsim"', requirement)
        if match is not None:
            return match.group(2)
    return "no exact version"


def _blender_version(pinned: str) -> str | None:
    executable = blender_executable(pinned)
    if executable is None:
        return None
    output = subprocess.run(
        [str(executable), "--version"], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r"^Blender (\d+\.\d+\.\d+)", output, re.MULTILINE)
    if match is None:
        raise RuntimeError(f"{executable} --version printed no Blender version:\n{output}")
    return match.group(1)


def _mmd_tools_version(pinned_blender: str) -> str | None:
    """The version in the manifest of every MMD Tools extension the pinned Blender series has
    installed for this user, or None when it has none. Two different versions show as both."""
    app_data = os.environ.get("APPDATA")
    if app_data is None:
        return None
    series = ".".join(pinned_blender.split(".")[:2])
    extensions = Path(app_data) / "Blender Foundation" / "Blender" / series / "extensions"
    versions = sorted(
        {
            _load_toml(manifest)["version"]
            for manifest in extensions.glob("*/mmd_tools/blender_manifest.toml")
        }
    )
    return " and ".join(versions) or None


def blender_executable(pinned: str) -> Path | None:
    """Blender on PATH, else the default Windows install folder of the pinned release series."""
    on_path = shutil.which("blender")
    if on_path is not None:
        return Path(on_path)
    program_files = os.environ.get("PROGRAMFILES")
    if program_files is None:
        return None
    series = ".".join(pinned.split(".")[:2])
    default = Path(program_files) / "Blender Foundation" / f"Blender {series}" / "blender.exe"
    return default if default.exists() else None
