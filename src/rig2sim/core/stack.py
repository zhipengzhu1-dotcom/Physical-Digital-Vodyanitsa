"""StackPin: the exact stack versions in stack.toml, and the comparison that finds drift."""

import tomllib
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

ExactVersion = Annotated[str, StringConstraints(pattern=r"^\d+(\.\d+)+$")]
"""Dotted numbers only, so ranges, wildcards and "latest" fail validation."""

PatchVersion = Annotated[str, StringConstraints(pattern=r"^\d+\.\d+\.\d+$")]
"""Major, minor and patch, for components where "3.12" would still float."""

CommitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class VersionPin(Frozen):
    version: ExactVersion


class PatchVersionPin(Frozen):
    version: PatchVersion


class IsaacLabPin(Frozen):
    version: PatchVersion
    commit: CommitSha


class StackPin(Frozen):
    isaaclab: IsaacLabPin
    isaacsim: VersionPin
    python: PatchVersionPin
    nvidia_driver: VersionPin
    blender: PatchVersionPin
    mmd_tools: PatchVersionPin
    """The Blender extension that loads the PMX SourceAsset for intake."""


class ObservedStack(Frozen):
    """What the repo files and this host hold. None means the host has no such component."""

    isaaclab_source_commit: str
    isaaclab_locked_commit: str
    isaaclab_locked_version: str
    isaacsim_locked_version: str
    isaacsim_declared_by_isaaclab: str | None
    python_version_file: str
    python: str
    nvidia_driver: str | None
    blender: str | None
    mmd_tools: str | None


def load_stack_pin(path: Path) -> StackPin:
    with path.open("rb") as file:
        return StackPin.model_validate(tomllib.load(file))


def find_drift(pin: StackPin, observed: ObservedStack, *, gpu_required: bool) -> list[str]:
    """Describe every place where the observed stack differs from the pin.

    A host without an NVIDIA driver, or without Isaac Lab installed, is drift only when the tier
    needs the GPU. A host without Blender or MMD Tools is never drift: intake skips the VisualRig
    there.
    """
    expected_and_found: list[tuple[str, str, str | None]] = [
        (
            "Isaac Lab commit in pyproject.toml",
            pin.isaaclab.commit,
            observed.isaaclab_source_commit,
        ),
        ("Isaac Lab commit in uv.lock", pin.isaaclab.commit, observed.isaaclab_locked_commit),
        ("Isaac Lab version in uv.lock", pin.isaaclab.version, observed.isaaclab_locked_version),
        ("Isaac Sim version in uv.lock", pin.isaacsim.version, observed.isaacsim_locked_version),
        ("Python in .python-version", pin.python.version, observed.python_version_file),
        ("Python running verify", pin.python.version, observed.python),
    ]
    if observed.isaacsim_declared_by_isaaclab is not None or gpu_required:
        expected_and_found.append(
            (
                "Isaac Sim version the installed Isaac Lab declares",
                pin.isaacsim.version,
                observed.isaacsim_declared_by_isaaclab,
            )
        )
    if observed.nvidia_driver is not None or gpu_required:
        expected_and_found.append(
            ("NVIDIA driver", pin.nvidia_driver.version, observed.nvidia_driver)
        )
    if observed.blender is not None:
        expected_and_found.append(("Blender", pin.blender.version, observed.blender))
    if observed.mmd_tools is not None:
        expected_and_found.append(("MMD Tools", pin.mmd_tools.version, observed.mmd_tools))
    return [
        f"{component}: pinned {expected}, found {found or 'none on this host'}"
        for component, expected, found in expected_and_found
        if expected != found
    ]
