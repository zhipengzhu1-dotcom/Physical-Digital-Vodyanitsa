"""StackPin: stack.toml admits only exact versions, and drift from it is reported."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rig2sim.core.stack import ObservedStack, StackPin, find_drift, load_stack_pin

COMMIT = "39394453ceaac256349ad822e675a93485373667"
PIN = StackPin.model_validate(
    {
        "isaaclab": {"version": "3.0.0", "commit": COMMIT},
        "isaacsim": {"version": "6.2.0.0"},
        "python": {"version": "3.12.14"},
        "nvidia_driver": {"version": "610.88"},
        "blender": {"version": "5.2.3"},
        "mmd_tools": {"version": "4.5.14"},
    }
)
MATCHING = ObservedStack(
    isaaclab_source_commit=COMMIT,
    isaaclab_locked_commit=COMMIT,
    isaaclab_locked_version="3.0.0",
    isaacsim_locked_version="6.2.0.0",
    isaacsim_declared_by_isaaclab="6.2.0.0",
    python_version_file="3.12.14",
    python="3.12.14",
    nvidia_driver="610.88",
    blender="5.2.3",
    mmd_tools="4.5.14",
)


def write_stack_toml(directory: Path, *, python: str = "3.12.14", commit: str = COMMIT) -> Path:
    path = directory / "stack.toml"
    path.write_text(
        f'[isaaclab]\nversion = "3.0.0"\ncommit = "{commit}"\n'
        '[isaacsim]\nversion = "6.2.0.0"\n'
        f'[python]\nversion = "{python}"\n'
        '[nvidia_driver]\nversion = "610.88"\n'
        '[blender]\nversion = "5.2.3"\n'
        '[mmd_tools]\nversion = "4.5.14"\n',
        encoding="utf-8",
    )
    return path


def test_stack_toml_with_exact_versions_loads(tmp_path: Path) -> None:
    assert load_stack_pin(write_stack_toml(tmp_path)) == PIN


@pytest.mark.parametrize("version", ["latest", ">=3.12", "3.12.*", "3.12", "3", "v3.12.14", ""])
def test_inexact_version_is_rejected(tmp_path: Path, version: str) -> None:
    with pytest.raises(ValidationError):
        load_stack_pin(write_stack_toml(tmp_path, python=version))


@pytest.mark.parametrize("commit", ["3939445", "release/3.0.0", "v3.0.0", COMMIT.upper()])
def test_isaaclab_pin_must_be_a_full_commit(tmp_path: Path, commit: str) -> None:
    with pytest.raises(ValidationError):
        load_stack_pin(write_stack_toml(tmp_path, commit=commit))


def test_missing_component_is_rejected(tmp_path: Path) -> None:
    path = write_stack_toml(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace('[blender]\nversion = "5.2.3"\n', ""),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_stack_pin(path)


def test_matching_stack_has_no_drift() -> None:
    assert find_drift(PIN, MATCHING, gpu_required=True) == []


@pytest.mark.parametrize(
    ("field", "found"),
    [
        ("isaaclab_source_commit", "0" * 40),
        ("isaaclab_locked_commit", "0" * 40),
        ("isaaclab_locked_version", "3.1.0"),
        ("isaacsim_locked_version", "6.1.0.0"),
        ("isaacsim_declared_by_isaaclab", "6.3.0.0"),
        ("python_version_file", "3.12.12"),
        ("python", "3.12.12"),
        ("nvidia_driver", "595.97"),
        ("blender", "5.3.0"),
        ("mmd_tools", "4.5.13"),
    ],
)
def test_each_drifted_component_is_reported(field: str, found: str) -> None:
    drift = find_drift(PIN, MATCHING.model_copy(update={field: found}), gpu_required=False)
    assert len(drift) == 1
    assert found in drift[0]


def test_host_without_nvidia_driver_drifts_only_when_the_tier_needs_the_gpu() -> None:
    no_gpu = MATCHING.model_copy(update={"nvidia_driver": None})
    assert find_drift(PIN, no_gpu, gpu_required=False) == []
    assert len(find_drift(PIN, no_gpu, gpu_required=True)) == 1


def test_host_without_isaaclab_drifts_only_when_the_tier_needs_the_gpu() -> None:
    no_isaaclab = MATCHING.model_copy(update={"isaacsim_declared_by_isaaclab": None})
    assert find_drift(PIN, no_isaaclab, gpu_required=False) == []
    assert len(find_drift(PIN, no_isaaclab, gpu_required=True)) == 1


@pytest.mark.parametrize("field", ["blender", "mmd_tools"])
def test_host_without_blender_or_mmd_tools_is_not_drift(field: str) -> None:
    missing = MATCHING.model_copy(update={field: None})
    assert find_drift(PIN, missing, gpu_required=True) == []
