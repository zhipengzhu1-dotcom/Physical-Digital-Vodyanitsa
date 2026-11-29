"""The intake cache key: a change to the StackPin, the intake config, the manifest or the intake
code rebuilds build/intake/, and the SourceAsset itself does not."""

from pathlib import Path

import pytest

from rig2sim.core.config import IntakeConfig
from rig2sim.core.stack import StackPin
from rig2sim.verify import intake

PIN = StackPin.model_validate(
    {
        "isaaclab": {"version": "3.0.0", "commit": "39394453ceaac256349ad822e675a93485373667"},
        "isaacsim": {"version": "6.2.0.0"},
        "python": {"version": "3.12.14"},
        "nvidia_driver": {"version": "610.88"},
        "blender": {"version": "5.2.3"},
        "mmd_tools": {"version": "4.5.14"},
    }
)
CONFIG = IntakeConfig(metres_per_mmd_unit=0.08)
INPUTS = ("assets/MANIFEST.sha256", "src/rig2sim/blender/intake.py", "src/rig2sim/core/units.py")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with every file the key reads, and a SourceAsset it does not read."""
    for name in (*INPUTS, "assets/source/rig.pmx"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name, encoding="utf-8")
    monkeypatch.setattr(intake, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(intake, "MANIFEST", tmp_path / INPUTS[0])
    monkeypatch.setattr(intake, "INTAKE_SCRIPT", tmp_path / INPUTS[1])
    return tmp_path


@pytest.mark.parametrize("name", INPUTS)
def test_a_changed_input_file_changes_the_key(repo: Path, name: str) -> None:
    before = intake._intake_inputs(PIN, CONFIG)  # pyright: ignore[reportPrivateUsage]
    (repo / name).write_text("changed", encoding="utf-8")
    assert intake._intake_inputs(PIN, CONFIG) != before  # pyright: ignore[reportPrivateUsage]


def test_a_changed_stack_pin_changes_the_key(repo: Path) -> None:
    changed = StackPin.model_validate(PIN.model_dump() | {"mmd_tools": {"version": "4.5.15"}})
    assert intake._intake_inputs(changed, CONFIG) != intake._intake_inputs(PIN, CONFIG)  # pyright: ignore[reportPrivateUsage]


def test_a_changed_intake_config_changes_the_key(repo: Path) -> None:
    changed = IntakeConfig(metres_per_mmd_unit=0.1)
    assert intake._intake_inputs(PIN, changed) != intake._intake_inputs(PIN, CONFIG)  # pyright: ignore[reportPrivateUsage]


def test_the_source_asset_itself_is_not_hashed(repo: Path) -> None:
    """The manifest stands for it. INV-01 fails when the two differ."""
    before = intake._intake_inputs(PIN, CONFIG)  # pyright: ignore[reportPrivateUsage]
    (repo / "assets/source/rig.pmx").write_text("changed", encoding="utf-8")
    assert intake._intake_inputs(PIN, CONFIG) == before  # pyright: ignore[reportPrivateUsage]
