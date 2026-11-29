"""Replay scenarios of the intake cache against the real code.

    uv run python .claude/skills/verify-intake-cache/replay.py

Each scenario calls the real `intake_holds` in a temporary folder. A stand-in replaces Blender
and does to the files what blender/intake.py main() does. It reads the inputs when it starts,
then writes skeleton.json, mesh_statistics.json, vertices.json and bone_map.json in that order.

A scenario is "stale" when a run reused build/intake/ although a file in it was built from
other inputs than the ones there at that moment. Otherwise it is "fresh".
"""

import contextlib
import io
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests" / "unit"))

import visual_rigs  # noqa: E402  the synthetic VisualRig of the unit tests

from rig2sim.core.bone_map import propose_bone_map  # noqa: E402
from rig2sim.core.mesh import DominantVertices  # noqa: E402
from rig2sim.verify import intake  # noqa: E402

FILES = ("skeleton.json", "mesh_statistics.json", "vertices.json", "bone_map.json")


class Killed(BaseException):
    """The run is killed here. Nothing after this point happens."""


class Sandbox:
    """A temporary repo root that the real intake code reads and writes."""

    def __init__(self, root: Path) -> None:
        self.input = root / "src" / "rig2sim" / "core" / "units.py"
        self.built: dict[str, str] = {}
        """The inputs each file in build/intake/ was built from."""
        self.blender_runs = 0
        self.dies_after: int | None = None
        self.edit_when_blender_starts: str | None = None
        self.stale = False
        self.steps: list[str] = []
        source = root / "assets" / "source" / "synthetic" / "rig.pmx"
        manifest = root / "assets" / "MANIFEST.sha256"
        script = root / "src" / "rig2sim" / "blender" / "intake.py"
        files = ((self.input, "v1"), (source, "rig"), (manifest, "manifest"), (script, "script"))
        for file, text in files:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
        self.patched: dict[str, Any] = {
            "REPO_ROOT": root,
            "VISUAL_RIG_SOURCE": source,
            "MANIFEST": manifest,
            "INTAKE_SCRIPT": script,
            "BUILD_DIR": root / "build",
            "INTAKE_DIR": root / "build" / "intake",
            "INTAKE_INPUTS": root / "build" / "intake" / "inputs.sha256",
            "BLENDER_SITE": root / "build" / "blender-site",
            "blender_executable": lambda pinned: root / "blender",  # pyright: ignore
            "_sync_blender_site": lambda blender_python: True,  # pyright: ignore
            "run_logged": self.blender,
        }

    def inputs(self) -> str:
        return self.input.read_text(encoding="utf-8")

    def blender(self, command: list[str], **_: Any) -> bool:
        """What Blender does to the files, as blender/intake.py main() does it."""
        self.blender_runs += 1
        if self.edit_when_blender_starts is not None:
            self.input.write_text(self.edit_when_blender_starts, encoding="utf-8")
        read = self.inputs()
        rig = visual_rigs.skeleton()
        contents = (rig, visual_rigs.mesh(), DominantVertices(by_bone={}), propose_bone_map(rig))
        for written, (name, content) in enumerate(zip(FILES, contents, strict=True)):
            if self.dies_after == written:
                raise Killed
            (intake.INTAKE_DIR / name).write_text(content.model_dump_json(), encoding="utf-8")
            self.built[name] = read
        return True

    def edit(self, version: str) -> None:
        self.input.write_text(version, encoding="utf-8")
        self.steps.append(f"an input changes, and the inputs are now {version}")

    def run(
        self, *, dies_after: int | None = None, edit_when_blender_starts: str | None = None
    ) -> None:
        """One call of the real intake_holds, as `verify fast` makes it."""
        self.dies_after = dies_after
        self.edit_when_blender_starts = edit_when_blender_starts
        hashed = self.inputs()
        before = self.blender_runs
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                intake.intake_holds()
        except Killed:
            self.steps.append(
                f"verify fast hashes {hashed}, starts Blender, and is killed after Blender "
                f"wrote {dies_after} of {len(FILES)} files"
            )
            return
        during = (
            f"; while Blender starts, an input changes to {edit_when_blender_starts}"
            if edit_when_blender_starts is not None
            else ""
        )
        if self.blender_runs > before:
            self.steps.append(f"verify fast hashes {hashed} and rebuilds build/intake/{during}")
            return
        old = [f"{name} from {self.built[name]}" for name in FILES if self.built[name] != hashed]
        if old:
            self.stale = True
            self.steps.append(
                f"verify fast hashes {hashed} and REUSES build/intake/, which holds "
                + ", ".join(old)
            )
        else:
            self.steps.append(f"verify fast hashes {hashed} and reuses build/intake/")


def plain(box: Sandbox) -> None:
    box.run()
    box.run()
    box.edit("v2")
    box.run()
    box.run()


def crash_then_revert(box: Sandbox) -> None:
    """A rebuild is killed part way, then the input changes back.

    `INTAKE_INPUTS.unlink` in _build_intake makes the next run rebuild."""
    box.run()
    box.edit("v2")
    box.run(dies_after=1)
    box.edit("v1")
    box.run()


def edit_during_build_then_revert(box: Sandbox) -> None:
    """Finding F1. An input changes after the run hashed it and before Blender reads it."""
    box.run(edit_when_blender_starts="v2")
    box.edit("v1")
    box.run()


SCENARIOS: dict[str, Callable[[Sandbox], None]] = {
    "plain": plain,
    "crash_then_revert": crash_then_revert,
    "edit_during_build_then_revert": edit_during_build_then_revert,
}


def play(name: str) -> tuple[str, list[str]]:
    """Run one scenario against the real code. Returns "fresh" or "stale", and the steps."""
    with tempfile.TemporaryDirectory() as folder:
        box = Sandbox(Path(folder))
        kept = {attribute: getattr(intake, attribute) for attribute in box.patched}
        try:
            for attribute, value in box.patched.items():
                setattr(intake, attribute, value)
            SCENARIOS[name](box)
        finally:
            for attribute, value in kept.items():
                setattr(intake, attribute, value)
    return ("stale" if box.stale else "fresh"), box.steps


def main() -> None:
    for name in SCENARIOS:
        outcome, steps = play(name)
        print(f"{name}: {outcome}")
        for number, step in enumerate(steps, start=1):
            print(f"  {number}. {step}")


if __name__ == "__main__":
    main()
