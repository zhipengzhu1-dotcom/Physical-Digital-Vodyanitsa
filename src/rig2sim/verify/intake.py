"""The two `verify fast` checks of M1: SourceAssets against their manifest (INV-01), and the
intake of the VisualRig, built in Blender when it is out of date and then validated."""

import hashlib
import os
import subprocess
import time
from pathlib import Path

from rig2sim.core.bone_map import BoneMap
from rig2sim.core.config import IntakeConfig, load_config
from rig2sim.core.intake import missing_limb_joints, render_report, validate_intake
from rig2sim.core.manifest import find_manifest_failures, parse_manifest
from rig2sim.core.mesh import MeshStatistics
from rig2sim.core.skeleton import VisualSkeleton
from rig2sim.core.stack import StackPin, load_stack_pin
from rig2sim.verify.host import blender_executable
from rig2sim.verify.process import run_logged, uv_executable
from rig2sim.verify.repo import (
    ASSETS_DIR,
    BUILD_DIR,
    CONFIG,
    MANIFEST,
    REPO_ROOT,
    SOURCE_ASSETS_DIR,
    STACK_TOML,
    VISUAL_RIG_SOURCE,
)

INTAKE_DIR = BUILD_DIR / "intake"
INTAKE_INPUTS = INTAKE_DIR / "inputs.sha256"
"""What the files in build/intake/ were built from. They are rebuilt when it changes."""
INTAKE_SCRIPT = REPO_ROOT / "src" / "rig2sim" / "blender" / "intake.py"
BLENDER_SITE = BUILD_DIR / "blender-site"
"""The packages of the `blender` dependency group, installed for Blender's own Python."""


def source_assets_match_manifest() -> bool:
    """INV-01. Every file under assets/source/ is in the manifest with its sha256, and every
    file in the manifest is there."""
    if not MANIFEST.exists():
        print(f"{MANIFEST.relative_to(REPO_ROOT).as_posix()} is missing")
        return False
    manifest = parse_manifest(MANIFEST.read_text(encoding="utf-8"))
    present = {
        path.relative_to(ASSETS_DIR).as_posix(): _sha256(path)
        for path in sorted(SOURCE_ASSETS_DIR.rglob("*"))
        if path.is_file()
    }
    if not present:
        print(
            f"SourceAssets: none on this host, so none of the {len(manifest)} in the manifest "
            "was compared"
        )
        return True
    failures = find_manifest_failures(manifest, present)
    for failure in failures:
        print(f"INV-01: {failure}")
    if not failures:
        print(f"{len(present)} SourceAssets match their sha256 in the manifest")
    return not failures


def intake_holds() -> bool:
    """Build build/intake/ if its inputs changed, then validate it and write the report."""
    source = VISUAL_RIG_SOURCE.relative_to(REPO_ROOT).as_posix()
    if not VISUAL_RIG_SOURCE.exists():
        print(f"VisualRig: {source} is not on this host, so the intake was not validated")
        return True
    pin = load_stack_pin(STACK_TOML)
    blender = blender_executable(pin.blender.version)
    if blender is None:
        print("Blender: none on this host, so the intake was not validated")
        return True

    config = load_config(CONFIG).intake
    inputs = _intake_inputs(pin, config)
    if INTAKE_INPUTS.exists() and INTAKE_INPUTS.read_text(encoding="utf-8") == inputs:
        built = "reused, its inputs are unchanged"
    else:
        started = time.perf_counter()
        if not _build_intake(blender, pin.blender.version, source, config):
            return False
        INTAKE_INPUTS.write_text(inputs, encoding="utf-8")
        built = f"built in {time.perf_counter() - started:.1f} s"

    skeleton = VisualSkeleton.model_validate_json(_read("skeleton.json"))
    mesh = MeshStatistics.model_validate_json(_read("mesh_statistics.json"))
    bone_map = BoneMap.model_validate_json(_read("bone_map.json"))
    checks = validate_intake(skeleton, mesh, bone_map)
    report = INTAKE_DIR / "report.md"
    report.write_text(render_report(skeleton, mesh, bone_map, checks), encoding="utf-8")

    print(f"SourceAsset  {skeleton.source}")
    print(f"Loaded with  Blender {skeleton.blender} and {skeleton.importer}; {built}")
    for check in checks:
        print(f"{'FAIL' if check.failures else 'PASS'}  {check.name}: {check.measured}")
        for failure in check.failures:
            print(f"      {failure}")
    missing = missing_limb_joints(bone_map)
    if missing:
        print(
            "STOP  The VisualRig has no bone for "
            f"{', '.join(joint.value for joint in missing)}. Missing arm or leg joints change "
            "the task and need a human decision (CONTRACT.md, M1)."
        )
    print(f"Report       {report.relative_to(REPO_ROOT).as_posix()}, with the class of every bone")
    return not any(check.failures for check in checks)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(name: str) -> str:
    return (INTAKE_DIR / name).read_text(encoding="utf-8")


def _intake_inputs(pin: StackPin, config: IntakeConfig) -> str:
    """One hash over the StackPin, the intake config, the SourceAsset manifest, and the code
    that runs in Blender: the intake script and all of `core`. A change to any of them rebuilds
    build/intake/.

    The manifest stands for the SourceAssets: INV-01, the check before this one, fails when a
    SourceAsset differs from it."""
    digest = hashlib.sha256(pin.model_dump_json().encode())
    digest.update(config.model_dump_json().encode())
    code = sorted((REPO_ROOT / "src" / "rig2sim" / "core").glob("*.py"))
    for path in (MANIFEST, INTAKE_SCRIPT, *code):
        digest.update(path.relative_to(REPO_ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _build_intake(blender: Path, blender_version: str, source: str, config: IntakeConfig) -> bool:
    INTAKE_DIR.mkdir(parents=True, exist_ok=True)
    INTAKE_INPUTS.unlink(missing_ok=True)
    series = ".".join(blender_version.split(".")[:2])
    if not _sync_blender_site(blender.parent / series / "python" / "bin" / "python.exe"):
        return False
    return run_logged(
        [
            str(blender),
            "--background",
            "--factory-startup",
            "--python-use-system-env",
            *("--python-exit-code", "1"),
            *("--python", str(INTAKE_SCRIPT)),
            "--",
            *("--source", source),
            *("--out", str(INTAKE_DIR)),
            *("--metres-per-mmd-unit", repr(config.metres_per_mmd_unit)),
        ],
        cwd=REPO_ROOT,
        environment=blender_environment(),
        log=INTAKE_DIR / "blender.log",
    )


def blender_environment() -> dict[str, str]:
    """For a script under src/rig2sim/blender: this repo's `rig2sim` and the `blender`
    dependency group on Blender's Python path, and nothing from the caller's Python."""
    environment = {
        key: value for key, value in os.environ.items() if not key.upper().startswith("PYTHON")
    }
    return environment | {
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), str(BLENDER_SITE)]),
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
    }


def _sync_blender_site(blender_python: Path) -> bool:
    """Install the `blender` dependency group, exactly as locked, where Blender's Python is
    pointed at it. Blender's own files are not touched."""
    uv = uv_executable()
    if uv is None:
        print("uv is not on PATH; cannot install the blender dependency group")
        return False
    requirements = BUILD_DIR / "blender-site.txt"
    export = [uv, "export", "--quiet", "--locked", "--no-emit-project", "--no-hashes"]
    export += ["--only-group", "blender", "--output-file", str(requirements)]
    install = [uv, "pip", "install", "--quiet", "--python", str(blender_python)]
    install += ["--target", str(BLENDER_SITE), "--requirement", str(requirements)]
    return all(
        subprocess.run(command, cwd=REPO_ROOT, check=False).returncode == 0
        for command in (export, install)
    )
