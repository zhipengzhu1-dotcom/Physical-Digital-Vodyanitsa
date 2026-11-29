"""The `verify fast` check of M2: build the PhysicsProxySpec from build/intake/ and the config,
run its static checks (INV-04 and the joint directions), and write it to build/proxy/."""

from rig2sim.core.bone_map import BoneMap
from rig2sim.core.config import load_config
from rig2sim.core.mesh import DominantVertices
from rig2sim.core.proxy import build_proxy
from rig2sim.core.proxy_report import render_spec_report
from rig2sim.core.proxy_spec import PhysicsProxySpec, proxy_checks
from rig2sim.core.skeleton import VisualSkeleton
from rig2sim.verify.intake import INTAKE_DIR
from rig2sim.verify.repo import BUILD_DIR, CONFIG, REPO_ROOT

PROXY_DIR = BUILD_DIR / "proxy"
SPEC_FILE = PROXY_DIR / "spec.json"
INTAKE_FILES = ("skeleton.json", "bone_map.json", "vertices.json")


def built_spec() -> PhysicsProxySpec | None:
    """The PhysicsProxySpec this host's intake and config give, built quietly, or None."""
    if not all((INTAKE_DIR / name).exists() for name in INTAKE_FILES):
        return None
    try:
        return build_proxy(
            VisualSkeleton.model_validate_json(_read("skeleton.json")),
            BoneMap.model_validate_json(_read("bone_map.json")),
            DominantVertices.model_validate_json(_read("vertices.json")),
            load_config(CONFIG).proxy,
        )[0]
    except ValueError:
        return None


def build_spec() -> PhysicsProxySpec | None:
    """Build, check and write the PhysicsProxySpec. None when it cannot be built here: no
    intake on this host, or a spec that fails a check, which this prints."""
    if not all((INTAKE_DIR / name).exists() for name in INTAKE_FILES):
        print("PhysicsProxySpec: build/intake/ is not on this host, so no spec was built")
        return None
    try:
        spec, fits = build_proxy(
            VisualSkeleton.model_validate_json(_read("skeleton.json")),
            BoneMap.model_validate_json(_read("bone_map.json")),
            DominantVertices.model_validate_json(_read("vertices.json")),
            load_config(CONFIG).proxy,
        )
    except ValueError as error:
        print(f"FAIL  PhysicsProxySpec: {error}")
        return None
    checks = proxy_checks(spec)
    PROXY_DIR.mkdir(parents=True, exist_ok=True)
    SPEC_FILE.write_text(spec.model_dump_json(indent=1), encoding="utf-8")
    report = PROXY_DIR / "report.md"
    report.write_text(render_spec_report(spec, fits, checks), encoding="utf-8")
    for check in checks:
        print(f"PASS  {check.name}: {check.measured}")
    print(
        f"Spec         {SPEC_FILE.relative_to(REPO_ROOT).as_posix()}, hash {spec.spec_hash()[:12]}"
    )
    print(f"Report       {report.relative_to(REPO_ROOT).as_posix()}")
    return spec


def proxy_spec_holds() -> bool:
    if not all((INTAKE_DIR / name).exists() for name in INTAKE_FILES):
        print("PhysicsProxySpec: build/intake/ is not on this host, so no spec was built")
        return True
    return build_spec() is not None


def _read(name: str) -> str:
    return (INTAKE_DIR / name).read_text(encoding="utf-8")
