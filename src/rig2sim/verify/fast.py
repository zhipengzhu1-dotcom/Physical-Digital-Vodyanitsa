"""`verify fast`: lint, types, import contracts, tests, the StackPin, the SourceAsset manifest,
the intake, the static checks of the PhysicsProxySpec, and the ReferenceMotion with its replay
clip. No GPU."""

import subprocess
import time
from collections.abc import Callable

from rig2sim.verify.host import check_stack_pin
from rig2sim.verify.intake import intake_holds, source_assets_match_manifest
from rig2sim.verify.motion import reference_motion_holds
from rig2sim.verify.proxy import proxy_spec_holds
from rig2sim.verify.repo import REPO_ROOT, environment_script

LINTED = ("src", "tests")
"""The code this repo owns. Other top-level folders hold earlier work that git does not track."""


def run_fast() -> int:
    """Run every check, even after one fails, and return 1 if any failed."""
    checks: list[tuple[str, Callable[[], bool]]] = [
        ("ruff check", _tool("ruff", "check", *LINTED)),
        ("ruff format", _tool("ruff", "format", "--check", *LINTED)),
        ("pyright", _tool("pyright")),
        ("import-linter", _tool("lint-imports")),
        ("pytest", _tool("pytest", "-m", "not sim")),
        ("StackPin", _stack_pin_holds),
        ("SourceAsset manifest", source_assets_match_manifest),
        ("intake", intake_holds),
        ("PhysicsProxySpec", proxy_spec_holds),
        ("ReferenceMotion", reference_motion_holds),
    ]
    results: list[tuple[str, bool, float]] = []
    for name, check in checks:
        print(f"\n== {name} ==", flush=True)
        started = time.perf_counter()
        results.append((name, check(), time.perf_counter() - started))

    print("\n== verify fast ==")
    for name, passed, seconds in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name:<20} {seconds:5.1f} s")
    print(f"total {sum(seconds for _, _, seconds in results):.1f} s")
    return 0 if all(passed for _, passed, _ in results) else 1


def _tool(name: str, *arguments: str) -> Callable[[], bool]:
    """A check that runs a console script from the environment `verify` itself runs in."""
    command = [str(environment_script(name)), *arguments]

    def run() -> bool:
        return subprocess.run(command, cwd=REPO_ROOT, check=False).returncode == 0

    return run


def _stack_pin_holds() -> bool:
    pin, observed, drift = check_stack_pin(gpu_required=False)
    for line in drift:
        print(f"drift: {line}")
    if not drift:
        print(
            f"Isaac Lab {pin.isaaclab.version} ({pin.isaaclab.commit[:7]}), "
            f"Isaac Sim {pin.isaacsim.version}, Python {pin.python.version}, "
            f"NVIDIA driver {pin.nvidia_driver.version}, Blender {pin.blender.version}, "
            f"MMD Tools {pin.mmd_tools.version}: no drift"
        )
    for component, found in (
        ("NVIDIA driver", observed.nvidia_driver),
        ("Blender", observed.blender),
        ("MMD Tools", observed.mmd_tools),
        ("Isaac Lab", observed.isaacsim_declared_by_isaaclab),
    ):
        if found is None:
            print(f"{component}: none on this host, so its pin was not compared")
    return not drift
