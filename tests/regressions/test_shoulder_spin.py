"""INV-07: the RandomAction Blowup of seed 3 on PhysicsProxySpec 2adece6e1ac2. An untrained
Policy's target turned a shoulder's rotation vector past PhysX's 180 deg flip, the PD error turned
around, and the arm spun at the joint velocity cap. The 175 deg target cap of the action mapping
(sim/action_mapping.py pd_targets) fixed it.

Replayed on the GPU on 2026-11-30 at 64 envs: with the cap off, a Blowup, 1965 joint-steps in the
other rotation-vector form and 3.1e13 m/s; with the cap, none, 0 and 9.50 m/s
(build/checks/m35-close/nocap/nocap-ra-s3.json and cap-ra-s3.json).

Marked `sim`: `verify sim` runs it, `verify fast` and CI deselect it. C2 keeps the spec out of git,
so the test rebuilds it from build/intake/ (`uv run verify fast`) and names it by hash.
"""

import sys
from pathlib import Path

import pytest

from rig2sim.core.smoke import SmokePhaseResult
from rig2sim.core.thresholds import RANDOM_ACTION_MAX_LINK_SPEED_M_S
from rig2sim.verify.process import run_logged
from rig2sim.verify.proxy import built_spec
from rig2sim.verify.simulator import sim_environment

SPEC_HASH = "2adece6e1ac2db86521d0b22ca4478a8aa51efaf8e915d633baa0dcd0ab60149"
SEED = 3
PHASE = "RandomAction"


@pytest.mark.sim
def test_the_shoulder_no_longer_spins_through_the_rotation_vector_flip(tmp_path: Path) -> None:
    environment = sim_environment()
    assert environment is not None, "Isaac Sim needs its EULA accepted, as printed above"
    spec = built_spec()
    assert spec is not None, "no PhysicsProxySpec here: run `uv run verify fast` for build/intake/"
    if spec.spec_hash() != SPEC_HASH:
        pytest.fail(
            f"the PhysicsProxySpec is now {spec.spec_hash()[:12]}, not {SPEC_HASH[:12]}. This "
            "replay is only shown to catch the shoulder spin on SPEC_HASH. Show it again on the "
            f"new spec, {PHASE} seed {SEED} with the target cap off spins, before updating "
            "SPEC_HASH."
        )
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(spec.model_dump_json(indent=1), encoding="utf-8")
    usd = tmp_path / "proxy.usda"
    out = tmp_path / f"{PHASE}-seed{SEED}.json"

    def run(module: str, *arguments: str) -> bool:
        return run_logged(
            [sys.executable, "-m", module, *arguments],
            cwd=tmp_path,
            environment=environment,
            log=tmp_path / f"{module.rsplit('.', 1)[-1]}.log",
        )

    assert run("rig2sim.sim.proxy_usd", "--spec", str(spec_file), "--out", str(usd))
    assert run(
        "rig2sim.sim.smoke",
        *("--usd", str(usd), "--spec", str(spec_file)),
        *("--phase", PHASE, "--seed", str(SEED), "--out", str(out)),
    )
    result = SmokePhaseResult.model_validate_json(out.read_text(encoding="utf-8"))
    assert not result.non_finite, "Blowup: a non-finite state"
    assert result.rotation_vector_flips == 0
    assert result.max_link_speed_m_s < RANDOM_ACTION_MAX_LINK_SPEED_M_S
