"""The tracking task's Blowups on the first step after a reset, on PhysicsProxySpec 2adece6e1ac2.
PhysX keeps a foot's friction anchors on the ground from one step to the next and checks them only
along the contact normal, so a reset that moved a standing foot to another spot of the ground,
tilted as it stood, kept its anchor where it stood, and friction pulled it back there. Dump 4436's
left foot took 12.0 kN of friction and 15.0 kN normal in that step, against 172 and 134 N of
friction (799 and 530 N normal) in the two physics steps after the same reset into a fresh scene
(build/checks/blowup-recorder/variants/4436-contacts-*); the feet flew at 21-61 m/s. The
clearing step of TrackingEnv (sim/tracking_env.py) holds a reset env clear of the ground for one
physics step, so PhysX drops those contacts. The 17 Blowups of 600 steps of 25600 envs under run
4's Policy (51225 resets) were replayed one by one from their dumps; 16 blew up again without the
clearing step and none with it, and the same 600 steps with it had 0 Blowups in 51208 resets
(build/checks/blowup-recorder/, measured on the GPU on 2026-11-30).

The dumps are derived data under build/ (C2), so this test builds its case instead, with
sim/ground_reset.py: 24 pairs of envs, one standing 1 s in the ReferenceMotion's first pose, its
partner 1 m up, both then reset and put in the state the standing one settled in, moved 0.25, 0.5
or 1 m in 8 directions. It does not blow up without the clearing step; it pins the stale anchors
instead. Measured on the GPU on 2026-11-30, without the clearing step: the stood env's root ends
the next control step up to 2.09e-02 m and its joints 1.76e-01 rad from its partner's, its fastest
Link at 3.78 m/s against 1.01. With it: 1.23e-05 m and 2.56e-04 rad, no Blowup.

Marked `sim`: `verify sim` runs it, `verify fast` and CI deselect it. C2 keeps the spec and the
ReferenceMotion out of git, so the test rebuilds the spec from build/intake/ and reads the motion
`verify fast` wrote (`uv run verify fast`), both named by hash.
"""

import sys
from pathlib import Path

import pytest

from rig2sim.verify.motion import MOTION_FILE, read_clip
from rig2sim.verify.process import run_logged
from rig2sim.verify.proxy import built_spec
from rig2sim.verify.simulator import sim_environment

SPEC_HASH = "2adece6e1ac2db86521d0b22ca4478a8aa51efaf8e915d633baa0dcd0ab60149"
SAME_M = 1e-4
"""A pair's roots after the step, with the clearing step: 1.23e-05 m at most, measured."""
SAME_RAD = 5e-3
"""A pair's joints after the step, with the clearing step: 2.56e-04 rad at most, measured."""
APART_M = 1e-3
"""The largest root gap without the clearing step: 2.09e-02 m, measured. Below this, the case no
longer keeps the anchors and shows nothing."""
STOOD_M = 0.2
"""How far the standing root may sink: 0.060 m, measured. More, and the body fell."""


@pytest.mark.sim
def test_a_reset_on_the_ground_leaves_no_friction_anchor_behind(tmp_path: Path) -> None:
    # Isaac Lab is imported only here: `verify fast` and CI collect this file without it.
    from rig2sim.sim.ground_reset import GroundReset

    environment = sim_environment()
    assert environment is not None, "Isaac Sim needs its EULA accepted, as printed above"
    spec = built_spec()
    assert spec is not None, "no PhysicsProxySpec here: run `uv run verify fast` for build/intake/"
    if spec.spec_hash() != SPEC_HASH:
        pytest.fail(
            f"the PhysicsProxySpec is now {spec.spec_hash()[:12]}, not {SPEC_HASH[:12]}. This "
            "case is only shown to keep the friction anchors on SPEC_HASH. Show it again on the "
            "new spec, the gap without the clearing step above APART_M, before updating SPEC_HASH."
        )
    assert MOTION_FILE.exists(), "no ReferenceMotion here: run `uv run verify fast`"
    _, motion_hash = read_clip(MOTION_FILE)
    assert motion_hash == SPEC_HASH, f"the ReferenceMotion drives spec {motion_hash}"
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(spec.model_dump_json(indent=1), encoding="utf-8")
    usd = tmp_path / "proxy.usda"

    def run(module: str, name: str, *arguments: str) -> bool:
        return run_logged(
            [sys.executable, "-m", module, *arguments],
            cwd=tmp_path,
            environment=environment,
            log=tmp_path / f"{name}.log",
        )

    def case(*flags: str) -> GroundReset:
        out = tmp_path / f"ground-reset{''.join(flags)}.json"
        assert run(
            "rig2sim.sim.ground_reset",
            out.stem,
            *("--spec", str(spec_file), "--usd", str(usd), "--out", str(out), *flags),
        )
        found = GroundReset.model_validate_json(out.read_text(encoding="utf-8"))
        assert found.spec_hash == SPEC_HASH
        assert max(pair.stood_drop_m for pair in found.pairs) < STOOD_M, "the body fell"
        return found

    assert run("rig2sim.sim.proxy_usd", "proxy_usd", "--spec", str(spec_file), "--out", str(usd))
    cleared = case()
    assert not any(pair.stood_blowup or pair.waited_blowup for pair in cleared.pairs)
    assert max(pair.root_gap_m for pair in cleared.pairs) < SAME_M
    assert max(pair.joint_gap_rad for pair in cleared.pairs) < SAME_RAD
    kept = case("--no-clearing")
    assert max(pair.root_gap_m for pair in kept.pairs) > APART_M, (
        "without the clearing step the stood env no longer differs from its partner: this case "
        "no longer catches the stale friction anchors"
    )
