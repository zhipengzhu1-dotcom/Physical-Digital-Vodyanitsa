"""What verify sim judges from Isaac Lab's output: the SmokeTest limits and regression gate, the
USD round trip of the PhysicsProxySpec, and the proportions it compares with the stock humanoid.
Synthetic rig only."""

import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from proxy_rigs import body
from pydantic import ValidationError

from rig2sim.core.bone_map import CanonicalJoint, propose_bone_map
from rig2sim.core.comparison import proportions
from rig2sim.core.config import load_config
from rig2sim.core.description import (
    ArticulationDescription,
    DescribedCollider,
    DescribedDof,
    DescribedLink,
    round_trip_differences,
)
from rig2sim.core.perf import RecordedStack
from rig2sim.core.proxy import build_proxy
from rig2sim.core.proxy_spec import PhysicsProxySpec, placed
from rig2sim.core.smoke import SmokePhaseResult, smoke_code_hash
from rig2sim.core.smoke_gate import (
    GATED_METRICS,
    BaselineSeed,
    GatedMetric,
    PhaseBaseline,
    SmokeBaseline,
    StockSmokeRecord,
    absolute_failures,
    append_record,
    find_baseline,
    judge,
    load_baselines,
    load_stock_records,
    settings_of,
    stock_result,
)
from rig2sim.core.stack import load_stack_pin
from rig2sim.core.thresholds import (
    RANDOM_ACTION_MAX_LINK_SPEED_M_S,
    SMOKE_BASELINE_OVERSHOOT_FLOOR_RAD,
    SMOKE_BASELINE_PENETRATION_FLOOR,
    ZERO_G_MAX_LINK_SPEED_M_S,
)
from rig2sim.verify.repo import CONFIG, STACK_TOML


def spec() -> PhysicsProxySpec:
    rig, vertices = body()
    return build_proxy(rig, propose_bone_map(rig), vertices, load_config(CONFIG).proxy)[0]


def described(proxy: PhysicsProxySpec, **changes: Any) -> ArticulationDescription:
    """What a loader that changes nothing would report for the spec."""
    fields: dict[str, Any] = {
        "source": "synthetic",
        "root_link": proxy.articulation_root,
        "self_collisions": proxy.self_collisions,
        "solver_position_iterations": proxy.solver_position_iterations,
        "links": tuple(
            DescribedLink(
                name=link.name,
                mass=link.mass,
                inertia=tuple(value for row in link.inertia.matrix() for value in row),
                origin=link.origin,
                center_of_mass=link.center_of_mass,
            )
            for link in proxy.links
        ),
        "dofs": tuple(
            DescribedDof(
                name=dof.name,
                lower=dof.lower,
                upper=dof.upper,
                stiffness=dof.stiffness,
                damping=dof.damping,
                armature=dof.armature,
                effort_limit=dof.effort_limit,
                rest=dof.rest,
            )
            for link in proxy.links
            if link.joint
            for dof in link.joint.dofs
        ),
        "colliders": tuple(
            DescribedCollider(
                link=link.name, collider=placed(link), contact_offset_m=proxy.contact_offset_m
            )
            for link in proxy.links
        ),
    }
    return ArticulationDescription(**(fields | changes))


def test_an_unchanged_round_trip_has_no_differences() -> None:
    proxy = spec()
    assert round_trip_differences(proxy, described(proxy)) == []


def changed_link(loaded: ArticulationDescription, name: str, **update: Any) -> dict[str, Any]:
    return {
        "links": tuple(
            link.model_copy(update=update) if link.name == name else link for link in loaded.links
        )
    }


def changed_dof(loaded: ArticulationDescription, name: str, **update: Any) -> dict[str, Any]:
    return {
        "dofs": tuple(
            dof.model_copy(update=update) if dof.name == name else dof for dof in loaded.dofs
        )
    }


def changed_collider(loaded: ArticulationDescription, name: str, **update: Any) -> dict[str, Any]:
    entries: list[DescribedCollider] = []
    for entry in loaded.colliders:
        if entry.link == name:
            collider = entry.collider.model_copy(update=update.pop("shape", {}))
            entry = entry.model_copy(update={"collider": collider, **update})
        entries.append(entry)
    return {"colliders": tuple(entries)}


def link_of(loaded: ArticulationDescription, name: str) -> DescribedLink:
    return next(link for link in loaded.links if link.name == name)


Change = Callable[[ArticulationDescription], dict[str, Any]]
CHANGES: list[tuple[str, Change, str]] = [
    ("root", lambda d: {"root_link": "pelvis"}, "articulation root: spec torso, Isaac Lab pelvis"),
    ("self-collisions", lambda d: {"self_collisions": False}, "self-collisions: spec True"),
    ("iterations", lambda d: {"solver_position_iterations": 4}, "solver position iterations"),
    ("mass", lambda d: changed_link(d, "head", mass=link_of(d, "head").mass * 1.01), "head mass"),
    (
        "inertia",
        lambda d: changed_link(d, "head", inertia=(1.0, *link_of(d, "head").inertia[1:])),
        "head inertia [0][0]",
    ),
    (
        "centre of mass",
        lambda d: changed_link(d, "head", center_of_mass=(0.0, 0.0, 9.0)),
        "head centre of mass z",
    ),
    (
        "Link origin",
        lambda d: changed_link(d, "left_shin", origin=(0.0, 0.0, 0.0)),
        "left_shin origin",
    ),
    ("missing DOF", lambda d: {"dofs": d.dofs[1:]}, ": not in Isaac Lab"),
    ("lower limit", lambda d: changed_dof(d, "left_knee", lower=-0.5), "left_knee lower limit"),
    ("upper limit", lambda d: changed_dof(d, "left_knee", upper=0.5), "left_knee upper limit"),
    ("stiffness", lambda d: changed_dof(d, "neck_x", stiffness=1.0), "neck_x stiffness"),
    ("damping", lambda d: changed_dof(d, "neck_x", damping=1.0), "neck_x damping"),
    ("armature", lambda d: changed_dof(d, "neck_x", armature=1.0), "neck_x armature"),
    ("effort limit", lambda d: changed_dof(d, "neck_x", effort_limit=100.0), "neck_x effort"),
    ("rest", lambda d: changed_dof(d, "left_shoulder_x", rest=0.0), "left_shoulder_x rest"),
    (
        "Collider radius",
        lambda d: changed_collider(d, "head", shape={"radius": 0.2}),
        "head Collider radius",
    ),
    (
        "Collider position",
        lambda d: changed_collider(d, "torso", shape={"center": (0.0, 0.0, 0.0)}),
        "torso Collider center",
    ),
    (
        "contact offset",
        lambda d: changed_collider(d, "pelvis", contact_offset_m=None),
        "pelvis Collider: no contact offset",
    ),
    (
        "missing Collider",
        lambda d: {"colliders": tuple(c for c in d.colliders if c.link != "head")},
        "head: no Collider",
    ),
]


@pytest.mark.parametrize(
    ("change", "expected"), [(c, e) for _, c, e in CHANGES], ids=[n for n, _, _ in CHANGES]
)
def test_each_kind_of_change_on_the_way_in_is_found(change: Change, expected: str) -> None:
    proxy = spec()
    loaded = described(proxy)
    differences = round_trip_differences(proxy, loaded.model_copy(update=change(loaded)))
    assert any(expected in difference for difference in differences), differences


SPEC_HASH = "0" * 64
CODE_HASH = "c" * 64
STOCK_SPEC_HASH = "5" * 64
PIN = RecordedStack.of(load_stack_pin(STACK_TOML))
OTHER_PIN = PIN.model_copy(
    update={"nvidia_driver": PIN.nvidia_driver.model_copy(update={"version": "1.0"})}
)


def result(**changes: Any) -> SmokePhaseResult:
    fields: dict[str, Any] = {
        "phase": "Drop",
        "seed": 1,
        "robot": "PhysicsProxy",
        "spec_hash": SPEC_HASH,
        "code_hash": CODE_HASH,
        "envs": 64,
        "steps": 500,
        "dt_s": 1 / 60,
        "solver_position_iterations": 16,
        "contact_offsets_m": (0.05, 0.05),
        "physics_wall_s": 2.5,
        "non_finite": False,
        "max_link_speed_m_s": 12.0,
        "max_joint_drift_rad": 0.5,
        "max_limit_overshoot_rad": math.radians(1),
        "rotation_vector_flips": 0,
        "limit_overshoot_by_dof_rad": {"right_ankle_y": math.radians(1)},
        "link_speed_by_link_m_s": {"right_hand": 12.0},
        "thickness_by_link_m": {"right_hand": 0.048, "right_foot": 0.06},
        "max_penetration_m": 0.03,
        "deepest_contact": ("right_foot", "ground", 2.0, 40),
        "max_thickness_share": 0.25,
        "thickness_contact": ("right_foot", "ground", 0.015, 40),
        "settled_link_speed_m_s": 0.001,
        "contacts": 1000,
        "max_contacts_per_step": 3500,
        "contact_capacity": 15360,
    }
    return SmokePhaseResult(**(fields | changes))


def stock(**changes: Any) -> SmokePhaseResult:
    """The stock body on the same test."""
    return result(**({"robot": "stock body", "spec_hash": None} | changes))


BASELINE_SEEDS = (1, 2, 3, 4, 5)
BASELINE_SHARES = (32 / 128, 40 / 128, 36 / 128, 34 / 128, 35 / 128)
"""Penetration as a share of the thinner Collider's thickness, in binary fractions so the sums
below are exact: worst 40/128, spread 8/128, limit 40/128 + 2 * 8/128 = 56/128, 0.4375. Twice the
spread is over the floor."""
BASELINE_OVERSHOOTS_RAD = (1 / 64, 2 / 64, 3 / 64, 1.5 / 64, 2.5 / 64)
"""Worst 3/64, spread 2/64, limit 3/64 + 2 * 2/64 = 7/64 rad."""
SHARE_LIMIT = 56 / 128
OVERSHOOT_LIMIT_RAD = 7 / 64


def baseline_results(phase: str = "Drop", **changes: Any) -> list[SmokePhaseResult]:
    return [
        result(
            **(
                {
                    "phase": phase,
                    "seed": seed,
                    "max_thickness_share": share,
                    "max_limit_overshoot_rad": overshoot,
                }
                | changes
            )
        )
        for seed, share, overshoot in zip(
            BASELINE_SEEDS, BASELINE_SHARES, BASELINE_OVERSHOOTS_RAD, strict=True
        )
    ]


def smoke_baseline(reason: str = "her numbers at a12c55a", **changes: Any) -> SmokeBaseline:
    return SmokeBaseline.of(
        [*baseline_results("Drop", **changes), *baseline_results("RandomAction", **changes)],
        PIN,
        reason,
    )


def phase_baseline(
    phase: str = "Drop",
    shares: tuple[float, ...] = BASELINE_SHARES,
    overshoots: tuple[float, ...] = BASELINE_OVERSHOOTS_RAD,
) -> PhaseBaseline:
    return PhaseBaseline(
        settings=settings_of(result(phase=phase)),
        seeds=tuple(
            BaselineSeed(seed=seed, max_thickness_share=share, max_limit_overshoot_rad=over)
            for seed, share, over in zip(BASELINE_SEEDS, shares, overshoots, strict=True)
        ),
    )


def metric(name: str) -> GatedMetric:
    return next(each for each in GATED_METRICS if each.name == name)


def test_a_phase_result_round_trips_through_its_json() -> None:
    measured = result()
    assert SmokePhaseResult.model_validate_json(measured.model_dump_json()) == measured


def test_a_drop_within_every_limit_passes() -> None:
    assert judge(result(), phase_baseline()) == []
    assert result().env_steps_per_s == pytest.approx(64 * 500 / 2.5)


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        ({"non_finite": True}, "Blowup"),
        ({"max_link_speed_m_s": 20.0}, "Link speed"),
        (
            {"max_thickness_share": 1.01, "thickness_contact": ("right_hand", "head", 0.05, 9)},
            "pass-through: right_hand and head 50.0 mm deep at step 9, 1.01 times",
        ),
        ({"settled_link_speed_m_s": 0.1}, "settled Link speed"),
        ({"max_contacts_per_step": 15360}, "15360 contacts in one step fill the buffer"),
    ],
)
def test_a_drop_over_one_absolute_limit_fails_on_it(change: dict[str, Any], failure: str) -> None:
    failures = absolute_failures(result(**change))
    assert len(failures) == 1, failures
    assert failures[0].startswith(failure)


def test_the_baseline_limit_is_the_worst_plus_twice_the_spread() -> None:
    baseline = phase_baseline()
    assert baseline.limit(metric("Penetration")) == (40 / 128, 8 / 128, 16 / 128, SHARE_LIMIT)
    assert baseline.limit(metric("limit overshoot")) == (
        3 / 64,
        2 / 64,
        4 / 64,
        OVERSHOOT_LIMIT_RAD,
    )


def test_seeds_that_agree_get_the_floor_as_their_tolerance() -> None:
    agreeing = phase_baseline(shares=(0.5,) * 5, overshoots=(0.01,) * 5)
    share = agreeing.limit(metric("Penetration"))
    overshoot = agreeing.limit(metric("limit overshoot"))
    assert share == (
        0.5,
        0.0,
        SMOKE_BASELINE_PENETRATION_FLOOR,
        0.5 + SMOKE_BASELINE_PENETRATION_FLOOR,
    )
    assert overshoot.limit == 0.01 + SMOKE_BASELINE_OVERSHOOT_FLOOR_RAD
    assert judge(result(max_thickness_share=0.5, max_limit_overshoot_rad=0.01), agreeing) == []
    failures = judge(result(max_thickness_share=0.56, max_limit_overshoot_rad=0.01), agreeing)
    assert failures == [
        "Penetration 0.56 of a thickness is over the baseline limit 0.55 of a thickness: worst 0.5 "
        "of a thickness plus the larger of 2 times the spread 0 of a thickness and the floor 0.05 "
        "of a thickness, seeds 1, 2, 3, 4, 5"
    ]


@pytest.mark.parametrize("phase", ["Drop", "RandomAction"])
def test_penetration_and_overshoot_may_reach_the_baseline_limit(phase: str) -> None:
    at_the_limit = result(
        phase=phase,
        max_thickness_share=SHARE_LIMIT,
        max_limit_overshoot_rad=OVERSHOOT_LIMIT_RAD,
    )
    assert judge(at_the_limit, phase_baseline(phase)) == []


@pytest.mark.parametrize(
    ("change", "failure", "parts"),
    [
        (
            {"max_thickness_share": SHARE_LIMIT + 1e-6},
            "Penetration 0.4375 of a thickness is over the baseline limit 0.4375 of a thickness",
            ("worst 0.3125 of", "spread 0.0625 of"),
        ),
        (
            {"max_limit_overshoot_rad": OVERSHOOT_LIMIT_RAD + 1e-6},
            "limit overshoot 6.267 deg is over the baseline limit 6.267 deg",
            ("worst 2.686 deg", "spread 1.79 deg"),
        ),
    ],
)
@pytest.mark.parametrize("phase", ["Drop", "RandomAction"])
def test_just_over_the_baseline_limit_fails_on_that_metric(
    phase: str, change: dict[str, Any], failure: str, parts: tuple[str, ...]
) -> None:
    failures = judge(result(phase=phase, **change), phase_baseline(phase))
    assert len(failures) == 1, failures
    assert failures[0].startswith(failure)
    for part in (*parts, "seeds 1, 2, 3, 4, 5"):
        assert part in failures[0]


@pytest.mark.parametrize("phase", ["Drop", "RandomAction"])
def test_no_baseline_fails_and_names_the_command_that_builds_one(phase: str) -> None:
    failures = judge(result(phase=phase, spec_hash="ab" * 32, code_hash="cd" * 32))
    assert failures == [
        f"no regression baseline for PhysicsProxySpec {'ab' * 6} and SmokeTest code "
        f"{'cd' * 6} on this {phase} test: build one with `uv run verify sim --baseline REASON`"
    ]


def test_a_baseline_for_another_test_is_not_judged_against() -> None:
    with pytest.raises(ValueError, match="another test"):
        judge(result(envs=4096), phase_baseline())


def test_a_baseline_needs_five_distinct_seeds_and_a_reason() -> None:
    four = [*baseline_results("Drop")[:4], *baseline_results("RandomAction")[:4]]
    with pytest.raises(ValidationError, match="4 seeds"):
        SmokeBaseline.of(four, PIN, "too few")
    repeated = [r.model_copy(update={"seed": 1}) if r.seed == 5 else r for r in four * 2]
    with pytest.raises(ValidationError, match="repeat"):
        SmokeBaseline.of(repeated, PIN, "a seed twice")
    with pytest.raises(ValidationError, match="reason"):
        smoke_baseline(reason=" ")


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"spec_hash": "1" * 64}, "one PhysicsProxySpec"),
        ({"spec_hash": None}, "one PhysicsProxySpec"),
        ({"code_hash": "d" * 64}, "one SmokeTest code"),
        ({"envs": 4096}, "same settings"),
    ],
)
def test_a_baseline_is_built_from_one_spec_one_code_and_one_test(
    change: dict[str, Any], refusal: str
) -> None:
    results = [*baseline_results("Drop"), *baseline_results("RandomAction")]
    results[1] = results[1].model_copy(update=change)
    with pytest.raises(ValueError, match=refusal):
        SmokeBaseline.of(results, PIN, "mixed")


def test_a_baseline_line_holds_the_gated_values_per_seed_and_no_geometry(tmp_path: Path) -> None:
    path = tmp_path / "smoke-baseline.jsonl"
    baseline = smoke_baseline()
    append_record(path, baseline)
    assert load_baselines(path) == [baseline]
    line = path.read_text(encoding="utf-8")
    assert "right_foot" not in line
    assert "thickness_by_link" not in line
    stored = json.loads(line)
    assert set(stored) == {"spec_hash", "code_hash", "stack", "reason", "phases"}
    for phase in stored["phases"]:
        for seed in phase["seeds"]:
            assert set(seed) == {"seed", "max_thickness_share", "max_limit_overshoot_rad"}


def test_a_baseline_is_found_by_spec_code_stack_and_settings_not_seed() -> None:
    baselines = [smoke_baseline()]
    found = find_baseline(baselines, PIN, result(seed=42))
    assert found is not None
    assert found.settings.phase == "Drop"
    float32_offsets = result(contact_offsets_m=(0.05000000074505806, 0.05000000074505806))
    assert find_baseline(baselines, PIN, float32_offsets) == found
    assert find_baseline(baselines, OTHER_PIN, result()) is None
    for other in (
        {"spec_hash": "1" * 64},
        {"code_hash": "d" * 64},
        {"envs": 4096},
        {"steps": 250},
        {"dt_s": 1 / 120},
        {"solver_position_iterations": 8},
        {"contact_offsets_m": (0.1, 0.1)},
        {"phase": "ZeroGHold"},
    ):
        assert find_baseline(baselines, PIN, result(**other)) is None, other


def test_a_later_baseline_supersedes_an_earlier_one() -> None:
    first = smoke_baseline(reason="first")
    later_results = [
        r.model_copy(update={"seed": r.seed + 5})
        for r in [*baseline_results("Drop"), *baseline_results("RandomAction")]
    ]
    later = SmokeBaseline.of(later_results, PIN, "later")
    elsewhere = smoke_baseline(reason="another spec", spec_hash="1" * 64)
    found = find_baseline([first, later, elsewhere], PIN, result())
    assert found is not None
    assert [seed.seed for seed in found.seeds] == [6, 7, 8, 9, 10]


def test_random_action_has_its_own_speed_cap_and_no_settling() -> None:
    baseline = phase_baseline("RandomAction")
    moving = result(phase="RandomAction", settled_link_speed_m_s=5.0)
    assert judge(moving, baseline) == []
    too_fast = result(phase="RandomAction", max_link_speed_m_s=RANDOM_ACTION_MAX_LINK_SPEED_M_S)
    assert judge(too_fast, baseline) == [
        f"Link speed {RANDOM_ACTION_MAX_LINK_SPEED_M_S:.3g} m/s is not under "
        f"{RANDOM_ACTION_MAX_LINK_SPEED_M_S:g} m/s"
    ]


def test_a_collider_as_deep_as_its_full_thickness_has_not_passed_through() -> None:
    assert absolute_failures(result(max_thickness_share=1.0)) == []


def test_the_measured_phases_are_never_judged() -> None:
    assert judge(result(phase="LimpDrop", non_finite=True, max_link_speed_m_s=1e12)) == []
    assert judge(result(phase="RandomActionFullRange", max_penetration_m=0.5)) == []


def test_zero_g_hold_has_its_own_tighter_limits_and_no_baseline() -> None:
    hold = result(phase="ZeroGHold", max_link_speed_m_s=ZERO_G_MAX_LINK_SPEED_M_S)
    assert judge(hold) == [
        "Link speed 0.05 m/s is not under 0.05 m/s",
        "joint drift 28.6 deg is not under 0.5 deg",
    ]


def test_the_stock_result_is_found_by_stack_stock_spec_code_and_test(tmp_path: Path) -> None:
    path = tmp_path / "stock-smoke.jsonl"
    append_record(
        path, StockSmokeRecord(stack=PIN, stock_spec_hash=STOCK_SPEC_HASH, result=stock())
    )
    records = load_stock_records(path)
    assert stock_result(records, PIN, STOCK_SPEC_HASH, result()) == stock()
    assert stock_result(records, OTHER_PIN, STOCK_SPEC_HASH, result()) is None
    assert stock_result(records, PIN, "6" * 64, result()) is None
    for other in (
        {"code_hash": "d" * 64},
        {"seed": 2},
        {"phase": "RandomAction"},
        {"envs": 4096},
        {"solver_position_iterations": 8},
        {"contact_offsets_m": (0.1, 0.1)},
    ):
        assert stock_result(records, PIN, STOCK_SPEC_HASH, result(**other)) is None, other


def test_the_smoke_test_code_hash_covers_both_files_and_their_paths(tmp_path: Path) -> None:
    core = tmp_path / "src" / "rig2sim" / "core" / "smoke.py"
    sim = tmp_path / "src" / "rig2sim" / "sim" / "smoke.py"
    for file, text in ((core, b"phases\n"), (sim, b"measure\n")):
        file.parent.mkdir(parents=True)
        file.write_bytes(text)
    expected = hashlib.sha256(
        b"src/rig2sim/core/smoke.py" + b"phases\n" + b"src/rig2sim/sim/smoke.py" + b"measure\n"
    ).hexdigest()
    assert smoke_code_hash(core, sim) == expected
    sim.write_bytes(b"measure differently\n")
    assert smoke_code_hash(core, sim) != expected
    with pytest.raises(ValueError, match=r"is not src/rig2sim/core/smoke.py"):
        smoke_code_hash(sim, core)


def test_the_stock_spec_hash_survives_the_describe_file(tmp_path: Path) -> None:
    loaded = described(spec())
    file = tmp_path / "stock.json"
    file.write_text(loaded.model_dump_json(indent=1), encoding="utf-8")
    read_back = ArticulationDescription.model_validate_json(file.read_text(encoding="utf-8"))
    assert read_back.description_hash() == loaded.description_hash()
    changed = loaded.model_copy(update=changed_dof(loaded, "neck_x", stiffness=1.0))
    assert changed.description_hash() != loaded.description_hash()


def test_proportions_of_the_synthetic_proxy() -> None:
    proxy = spec()
    measured = proportions(described(proxy))
    assert measured.total_mass_kg == pytest.approx(sum(link.mass for link in proxy.links))
    assert 1.4 < measured.height_m < 1.7
    assert 0.4 < measured.com_height_over_height < 0.7
    stock_humanoid = load_config(CONFIG).proxy.stock
    gravity = 9.81
    for group in ("hip", "knee", "ankle"):
        gear = load_config(CONFIG).proxy.joints[CanonicalJoint(f"left_{group}")].gear
        assert measured.effort_over_mgl[group] == pytest.approx(
            gear / (stock_humanoid.total_mass_kg * gravity * stock_humanoid.leg_length_m),
            rel=1e-3,
        )


def test_an_effort_limit_rounded_to_float32_arrives_unchanged() -> None:
    """PhysX holds effort limits in float32; the round trip compares them within its tolerance,
    as every other number. An exact comparison failed all 28 DOFs once the spec had limits."""
    proxy = spec()
    loaded = described(proxy)
    rounded = loaded.model_copy(
        update={
            "dofs": tuple(
                dof.model_copy(update={"effort_limit": float(np.float32(dof.effort_limit))})
                for dof in loaded.dofs
            )
        }
    )
    assert round_trip_differences(proxy, rounded) == []
    unlimited = loaded.model_copy(
        update={
            "dofs": (loaded.dofs[0].model_copy(update={"effort_limit": None}), *loaded.dofs[1:])
        }
    )
    assert any("effort limit" in line for line in round_trip_differences(proxy, unlimited))
