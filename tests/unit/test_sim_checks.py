"""What verify sim judges from Isaac Lab's output: the SmokeTest limits, the USD round trip of the
PhysicsProxySpec, and the proportions it compares with the stock humanoid. Synthetic rig only."""

import math
from collections.abc import Callable
from typing import Any

import pytest
from proxy_rigs import body

from rig2sim.core.bone_map import propose_bone_map
from rig2sim.core.comparison import proportions
from rig2sim.core.config import load_config
from rig2sim.core.description import (
    ArticulationDescription,
    DescribedCollider,
    DescribedDof,
    DescribedLink,
    round_trip_differences,
)
from rig2sim.core.proxy import build_proxy
from rig2sim.core.proxy_spec import PhysicsProxySpec, placed
from rig2sim.core.smoke import (
    SmokePhaseResult,
    judge,
    penetration_allowed_m,
    random_action_overshoot_limit_rad,
    random_action_penetration_limit_m,
)
from rig2sim.core.thresholds import (
    PENETRATION_BASE_M,
    PENETRATION_SPEED_FACTOR,
    RANDOM_ACTION_MAX_LINK_SPEED_M_S,
    ZERO_G_MAX_LINK_SPEED_M_S,
)
from rig2sim.verify.repo import CONFIG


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


def result(**changes: Any) -> SmokePhaseResult:
    fields: dict[str, Any] = {
        "phase": "Drop",
        "seed": 1,
        "robot": "PhysicsProxy",
        "spec_hash": "0" * 64,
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
        "deepest_contact": ("right_foot", "ground", 2.0, 40),
        "limit_overshoot_by_dof_rad": {"right_ankle_y": math.radians(1)},
        "link_speed_by_link_m_s": {"right_hand": 12.0},
        "smallest_collider_radius_m": 0.026,
        "max_penetration_m": 0.03,
        "penetration_excess_m": -0.002,
        "worst_contact_depth_m": 0.02,
        "worst_contact_approach_m_s": 2.0,
        "settled_link_speed_m_s": 0.001,
        "contacts": 1000,
        "max_contacts_per_step": 3500,
        "contact_capacity": 15360,
    }
    return SmokePhaseResult(**(fields | changes))


def test_a_phase_result_round_trips_through_its_json() -> None:
    measured = result()
    assert SmokePhaseResult.model_validate_json(measured.model_dump_json()) == measured


def test_a_drop_within_every_limit_passes() -> None:
    assert judge(result()) == []
    assert result().env_steps_per_s == pytest.approx(64 * 500 / 2.5)


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        ({"non_finite": True}, "Blowup"),
        ({"max_link_speed_m_s": 20.0}, "Link speed"),
        ({"max_limit_overshoot_rad": math.radians(3)}, "joint-limit overshoot"),
        ({"penetration_excess_m": 0.001}, "Penetration 20.0 mm at an approach of 2.00 m/s"),
        ({"settled_link_speed_m_s": 0.1}, "settled Link speed"),
        ({"max_contacts_per_step": 15360}, "15360 contacts in one step fill the buffer"),
    ],
)
def test_a_drop_over_one_limit_fails_on_it(change: dict[str, Any], failure: str) -> None:
    failures = judge(result(**change))
    assert len(failures) == 1
    assert failures[0].startswith(failure)


def test_the_penetration_rule_grows_with_approach_speed() -> None:
    """Depth at most 1 cm plus k times approach speed times the physics step."""
    assert penetration_allowed_m(0.0, 1 / 60) == PENETRATION_BASE_M
    assert penetration_allowed_m(6.0, 1 / 60) == pytest.approx(
        0.01 + PENETRATION_SPEED_FACTOR * 0.1
    )


def test_no_contact_deeper_than_the_rules_base_passes_at_any_depth_reported() -> None:
    assert judge(result(penetration_excess_m=None, max_penetration_m=0.009)) == []


def test_random_action_is_judged_by_its_own_limits_not_the_drops() -> None:
    """Moving Links never settle and may break the Drop's speed rule for Penetration: neither
    fails RandomAction, which has a speed limit, a limit per DOF and a depth limit of its own."""
    radius = 0.026
    deepest = random_action_penetration_limit_m(radius)
    moving = result(
        phase="RandomAction",
        settled_link_speed_m_s=5.0,
        max_penetration_m=0.99 * deepest,
        penetration_excess_m=0.25,
        smallest_collider_radius_m=radius,
    )
    assert judge(moving) == []
    too_fast = result(
        phase="RandomAction",
        max_link_speed_m_s=RANDOM_ACTION_MAX_LINK_SPEED_M_S,
        max_penetration_m=0.001,
    )
    assert judge(too_fast) == [
        f"Link speed {RANDOM_ACTION_MAX_LINK_SPEED_M_S:.3g} m/s is not under "
        f"{RANDOM_ACTION_MAX_LINK_SPEED_M_S:g} m/s"
    ]
    over = random_action_overshoot_limit_rad("right_ankle_y")
    past = result(
        phase="RandomAction",
        limit_overshoot_by_dof_rad={"right_ankle_y": over},
        max_penetration_m=0.001,
    )
    assert judge(past)[0].startswith("right_ankle_y limit overshoot")
    at_the_radius = result(phase="RandomAction", max_penetration_m=radius)
    assert judge(at_the_radius)[0].startswith("Penetration")
    assert deepest <= radius


def test_the_measured_phases_are_never_judged() -> None:
    assert judge(result(phase="LimpDrop", non_finite=True, max_link_speed_m_s=1e12)) == []
    assert judge(result(phase="RandomActionFullRange", max_penetration_m=0.5)) == []


def test_zero_g_hold_has_its_own_tighter_limits() -> None:
    hold = result(phase="ZeroGHold", max_link_speed_m_s=ZERO_G_MAX_LINK_SPEED_M_S)
    assert judge(hold) == [
        "Link speed 0.05 m/s is not under 0.05 m/s",
        "joint drift 28.6 deg is not under 0.5 deg",
    ]


def test_proportions_of_the_synthetic_proxy() -> None:
    proxy = spec()
    measured = proportions(described(proxy))
    assert measured.total_mass_kg == pytest.approx(sum(link.mass for link in proxy.links))
    assert 1.4 < measured.height_m < 1.7
    assert 0.4 < measured.com_height_over_height < 0.7
    assert measured.effort_over_mgl == {"hip": None, "knee": None, "ankle": None}
