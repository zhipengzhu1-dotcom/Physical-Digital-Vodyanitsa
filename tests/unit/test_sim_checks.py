"""What verify sim judges from Isaac Lab's output: the SmokeTest limits, the USD round trip of the
PhysicsProxySpec, and the proportions it compares with the stock humanoid. Synthetic rig only."""

import math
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
from rig2sim.core.smoke import SmokePhaseResult, judge
from rig2sim.core.thresholds import (
    DROP_MAX_IMPACT_PENETRATION_M,
    MAX_PENETRATION_M,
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


def test_every_kind_of_change_on_the_way_in_is_found() -> None:
    proxy = spec()
    loaded = described(proxy)
    links = list(loaded.links)
    links[3] = links[3].model_copy(update={"mass": links[3].mass * 1.01})
    dofs = [dof for dof in loaded.dofs if dof.name != "abdomen_y"]
    dofs[0] = dofs[0].model_copy(update={"stiffness": dofs[0].stiffness * 57.3})
    colliders = list(loaded.colliders)
    colliders[0] = colliders[0].model_copy(update={"contact_offset_m": None})
    changed = loaded.model_copy(
        update={
            "self_collisions": False,
            "solver_position_iterations": 4,
            "links": tuple(links),
            "dofs": tuple(dofs),
            "colliders": tuple(colliders),
        }
    )
    found = "\n".join(round_trip_differences(proxy, changed))
    for expected in (
        "self-collisions: spec True",
        "solver position iterations: spec 16, Isaac Lab 4",
        f"{links[3].name} mass",
        "abdomen_x stiffness",
        "abdomen_y: not in Isaac Lab",
        "pelvis Collider: no contact offset",
    ):
        assert expected in found


def result(**changes: Any) -> SmokePhaseResult:
    fields: dict[str, Any] = {
        "phase": "Drop",
        "seed": 1,
        "spec_hash": "0" * 64,
        "envs": 64,
        "steps": 500,
        "dt_s": 1 / 60,
        "non_finite": False,
        "max_link_speed_m_s": 12.0,
        "max_joint_drift_rad": 0.5,
        "max_limit_overshoot_rad": math.radians(1),
        "max_penetration_m": 0.03,
        "settled_penetration_m": 0.0,
        "settled_link_speed_m_s": 0.001,
        "contacts": 1000,
    }
    return SmokePhaseResult(**(fields | changes))


def test_a_drop_within_every_limit_passes() -> None:
    assert judge(result()) == []


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        ({"non_finite": True}, "Blowup"),
        ({"max_link_speed_m_s": 20.0}, "Link speed"),
        ({"max_limit_overshoot_rad": math.radians(3)}, "joint-limit overshoot"),
        ({"max_penetration_m": DROP_MAX_IMPACT_PENETRATION_M + 0.001}, "Penetration"),
        ({"settled_penetration_m": MAX_PENETRATION_M + 0.001}, "Penetration at rest"),
        ({"settled_link_speed_m_s": 0.1}, "settled Link speed"),
    ],
)
def test_a_drop_over_one_limit_fails_on_it(change: dict[str, Any], failure: str) -> None:
    failures = judge(result(**change))
    assert len(failures) == 1
    assert failures[0].startswith(failure)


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
