"""C6: the action mapping of the task this repo owns (sim/action_mapping.py pd_targets), on the
stock body's DOFs and limits (config/vodyanitsa.toml). Requirement (CONTRACT.md M3.5, user,
2026-11-30): actions are clipped to [-1, 1], an action of 0 targets the middle of a DOF's range and
each unit of action spans the whole range, and each 3-DOF joint's target rotation vector is
shortened to at most 175 deg, short of the 180 deg flip of PhysX's rotation vector. Past the flip
a target turned a shoulder's PD error around and spun the arm (tests/regressions/
test_shoulder_spin.py replays that on the GPU).

Offline, no Isaac Sim. torch comes with the sim dependency group, which CI never installs, so
there it skips.
"""

import itertools
import math

import pytest

pytest.importorskip("torch", reason="torch comes with the sim dependency group, not installed here")

import torch

from rig2sim.core.config import load_config
from rig2sim.core.proxy import dof_names
from rig2sim.core.units import radians_from_usd
from rig2sim.sim.action_mapping import pd_targets, rotation_vector_triplets
from rig2sim.verify.repo import CONFIG

CAP_RAD = math.radians(175)
STOCK_DOFS = 28
FAR_PAST_ONE = (1.5, 3.0, 1e6)


def stock_body() -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """The stock body's DOF names and lower and upper limits, as published."""
    names: list[str] = []
    lower: list[float] = []
    upper: list[float] = []
    for joint, settings in load_config(CONFIG).proxy.joints.items():
        names += dof_names(joint, len(settings.lower_deg))
        lower += [radians_from_usd(value) for value in settings.lower_deg]
        upper += [radians_from_usd(value) for value in settings.upper_deg]
    return names, torch.tensor(lower, dtype=torch.float64), torch.tensor(upper, dtype=torch.float64)


NAMES, LOWER, UPPER = stock_body()
TRIPLETS = rotation_vector_triplets(NAMES)
ONE_DOF = [index for index in range(len(NAMES)) if all(index not in row for row in TRIPLETS)]


def actions() -> torch.Tensor:
    """Every corner of [-1, 1] on every 3-DOF joint at once, every DOF at -1, 0 and 1 and far
    past them, and random actions, most of them past 1 somewhere."""
    corners = [
        [
            corner["xyz".index(name[-1])] if name[-2:] in ("_x", "_y", "_z") else corner[0]
            for name in NAMES
        ]
        for corner in itertools.product((-1.0, 1.0), repeat=3)
    ]
    uniform = [[value] * len(NAMES) for value in (-1.0, 0.0, 1.0)]
    far = [[sign * value] * len(NAMES) for value in FAR_PAST_ONE for sign in (-1, 1)]
    generator = torch.Generator().manual_seed(0)
    random = 2 * torch.randn(4096, len(NAMES), generator=generator, dtype=torch.float64)
    listed = torch.tensor(corners + uniform + far, dtype=torch.float64)
    return torch.cat([listed, random])


def unshortened(action: torch.Tensor) -> torch.Tensor:
    """The requirement before the 175 deg cap: clipped, 0 the middle, a unit the whole range."""
    return 0.5 * (UPPER + LOWER) + (UPPER - LOWER) * action.clamp(-1, 1)


def lengths(vectors: torch.Tensor) -> torch.Tensor:
    """The length of each rotation vector along the last axis."""
    return (vectors * vectors).sum(dim=-1).sqrt()


def targets(action: torch.Tensor) -> torch.Tensor:
    return pd_targets(action, LOWER, UPPER, torch.tensor(TRIPLETS))


def test_the_stock_body_has_28_dofs_in_eight_3_dof_joints_and_four_hinges() -> None:
    assert len(NAMES) == STOCK_DOFS
    assert len(TRIPLETS) == 8
    assert sorted(NAMES[index] for index in ONE_DOF) == [
        "left_elbow",
        "left_knee",
        "right_elbow",
        "right_knee",
    ]


def test_no_3_dof_target_rotation_vector_is_longer_than_175_deg() -> None:
    vectors = targets(actions())[:, TRIPLETS]
    longest = float(lengths(vectors).max())
    assert longest <= CAP_RAD * (1 + 1e-12), f"{math.degrees(longest):.2f} deg"


def test_a_vector_over_the_cap_keeps_its_direction_and_comes_back_at_175_deg() -> None:
    action = actions()
    before = unshortened(action)[:, TRIPLETS]
    after = targets(action)[:, TRIPLETS]
    over = lengths(before) > CAP_RAD
    shoulders = [row for row, dofs in enumerate(TRIPLETS) if "shoulder" in NAMES[dofs[0]]]
    assert all(bool(over[:, row].any()) for row in shoulders), "no shoulder target over the cap"
    long, capped = before[over], after[over]
    assert torch.allclose(lengths(capped), torch.full_like(capped[:, 0], CAP_RAD), rtol=1e-12)
    direction = long / lengths(long).unsqueeze(-1)
    assert torch.allclose(capped / CAP_RAD, direction, rtol=0, atol=1e-12)


def test_actions_past_one_give_the_targets_of_one() -> None:
    action = actions()
    assert torch.equal(targets(action), targets(action.clamp(-1, 1)))
    for value in FAR_PAST_ONE:
        for sign in (-1, 1):
            past = torch.full((1, len(NAMES)), sign * value, dtype=torch.float64)
            assert torch.equal(targets(past), targets(past.clamp(-1, 1)))


def test_action_zero_targets_the_middle_of_each_range() -> None:
    middle = targets(torch.zeros(1, len(NAMES), dtype=torch.float64))[0]
    assert torch.allclose(middle, (LOWER + UPPER) / 2, rtol=0, atol=1e-12)


def test_a_one_dof_joint_is_never_shortened() -> None:
    action = actions()
    assert torch.allclose(
        targets(action)[:, ONE_DOF], unshortened(action)[:, ONE_DOF], rtol=0, atol=1e-12
    )
    elbow = NAMES.index("right_elbow")
    at_minus_one = targets(torch.full((1, len(NAMES)), -1.0, dtype=torch.float64))[0, elbow]
    assert math.degrees(float(at_minus_one)) == pytest.approx(-80 - 160)
