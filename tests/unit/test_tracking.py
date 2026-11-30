"""The tracking task's reference and reward (sim/tracking.py, CONTRACT.md D1). Requirement (user,
2026-11-30): the reward is per-frame agreement with the ReferenceMotion on joint rotations, joint
velocities, hand and foot positions relative to the root, and root pose.

Offline, no Isaac Sim. torch comes with the sim dependency group here, and CI installs CPU torch.
"""

import math

import pytest
import torch

from rig2sim.sim.tracking import Frame, ReferenceTable, agreement, blown_up

DOFS = 28


def standing(envs: int = 1) -> Frame:
    """A body at rest, 1 m up, facing +x, hands and feet around it."""
    keys = torch.tensor([[0.2, -0.3, 1.0], [0.2, 0.3, 1.0], [0.0, -0.1, 0.0], [0.0, 0.1, 0.0]])
    return Frame(
        dof_positions=torch.zeros(envs, DOFS),
        dof_velocities=torch.zeros(envs, DOFS),
        root_position=torch.tensor([[0.0, 0.0, 1.0]]).repeat(envs, 1),
        root_rotation=torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(envs, 1),
        root_linear_velocity=torch.zeros(envs, 3),
        root_angular_velocity=torch.zeros(envs, 3),
        key_positions=keys.repeat(envs, 1, 1),
    )


def yaw(angle: float) -> torch.Tensor:
    return torch.tensor([[0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]])


def test_a_body_in_the_reference_state_agrees_fully() -> None:
    found = agreement(standing(), standing())

    assert found.reward.item() == pytest.approx(1.0)
    assert found.joint_error_rad.item() == 0.0
    assert found.root_drift_m.item() == 0.0


def test_each_disagreement_lowers_its_own_agreement_and_the_reward() -> None:
    reference = standing()
    bent = reference._replace(dof_positions=torch.full((1, DOFS), 0.1))
    spinning = reference._replace(dof_velocities=torch.full((1, DOFS), 1.0))
    reaching = reference._replace(
        key_positions=reference.key_positions + torch.tensor([0.1, 0.0, 0.0])
    )
    shifted = reference._replace(root_position=torch.tensor([[0.2, 0.0, 1.0]]))

    for body, lowered in ((bent, "pose"), (spinning, "velocity"), (reaching, "key")):
        found = agreement(body, reference)
        for name in ("pose", "velocity", "key", "root"):
            value = getattr(found, name).item()
            assert (value < 0.99) == (name == lowered), (lowered, name, value)
        assert found.reward.item() < 0.99
    found = agreement(shifted, reference)
    assert found.pose.item() == pytest.approx(1.0)
    assert found.root.item() < 0.99
    assert found.root_drift_m.item() == pytest.approx(0.2)
    assert agreement(bent, reference).joint_error_rad.item() == pytest.approx(0.1)


def test_hands_and_feet_count_relative_to_the_root() -> None:
    """A body moved and turned as a whole keeps its hands and feet where its root has them: only
    the root pose disagrees."""
    reference = standing()
    turn, offset = yaw(math.pi / 2), torch.tensor([0.5, -0.2, 0.0])
    relative = reference.key_positions - reference.root_position.unsqueeze(1)
    turned = torch.stack([-relative[..., 1], relative[..., 0], relative[..., 2]], dim=-1)
    moved = reference._replace(
        root_position=reference.root_position + offset,
        root_rotation=turn,
        key_positions=reference.root_position.unsqueeze(1) + offset + turned,
    )

    found = agreement(moved, reference)

    assert found.key.item() == pytest.approx(1.0, abs=1e-5)
    assert found.root.item() < 0.01


def test_the_reference_is_read_between_frames_and_holds_its_last_frame() -> None:
    first, last = standing(), standing()
    last = last._replace(
        dof_positions=torch.full((1, DOFS), 1.0),
        dof_velocities=torch.full((1, DOFS), 2.0),
        root_position=torch.tensor([[1.0, 0.0, 1.0]]),
        root_rotation=yaw(math.pi / 2),
        root_linear_velocity=torch.tensor([[2.0, 0.0, 0.0]]),
    )
    frames = Frame(*(torch.cat(pair) for pair in zip(first, last, strict=True)))
    table = ReferenceTable(frames, dt=0.5)

    start, middle, end, later = (
        Frame(
            *(value[index : index + 1] for value in table.at(torch.tensor([0.0, 0.25, 0.5, 9.0])))
        )
        for index in range(4)
    )

    assert table.duration == 0.5
    assert torch.equal(start.dof_positions, first.dof_positions)
    assert middle.dof_positions[0, 0].item() == pytest.approx(0.5)
    assert middle.root_position[0, 0].item() == pytest.approx(0.5)
    assert torch.allclose(middle.root_rotation, yaw(math.pi / 4), atol=1e-6)
    assert middle.dof_velocities[0, 0].item() == pytest.approx(1.0)
    for held in (end, later):
        assert torch.equal(held.dof_positions, last.dof_positions)
        assert torch.allclose(held.root_rotation, last.root_rotation)
        assert held.dof_velocities.abs().max().item() == 0.0
        assert held.root_linear_velocity.abs().max().item() == 0.0


def test_a_fast_link_or_a_state_off_the_numbers_is_a_blowup() -> None:
    velocities = torch.zeros(4, 15, 3)
    velocities[0, 3] = torch.tensor([3.0, 0.0, 0.0])
    velocities[1, 7] = torch.tensor([0.0, 25.0, 0.0])
    positions = torch.zeros(4, 28)
    positions[2, 5] = float("nan")
    positions[3, 5] = float("inf")

    assert torch.equal(blown_up(velocities, positions), torch.tensor([False, True, True, True]))
