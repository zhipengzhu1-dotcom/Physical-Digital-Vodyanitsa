"""Root pushes as velocity perturbations (CONTRACT.md M4), one law for training and the evaluator:
a horizontal speed drawn uniformly from a range, in a uniformly drawn direction, added to the root
Link's velocity. core/evaluation.py holds the range and the interval."""

import math
from typing import Any

import torch

from rig2sim.sim.blowup_recorder import BlowupRecorder


def push(
    robot: Any,
    env_ids: torch.Tensor,
    speed_range_m_s: tuple[float, float],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Returns the horizontal velocity added to each env, len(env_ids) x 2."""
    count = len(env_ids)
    device = robot.data.root_com_vel_w.torch.device
    low, high = speed_range_m_s
    angle = 2 * math.pi * torch.rand(count, generator=generator, device=device)
    speed = low + (high - low) * torch.rand(count, generator=generator, device=device)
    added = torch.stack([speed * torch.cos(angle), speed * torch.sin(angle)], dim=1)
    velocity = robot.data.root_com_vel_w.torch[env_ids].clone()
    velocity[:, :2] += added
    robot.write_root_com_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
    return added


def push_event(env: Any, env_ids: torch.Tensor, speed_range_m_s: tuple[float, float]) -> None:
    """The push as an Isaac Lab event term, on the scene's `robot`. A task that keeps a
    BlowupRecorder as `recorder` gets the push in it."""
    added = push(env.scene["robot"], env_ids, speed_range_m_s)
    recorder = getattr(env, "recorder", None)
    if isinstance(recorder, BlowupRecorder):
        recorder.pushed(env_ids, added)
