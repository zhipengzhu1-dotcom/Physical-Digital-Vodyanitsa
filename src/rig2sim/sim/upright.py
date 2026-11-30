"""Whether an env stands, as the evaluator (M4) and a Rollout's env choice (M5) judge it: its
reference body at or above the task's termination height, its up axis within
UPRIGHT_MAX_TILT_RAD of the world's. Height alone took a body lying on its head for upright."""

import math

import torch

from rig2sim.core.thresholds import UPRIGHT_MAX_TILT_RAD


def stands(
    heights: torch.Tensor, rotations: torch.Tensor, termination_height: float
) -> torch.Tensor:
    """Per env, from the reference body's height and its XYZW rotation in the world."""
    x, y = rotations[..., 0], rotations[..., 1]
    up = 1 - 2 * (x * x + y * y)
    return (heights >= termination_height) & (up >= math.cos(UPRIGHT_MAX_TILT_RAD))
