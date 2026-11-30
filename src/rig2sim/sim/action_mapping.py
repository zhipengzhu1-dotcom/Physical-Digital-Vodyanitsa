"""The action mapping of the task this repo owns (CONTRACT.md M3.5): from a Policy's actions to
PD targets. It imports torch alone, so tests/regressions/ can check it without Isaac Sim;
sim/amp_env.py and sim/smoke.py use it."""

import math
from collections.abc import Sequence

import torch

ACTION_CLIP = 1.0
TARGET_ROTATION_CAP_RAD = math.radians(175.0)


def rotation_vector_triplets(joint_names: Sequence[str]) -> list[list[int]]:
    """The indices of each 3-DOF joint's x, y and z DOFs, which PhysX reads as one rotation
    vector."""
    names = list(joint_names)
    return [
        [names.index(f"{name[:-2]}_{axis}") for axis in "xyz"]
        for name in names
        if name.endswith("_x") and {f"{name[:-2]}_y", f"{name[:-2]}_z"} <= set(names)
    ]


def pd_targets(
    actions: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, triplets: torch.Tensor
) -> torch.Tensor:
    """The task's action mapping. Actions are clipped to [-1, 1]; an action of 0 targets the middle
    of a joint's range, and each unit of action spans the whole range. Then each 3-DOF joint's
    target, a rotation vector (`triplets`, one row of DOF indices per joint), is shortened to at
    most 175 deg. PhysX's rotation vector flips at 180 deg, and the stock shoulder limits reach it:
    a target past the flip turned the PD error around and spun the arm at the joint velocity cap
    (build/checks/m35/random-action/cap_proto.py, user, 2026-11-30)."""
    target = 0.5 * (upper + lower) + (upper - lower) * actions.clamp(-ACTION_CLIP, ACTION_CLIP)
    vectors = target[:, triplets]
    length = vectors.norm(dim=-1, keepdim=True)
    target[:, triplets] = vectors * (
        TARGET_ROTATION_CAP_RAD / length.clamp(min=TARGET_ROTATION_CAP_RAD)
    )
    return target
