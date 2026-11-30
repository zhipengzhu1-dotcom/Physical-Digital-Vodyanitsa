"""An env stands while its reference body keeps its height and its up axis near the world's."""

import math

import torch

from rig2sim.sim.upright import stands

HEIGHT = 0.5


def turned(axis: tuple[float, float, float], degrees: float) -> list[float]:
    half = math.radians(degrees) / 2
    return [*(component * math.sin(half) for component in axis), math.cos(half)]


def judged(heights: list[float], rotations: list[list[float]]) -> list[bool]:
    return [bool(env) for env in stands(torch.tensor(heights), torch.tensor(rotations), HEIGHT)]


def test_a_body_stands_while_high_enough_and_tipped_less_than_60_deg() -> None:
    rotations = [
        turned((1.0, 0.0, 0.0), 0),
        turned((1.0, 0.0, 0.0), 0),
        turned((1.0, 0.0, 0.0), 59),
        turned((0.0, 1.0, 0.0), 61),
        turned((0.0, 0.0, 1.0), 170),
    ]
    assert judged([1.0, 0.49, 1.0, 1.0, 1.0], rotations) == [True, False, True, False, True]


def test_a_body_on_its_head_does_not_stand_however_high_its_torso() -> None:
    """Run 5's stand Blowups came in envs upside down, torsos 0.50 to 0.55 m up."""
    assert judged([0.52], [turned((1.0, 0.0, 0.0), 159)]) == [False]
