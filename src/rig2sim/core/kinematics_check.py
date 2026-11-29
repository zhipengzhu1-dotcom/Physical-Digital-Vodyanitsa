"""The M3 validator that ties core forward kinematics to PhysX: on random multi-axis poses, core's
`link_poses` must place every Link where PhysX does. sim/fk_check.py measures it."""

import math
from typing import Final

from pydantic import NonNegativeFloat, PositiveInt

from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import FK_MAX_ANGLE_ERROR_RAD, FK_MAX_POSITION_ERROR_M

FK_CHECK_ENVS: Final = 256
"""One random pose per env."""
FK_CHECK_SEED: Final = 0


class KinematicsResult(Frozen):
    spec_hash: str
    envs: PositiveInt
    seed: int
    largest_joint_turn_rad: NonNegativeFloat
    """The largest rotation-vector length any 3-DOF joint was given, so the poses were multi-axis
    and large."""
    max_position_error_m: NonNegativeFloat
    max_angle_error_rad: NonNegativeFloat


def judge_kinematics(result: KinematicsResult) -> list[str]:
    failures: list[str] = []
    if not result.max_position_error_m < FK_MAX_POSITION_ERROR_M:
        failures.append(
            f"a Link is {result.max_position_error_m * 1000:.3f} mm from where PhysX puts it, "
            f"not under {FK_MAX_POSITION_ERROR_M * 1000:g} mm"
        )
    if not result.max_angle_error_rad < FK_MAX_ANGLE_ERROR_RAD:
        failures.append(
            f"a Link is turned {math.degrees(result.max_angle_error_rad):.3f} deg from PhysX's, "
            f"not under {math.degrees(FK_MAX_ANGLE_ERROR_RAD):g} deg"
        )
    return failures
