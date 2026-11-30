"""The M4 measurement: the share of 256 envs a Policy keeps upright for 10 s, with and without
pushes. The rules below are fixed, so two Policies measured at different times compare.

A ReferenceMotion is a dance and its ending (core/motion.py), and each is measured on its own
(user, 2026-11-30): the dance from start times over the dance, the ending from start times over
its blend into the stand. A clip with no ending, the stock one, is all dance."""

import math
from typing import Final, Literal, Self

from pydantic import NonNegativeInt, PositiveFloat, PositiveInt, model_validator

from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import MIN_UPRIGHT_UNDER_PUSHES, UPRIGHT_MAX_TILT_RAD

EVALUATION_ENVS: Final = 256
EVALUATION_SECONDS: Final = 10.0
EVALUATION_SEED: Final = 0
"""Seeds the simulation and the pushes."""

PUSH_SPEED_M_S: Final = (0.0, 0.5)
"""A push adds this much horizontal speed to the root Link, drawn uniformly, in a uniformly
drawn direction (CONTRACT.md M4: velocity perturbations of up to 0.5 m/s)."""
PUSH_INTERVAL_S: Final = (2.0, 4.0)
"""Each env's first push comes after a time drawn uniformly from this range, and each next
push after a new draw from it (CONTRACT.md M4: every 2 to 4 s)."""

Segment = Literal["dance", "ending"]
SEGMENTS: Final[tuple[Segment, ...]] = ("dance", "ending")
INITIAL_STATE_RULE: Final = (
    "Env i of N starts from the task's ReferenceMotion at a time drawn from the segment measured: "
    "for the dance i*D/N, where D is the time of the dance's last frame; for the ending D + i*B/N, "
    "where B is the length of the blend into the stand, so every env's window ends inside the held "
    "stand. It starts in the pose and velocities the task's own reset takes from that time, "
    "standing on the ground: the 0.15 m the task lifts the body by at a reset in training is left "
    "out."
)
UPRIGHT_RULE: Final = (
    "An env counts as upright when the task's reference body stays at or above the task's "
    f"termination height, its up axis within {math.degrees(UPRIGHT_MAX_TILT_RAD):g} deg of the "
    "world's, at every control step. Early termination and the episode time limit are off, so "
    "no env resets during the measurement."
)
TORQUE_RULE: Final = (
    "Per joint, over every env at every control step while it is upright: the largest absolute "
    "torque and the root mean square. The torque is Isaac Lab's actuator effort, the PD law "
    "evaluated at the last physics step of the control step; PhysX applies the drive implicitly."
)
AT_POSITION_LIMIT_RAD: Final = math.radians(1)
AT_EFFORT_LIMIT_SHARE: Final = 0.999
"""A DOF sits at its position limit within this of it or past it, and at its effort limit when its
torque reaches this share of it. Guessed: tight enough that a DOF merely near a limit does not
count."""
LIMIT_RULE: Final = (
    "Per joint, over every env at every control step while it is upright: the share of samples "
    "with the joint within 1 deg of a position limit or past it, and the share with its torque at "
    "99.9% of its effort limit or more."
)


class Evaluation(Frozen):
    """One measurement of one Policy under one condition. Written by sim/evaluate.py."""

    task_id: str
    checkpoint: str
    pushes: bool
    segment: Segment = "dance"
    """Measurements made before the ending existed started over the whole clip, all dance."""
    envs: PositiveInt
    seconds: PositiveFloat
    control_steps: PositiveInt
    reference_body: str
    termination_height_m: PositiveFloat
    upright_envs: NonNegativeInt
    fell_at_step: tuple[int | None, ...]
    """Per env, in the order of their start times: the control step at which it first counted as
    fallen, or None if it stayed upright."""
    pushes_applied: NonNegativeInt
    initial_state_rule: str
    upright_rule: str
    torque_peak_n_m: dict[str, float]
    torque_rms_n_m: dict[str, float]
    torque_rule: str
    at_position_limit_share: dict[str, float]
    at_effort_limit_share: dict[str, float]
    limit_rule: str

    @model_validator(mode="after")
    def _counts_fit(self) -> Self:
        if self.upright_envs > self.envs:
            raise ValueError(f"{self.upright_envs} upright envs out of {self.envs}")
        if (
            len(self.fell_at_step) != self.envs
            or self.fell_at_step.count(None) != self.upright_envs
        ):
            raise ValueError("the per-env falls do not add up to the upright count")
        if not self.pushes and self.pushes_applied:
            raise ValueError("pushes were applied in a measurement without pushes")
        return self

    @property
    def upright_fraction(self) -> float:
        return self.upright_envs / self.envs


def judge_evaluation(pushed: Evaluation) -> list[str]:
    """CONTRACT.md M4 Done-when: a Policy keeps MIN_UPRIGHT_UNDER_PUSHES of the envs upright for
    the whole measurement under pushes, in each segment."""
    if not pushed.pushes:
        raise ValueError("M4 judges the measurement with pushes")
    if pushed.upright_fraction >= MIN_UPRIGHT_UNDER_PUSHES:
        return []
    return [
        f"{pushed.segment}: {pushed.upright_envs} of {pushed.envs} envs upright under pushes, "
        f"{pushed.upright_fraction:.1%}, is under {MIN_UPRIGHT_UNDER_PUSHES:.0%}"
    ]


def upright_by_start(result: Evaluation, parts: int = 3) -> tuple[float, ...]:
    """The upright share of the envs in each equal part of the start times, earliest first: the
    start times are evenly spaced over the segment (INITIAL_STATE_RULE)."""
    size = result.envs / parts
    shares: list[float] = []
    for part in range(parts):
        chosen = result.fell_at_step[round(part * size) : round((part + 1) * size)]
        shares.append(chosen.count(None) / len(chosen))
    return tuple(shares)
