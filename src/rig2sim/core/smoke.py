"""SmokeTest: the check of a PhysicsProxy in three judged phases, ZeroGHold, Drop and
RandomAction, plus LimpDrop and RandomActionFullRange, which are measured and never judged
(CONTRACT.md M2 and M3.5). sim/smoke.py measures one phase; this module holds the phases'
definitions and judges them."""

import math
from typing import Any, Final, Literal

from pydantic import (
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    computed_field,
    model_validator,
)

from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    DROP_MAX_LIMIT_OVERSHOOT_RAD,
    DROP_MAX_LINK_SPEED_M_S,
    DROP_MAX_SETTLED_LINK_SPEED_M_S,
    PENETRATION_BASE_M,
    PENETRATION_SPEED_FACTOR,
    RANDOM_ACTION_MAX_LIMIT_OVERSHOOT_RAD,
    RANDOM_ACTION_MAX_LINK_SPEED_M_S,
    RANDOM_ACTION_PENETRATION_SHARE_OF_SMALLEST_RADIUS,
    ZERO_G_MAX_JOINT_DRIFT_RAD,
    ZERO_G_MAX_LINK_SPEED_M_S,
)

Phase = Literal["ZeroGHold", "Drop", "RandomAction", "LimpDrop", "RandomActionFullRange"]
PHASES: Final[tuple[Phase, ...]] = ("ZeroGHold", "Drop", "RandomAction")
"""The judged phases.

- ZeroGHold: gravity off, every drive holding the rest pose.
- Drop: gravity on, every drive holding the rest pose, from a random tilt.
- RandomAction: as Drop, but every TARGET_INTERVAL_STEPS steps the targets come from the actions
  a newly initialised Policy draws, through the task's action mapping: the stock AMP agent's
  policy network, built with the phase's seed, acting on the task's observations.
"""
MEASURED_PHASES: Final[tuple[Phase, ...]] = ("LimpDrop", "RandomActionFullRange")
"""Measured and reported, never judged.

- LimpDrop: Drop with every drive off.
- RandomActionFullRange: as RandomAction, but each target drawn uniformly over its DOF's range.
"""

SMOKE_ENVS: Final = 64
SMOKE_STEPS: Final = 500
"""Physics steps per phase."""
SMOKE_DT_S: Final = 1 / 60
"""The stock task's physics step."""
TARGET_INTERVAL_STEPS: Final = 2
"""RandomAction draws new targets this often: the stock task's control step, its decimation."""
SETTLE_WINDOW_STEPS: Final = 50
"""Drop: the settled speed is averaged over this many last steps."""

ZERO_G_LOWEST_ORIGIN_M: Final = 0.6
"""ZeroGHold starts at rest with its lowest Link origin this high, so nothing touches the ground."""
DROP_LOWEST_ORIGIN_M: Final = 0.4
DROP_MAX_TILT_RAD: Final = math.radians(30)
"""Drop, RandomAction and LimpDrop start at rest with the lowest Link origin this high, then turn
about a random horizontal axis through the root Link by a random angle up to this. Guessed. The
height is set from each robot's own Links, since the stock humanoid's default root height leaves
its soles in the ground. The PhysicsProxy's lowest origin, an ankle, is 0.07 m up when it stands,
so it falls about 0.33 m."""


class SmokePhaseResult(Frozen):
    """One phase over every env and step. Written by sim/smoke.py."""

    phase: Phase
    seed: int
    robot: str
    spec_hash: str | None
    """None for the stock humanoid."""
    envs: PositiveInt
    steps: PositiveInt
    dt_s: PositiveFloat
    solver_position_iterations: PositiveInt
    contact_offsets_m: tuple[float, float]
    """The smallest and largest contact offset over the Colliders, as PhysX holds them."""
    physics_wall_s: PositiveFloat
    """Wall time spent inside the physics steps only, measurement left out."""
    non_finite: bool
    """Any NaN or infinite value in a Link pose, a Link velocity or a joint state."""
    max_link_speed_m_s: NonNegativeFloat
    max_joint_drift_rad: NonNegativeFloat
    """From the rest pose, every DOF at its rest value."""
    max_limit_overshoot_rad: NonNegativeFloat
    """How far a DOF's position went past its limit, without the rotation-vector flip
    (sim/smoke.py)."""
    rotation_vector_flips: NonNegativeInt
    """Joint-steps where PhysX's rotation vector flipped and the measurement undid it."""
    limit_overshoot_by_dof_rad: dict[str, float]
    link_speed_by_link_m_s: dict[str, float]
    smallest_collider_radius_m: PositiveFloat
    """The smallest radius of a sphere or capsule, or half extent of a box, over the Colliders."""
    max_penetration_m: NonNegativeFloat
    deepest_contact: tuple[str, str, NonNegativeFloat, NonNegativeInt] | None
    """The deepest contact deeper than PENETRATION_BASE_M: its two Links (or the ground), its
    approach speed and its step. None when no contact went deeper."""
    penetration_excess_m: float | None
    """How far the contact furthest over the Penetration rule goes past what the rule allows.
    Negative when every contact is within it. None when no contact is deeper than the rule's
    base, which no approach speed can break."""
    worst_contact_depth_m: NonNegativeFloat
    worst_contact_approach_m_s: NonNegativeFloat
    """Approach speed: the two bodies' relative velocity along the contact normal, two steps before
    the step that reports the contact."""
    settled_link_speed_m_s: NonNegativeFloat
    """The largest per-env mean Link speed over the last SETTLE_WINDOW_STEPS steps."""
    contacts: int
    """Contacts PhysX reported over the phase."""
    max_contacts_per_step: int
    contact_capacity: int
    """Room in PhysX's contact buffer. A step that fills it can leave contacts unreported."""

    @model_validator(mode="before")
    @classmethod
    def _drop_derived(cls, data: Any) -> Any:
        """The JSON holds the computed rate too; it is derived again on load."""
        if isinstance(data, dict):
            return {
                key: value
                for key, value in data.items()  # pyright: ignore[reportUnknownVariableType]
                if key != "env_steps_per_s"
            }
        return data

    @computed_field
    @property
    def env_steps_per_s(self) -> float:
        return self.envs * self.steps / self.physics_wall_s


def random_action_overshoot_limit_rad(dof: str) -> float:
    """RandomAction: a DOF may pass its limit as far as the stock body's same DOF does under the
    same test, with margin (core/thresholds.py), and never less than the Drop allows."""
    return max(DROP_MAX_LIMIT_OVERSHOOT_RAD, RANDOM_ACTION_MAX_LIMIT_OVERSHOOT_RAD.get(dof, 0.0))


def random_action_penetration_limit_m(smallest_collider_radius_m: float) -> float:
    """RandomAction: a contact may sink less than the robot's smallest Collider radius, so no
    Collider passes through another or the ground."""
    return RANDOM_ACTION_PENETRATION_SHARE_OF_SMALLEST_RADIUS * smallest_collider_radius_m


def penetration_allowed_m(approach_m_s: float, dt_s: float) -> float:
    """The Penetration rule: depth at most 1 cm plus k times approach speed times the step."""
    return PENETRATION_BASE_M + PENETRATION_SPEED_FACTOR * approach_m_s * dt_s


def judge(result: SmokePhaseResult) -> list[str]:
    """The failures of a judged phase. A measured phase has none."""
    if result.phase in MEASURED_PHASES:
        return []
    failures: list[str] = []
    if result.non_finite:
        failures.append("Blowup: a non-finite state")
    if result.max_contacts_per_step >= result.contact_capacity:
        failures.append(
            f"{result.max_contacts_per_step} contacts in one step fill the buffer of "
            f"{result.contact_capacity}, so Penetration may go unreported"
        )

    def at_most(what: str, value: float, limit: float, unit: str, scale: float = 1.0) -> None:
        if not value < limit:
            failures.append(
                f"{what} {value * scale:.3g} {unit} is not under {limit * scale:g} {unit}"
            )

    degrees = 180 / math.pi
    if result.phase == "ZeroGHold":
        at_most("Link speed", result.max_link_speed_m_s, ZERO_G_MAX_LINK_SPEED_M_S, "m/s")
        at_most(
            "joint drift", result.max_joint_drift_rad, ZERO_G_MAX_JOINT_DRIFT_RAD, "deg", degrees
        )
        return failures
    if result.phase == "RandomAction":
        at_most("Link speed", result.max_link_speed_m_s, RANDOM_ACTION_MAX_LINK_SPEED_M_S, "m/s")
        for dof, over in result.limit_overshoot_by_dof_rad.items():
            limit = random_action_overshoot_limit_rad(dof)
            at_most(f"{dof} limit overshoot", over, limit, "deg", degrees)
        at_most(
            "Penetration",
            result.max_penetration_m,
            random_action_penetration_limit_m(result.smallest_collider_radius_m),
            "mm",
            1000,
        )
        return failures
    at_most("Link speed", result.max_link_speed_m_s, DROP_MAX_LINK_SPEED_M_S, "m/s")
    at_most(
        "joint-limit overshoot",
        result.max_limit_overshoot_rad,
        DROP_MAX_LIMIT_OVERSHOOT_RAD,
        "deg",
        degrees,
    )
    if result.penetration_excess_m is not None and result.penetration_excess_m > 0:
        allowed = penetration_allowed_m(result.worst_contact_approach_m_s, result.dt_s)
        failures.append(
            f"Penetration {result.worst_contact_depth_m * 1000:.1f} mm at an approach of "
            f"{result.worst_contact_approach_m_s:.2f} m/s is over the {allowed * 1000:.1f} mm "
            f"the rule allows"
        )
    if result.phase == "Drop":
        at_most(
            "settled Link speed",
            result.settled_link_speed_m_s,
            DROP_MAX_SETTLED_LINK_SPEED_M_S,
            "m/s",
        )
    return failures
