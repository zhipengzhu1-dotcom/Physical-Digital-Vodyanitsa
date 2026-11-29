"""SmokeTest: the passive two-phase check of a PhysicsProxy, ZeroGHold then Drop (CONTRACT.md
M2). sim/smoke.py measures one phase; this module holds its definition and judges it."""

import math
from typing import Final, Literal

from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt

from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    DROP_MAX_IMPACT_PENETRATION_M,
    DROP_MAX_LIMIT_OVERSHOOT_RAD,
    DROP_MAX_LINK_SPEED_M_S,
    DROP_MAX_SETTLED_LINK_SPEED_M_S,
    MAX_PENETRATION_M,
    ZERO_G_MAX_JOINT_DRIFT_RAD,
    ZERO_G_MAX_LINK_SPEED_M_S,
)

Phase = Literal["ZeroGHold", "Drop"]
PHASES: Final[tuple[Phase, ...]] = ("ZeroGHold", "Drop")

SMOKE_ENVS: Final = 64
SMOKE_STEPS: Final = 500
"""Physics steps per phase."""
SMOKE_DT_S: Final = 1 / 60
"""The stock task's physics step."""
SETTLE_WINDOW_STEPS: Final = 50
"""Drop: the settled speed is averaged over this many last steps."""

ZERO_G_LIFT_M: Final = 0.5
"""ZeroGHold starts at rest this far above the ground, so nothing touches it."""
DROP_LIFT_M: Final = 0.3
DROP_MAX_TILT_RAD: Final = math.radians(30)
"""Drop starts at rest, lifted this far, and turned about a random horizontal axis through the
root Link by a random angle up to this. Guessed. At this tilt no Link of a 1.6 m body reaches
below the ground: none is more than 1.0 m from the root, which starts 1.3 m up."""


class SmokePhaseResult(Frozen):
    """One phase over every env and step. Written by sim/smoke.py."""

    phase: Phase
    seed: int
    spec_hash: str
    envs: PositiveInt
    steps: PositiveInt
    dt_s: PositiveFloat
    non_finite: bool
    """Any NaN or infinite value in a Link pose, a Link velocity or a joint state."""
    max_link_speed_m_s: NonNegativeFloat
    max_joint_drift_rad: NonNegativeFloat
    """From the rest pose, which is every joint at zero."""
    max_limit_overshoot_rad: NonNegativeFloat
    max_penetration_m: NonNegativeFloat
    settled_penetration_m: NonNegativeFloat
    """The deepest overlap over the last SETTLE_WINDOW_STEPS steps."""
    settled_link_speed_m_s: NonNegativeFloat
    """The largest per-env mean Link speed over the last SETTLE_WINDOW_STEPS steps."""
    contacts: int
    """Contacts PhysX reported over the phase."""
    max_contacts_per_step: int
    contact_capacity: int
    """Room in PhysX's contact buffer. A step that fills it can leave contacts unreported."""


def judge(result: SmokePhaseResult) -> list[str]:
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

    if result.phase == "ZeroGHold":
        at_most("Link speed", result.max_link_speed_m_s, ZERO_G_MAX_LINK_SPEED_M_S, "m/s")
        at_most(
            "joint drift",
            result.max_joint_drift_rad,
            ZERO_G_MAX_JOINT_DRIFT_RAD,
            "deg",
            180 / math.pi,
        )
    else:
        at_most("Link speed", result.max_link_speed_m_s, DROP_MAX_LINK_SPEED_M_S, "m/s")
        at_most(
            "joint-limit overshoot",
            result.max_limit_overshoot_rad,
            DROP_MAX_LIMIT_OVERSHOOT_RAD,
            "deg",
            180 / math.pi,
        )
        if result.max_penetration_m > DROP_MAX_IMPACT_PENETRATION_M:
            failures.append(
                f"Penetration {result.max_penetration_m * 1000:.1f} mm is over "
                f"{DROP_MAX_IMPACT_PENETRATION_M * 1000:g} mm"
            )
        if result.settled_penetration_m > MAX_PENETRATION_M:
            failures.append(
                f"Penetration at rest {result.settled_penetration_m * 1000:.1f} mm is over "
                f"{MAX_PENETRATION_M * 1000:g} mm"
            )
        at_most(
            "settled Link speed",
            result.settled_link_speed_m_s,
            DROP_MAX_SETTLED_LINK_SPEED_M_S,
            "m/s",
        )
    return failures
