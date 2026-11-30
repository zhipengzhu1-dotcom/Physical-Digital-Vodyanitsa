"""SmokeTest: the check of a PhysicsProxy in three judged phases, ZeroGHold, Drop and
RandomAction, plus LimpDrop and RandomActionFullRange, which are measured and never judged
(CONTRACT.md M2 and M3.5). sim/smoke.py measures one phase; this module holds the phases'
definitions and judges them."""

import math
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import (
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    computed_field,
    model_validator,
)

from rig2sim.core.perf import RecordedStack
from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    DROP_MAX_LINK_SPEED_M_S,
    DROP_MAX_SETTLED_LINK_SPEED_M_S,
    RANDOM_ACTION_MAX_LINK_SPEED_M_S,
    STOCK_RELATIVE_MARGIN,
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
STOCK_RELATIVE_PHASES: Final[tuple[Phase, ...]] = ("Drop", "RandomAction")
"""Judged against the stock body on the same test (core/thresholds.py STOCK_RELATIVE_MARGIN)."""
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
    thickness_by_link_m: dict[str, PositiveFloat]
    """Each Link's thinnest Collider's full thickness: a sphere's or capsule's diameter, a box's
    smallest edge."""
    max_penetration_m: NonNegativeFloat
    deepest_contact: tuple[str, str, NonNegativeFloat, NonNegativeInt] | None
    """The deepest contact: its two Links (or the ground), its approach speed and its step. None
    when no contact overlapped. Approach speed is the two bodies' relative velocity along the
    contact normal, two steps before the step that reports the contact."""
    max_thickness_share: NonNegativeFloat
    """Over every contact, its depth over the full thickness of the thinner of its two Links (the
    ground has none). Above 1, a Collider went into another, or into the ground, deeper than its
    own full thickness."""
    thickness_contact: tuple[str, str, NonNegativeFloat, NonNegativeInt] | None
    """The contact with the largest share: its two Links (or the ground), its depth and its
    step."""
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


class StockSmokeRecord(Frozen):
    """The stock body's result on one SmokeTest phase, measured once per StackPin, so the
    PhysicsProxy's can be judged against it (user, 2026-11-30). Kept in perf/stock-smoke.jsonl.
    A change to the stock body or to the SmokeTest needs those records deleted and measured again:
    the StackPin does not see it."""

    stack: RecordedStack
    result: SmokePhaseResult


def load_stock_records(path: Path) -> list[StockSmokeRecord]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [StockSmokeRecord.model_validate_json(line) for line in lines if line.strip()]


def append_stock_record(path: Path, record: StockSmokeRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(record.model_dump_json() + "\n")


def same_test(a: SmokePhaseResult, b: SmokePhaseResult) -> bool:
    """The same phase, seed, length, step and solver settings."""
    return (
        (a.phase, a.seed, a.envs, a.steps, a.solver_position_iterations)
        == (b.phase, b.seed, b.envs, b.steps, b.solver_position_iterations)
        and math.isclose(a.dt_s, b.dt_s, rel_tol=1e-9)
        and all(
            math.isclose(x, y, rel_tol=1e-6)
            for x, y in zip(a.contact_offsets_m, b.contact_offsets_m, strict=True)
        )
    )


def stock_result(
    records: list[StockSmokeRecord], stack: RecordedStack, result: SmokePhaseResult
) -> SmokePhaseResult | None:
    """The stock body's result on the test `result` ran, at a StackPin that simulates like
    `stack`, or None when it has not been measured."""
    for record in records:
        if record.stack.trains_like(stack) and same_test(record.result, result):
            return record.result
    return None


def judge(result: SmokePhaseResult, stock: SmokePhaseResult | None = None) -> list[str]:
    """The failures of a judged phase. A measured phase has none. Drop and RandomAction need
    `stock`, the stock body's result on the same test."""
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

    def under(what: str, value: float, limit: float, unit: str, scale: float = 1.0) -> None:
        if not value < limit:
            failures.append(
                f"{what} {value * scale:.3g} {unit} is not under {limit * scale:g} {unit}"
            )

    degrees = 180 / math.pi
    if result.phase == "ZeroGHold":
        under("Link speed", result.max_link_speed_m_s, ZERO_G_MAX_LINK_SPEED_M_S, "m/s")
        under("joint drift", result.max_joint_drift_rad, ZERO_G_MAX_JOINT_DRIFT_RAD, "deg", degrees)
        return failures
    if stock is None or not same_test(stock, result):
        raise ValueError(f"{result.phase} is judged against the stock body on the same test")
    speed_cap = (
        RANDOM_ACTION_MAX_LINK_SPEED_M_S
        if result.phase == "RandomAction"
        else DROP_MAX_LINK_SPEED_M_S
    )
    under("Link speed", result.max_link_speed_m_s, speed_cap, "m/s")
    if result.max_thickness_share > 1 and result.thickness_contact is not None:
        first, second, depth, step = result.thickness_contact
        failures.append(
            f"pass-through: {first} and {second} {depth * 1000:.1f} mm deep at step {step}, "
            f"{result.max_thickness_share:.2f} times the thinner Collider's full thickness"
        )

    def within_stock(what: str, value: float, theirs: float, unit: str, scale: float) -> None:
        limit = STOCK_RELATIVE_MARGIN * theirs
        if value > limit:
            failures.append(
                f"{what} {value * scale:.3g} {unit} is over {STOCK_RELATIVE_MARGIN:g} times the "
                f"stock body's {theirs * scale:.3g} {unit}"
            )

    within_stock("Penetration", result.max_penetration_m, stock.max_penetration_m, "mm", 1000)
    within_stock(
        "limit overshoot",
        result.max_limit_overshoot_rad,
        stock.max_limit_overshoot_rad,
        "deg",
        degrees,
    )
    if result.phase == "Drop":
        under(
            "settled Link speed",
            result.settled_link_speed_m_s,
            DROP_MAX_SETTLED_LINK_SPEED_M_S,
            "m/s",
        )
    return failures
