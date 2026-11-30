"""SmokeTest: the check of a PhysicsProxy in three judged phases, ZeroGHold, Drop and
RandomAction, plus LimpDrop and RandomActionFullRange, which are measured and never judged
(CONTRACT.md M2 and M3.5). sim/smoke.py measures one phase; this module holds the phases'
definitions and what a phase's result holds. core/smoke_gate.py judges them.

This file and sim/smoke.py are the SmokeTest's code, and their hash keys its regression
baselines (`smoke_code_hash`): an edit here voids every baseline."""

import hashlib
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

from rig2sim.core.stack import Frozen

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

SMOKE_TEST_FILES: Final = ("src/rig2sim/core/smoke.py", "src/rig2sim/sim/smoke.py")
"""The SmokeTest's code, by path from the repo root (GLOSSARY.md)."""


def smoke_code_hash(core_smoke: Path, sim_smoke: Path) -> str:
    """The SmokeTest code hash: sha256 over the bytes of core/smoke.py and then sim/smoke.py, each
    preceded by its path from the repo root. sim/smoke.py takes it from the files it runs.

    A regression baseline is keyed on the body, its PhysicsProxySpec hash, and on the instrument,
    this hash. Everything else that can change her numbers, the spawner, the USD writer, the
    task's action mapping, the solver settings, is outside the key, so the regression gate catches
    it. The judge and the limits live outside these two files (core/smoke_gate.py,
    core/thresholds.py), so editing them does not void a baseline."""
    digest = hashlib.sha256()
    for name, file in zip(SMOKE_TEST_FILES, (core_smoke, sim_smoke), strict=True):
        if not file.resolve().as_posix().endswith(f"/{name}"):
            raise ValueError(f"{file} is not {name}")
        digest.update(name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


class SmokePhaseResult(Frozen):
    """One phase over every env and step. Written by sim/smoke.py."""

    phase: Phase
    seed: int
    robot: str
    spec_hash: str | None
    """None for the stock humanoid."""
    code_hash: str
    """The SmokeTest code hash of the code that measured it (`smoke_code_hash`)."""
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
    """Joint-steps a 3-DOF joint spent in the other form of its rotation vector, the form the
    measurement took in place of PhysX's to undo the flip. Not a count of flips: one flip held
    for 447 steps counts 447 (build/checks/m35-close/nocap/nocap-ra-s1.json)."""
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
