"""The config of the VisualRig: what intake and the PhysicsProxy need and the code cannot
measure. The values live in config/vodyanitsa.toml, each with where it comes from."""

import math
import tomllib
from pathlib import Path
from typing import Self

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator

from rig2sim.core.bone_map import CanonicalJoint
from rig2sim.core.stack import Frozen

SEGMENTS = ("pelvis", "torso", "head", "upper_arm", "lower_arm", "hand", "thigh", "shin", "foot")
"""The body segments a mass fraction is given for. The left and right Links of a limb segment
each get its fraction."""

MASS_FRACTION_TOLERANCE = 0.001


class IntakeConfig(Frozen):
    metres_per_mmd_unit: PositiveFloat
    """The scale the PMX importer loads the SourceAsset at."""


class JointConfig(Frozen):
    """A joint of the AMP humanoid as published, and what the stock humanoid's DOFs move."""

    lower_deg: tuple[float, ...]
    upper_deg: tuple[float, ...]
    stiffness: NonNegativeFloat
    """N m/rad, per DOF."""
    damping: NonNegativeFloat
    """N m s/rad, per DOF."""
    armature: NonNegativeFloat
    """kg m^2, per DOF."""
    gear: PositiveFloat
    """N m: the motor's gear, its largest torque."""
    stock_moved_inertia_kg_m2: tuple[PositiveFloat, ...]
    """Per DOF: the inertia of the Links it turns on the stock humanoid at the zero pose, the
    articulation root held, armature not included (core/proxy_spec.py moved_inertias)."""

    @model_validator(mode="after")
    def _one_value_per_dof(self) -> Self:
        count = len(self.lower_deg)
        if count not in (1, 3) or {len(self.upper_deg), len(self.stock_moved_inertia_kg_m2)} != {
            count
        }:
            raise ValueError(
                "give one lower limit, upper limit and stock moved inertia for each of 1 or 3 DOFs"
            )
        return self


class StockHumanoid(Frozen):
    """What the PhysicsProxy and the ReferenceMotion are compared with or scaled against."""

    total_mass_kg: PositiveFloat
    leg_length_m: PositiveFloat
    """Hip to knee to ankle. The ReferenceMotion scales the stock root's travel by leg length,
    and the PhysicsProxy's effort limits scale by mass times leg length."""
    com_height_m: PositiveFloat
    """The centre of mass above the lowest Collider point at the zero pose. The PhysicsProxy's
    leg gains scale by the weight moment, mass times this."""
    foot_center_m: tuple[float, float, float]
    foot_half_extents_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    """The stock foot's box Collider in the foot Link frame, for where its sole is."""


class HandBones(Frozen):
    left: str
    right: str


class ProxyConfig(Frozen):
    total_mass_kg: PositiveFloat
    self_collisions: bool
    radius_quantile: float = Field(gt=0, lt=1)
    extent_quantiles: tuple[float, float]
    rest_clearance_m: PositiveFloat
    solver_position_iterations: PositiveInt
    contact_offset_m: PositiveFloat
    mass_fractions: dict[str, PositiveFloat]
    hand_bones: HandBones
    stock: StockHumanoid
    joints: dict[CanonicalJoint, JointConfig]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if set(self.mass_fractions) != set(SEGMENTS):
            raise ValueError(
                f"give a mass fraction for exactly these segments: {', '.join(SEGMENTS)}"
            )
        limbs = sum(
            fraction for name, fraction in self.mass_fractions.items() if name not in SEGMENTS[:3]
        )
        total = sum(self.mass_fractions[name] for name in SEGMENTS[:3]) + 2 * limbs
        if not math.isclose(total, 1, abs_tol=MASS_FRACTION_TOLERANCE):
            raise ValueError(f"the mass fractions, limbs counted twice, sum to {total:.4f}, not 1")
        missing = sorted(
            joint.value
            for joint in CanonicalJoint
            if joint is not CanonicalJoint.PELVIS and joint not in self.joints
        )
        if missing:
            raise ValueError(f"no joint config for {', '.join(missing)}")
        low, high = self.extent_quantiles
        if not 0 <= low < high <= 1:
            raise ValueError("extent quantiles run from low to high within 0 to 1")
        return self


class SecondaryConfig(Frozen):
    """The rigid body world the Bake simulates the SecondaryMotion in."""

    substeps_per_frame: PositiveInt
    solver_iterations: PositiveInt


class Config(Frozen):
    intake: IntakeConfig
    secondary: SecondaryConfig
    proxy: ProxyConfig


def load_config(path: Path) -> Config:
    with path.open("rb") as file:
        return Config.model_validate(tomllib.load(file))
