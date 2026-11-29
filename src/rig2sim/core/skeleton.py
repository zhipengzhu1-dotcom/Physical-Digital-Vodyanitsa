"""VisualSkeleton: the armature of the VisualRig at rest, as intake reads it in Blender."""

import math
from typing import Annotated, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from rig2sim.core.stack import Frozen, PatchVersion
from rig2sim.core.units import PositionM, QuaternionXYZW

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]

UNIT_QUATERNION_TOLERANCE = 1e-4


class BoneCopy(Frozen):
    """A constraint of the VisualRig itself that makes a bone copy another bone."""

    bone: str
    """The bone that is copied."""
    influence: float
    """1 copies it fully, a fraction copies part of it, a negative value cancels it."""
    rotation: bool
    location: bool


class Bone(Frozen):
    name: str
    parent: str | None
    head: PositionM
    tail: PositionM
    rotation: QuaternionXYZW
    """Rest orientation of the bone's own frame in the VisualRig's frame. Blender's bone frame
    has Y along the bone."""
    deform: bool
    """Blender marks it as a deform bone. Whether it moves any vertex is in MeshStatistics."""
    copies: BoneCopy | None
    simulated: bool
    """The SourceAsset moves this bone with its own physics, such as a dynamic rigid body of
    a PMX."""

    @field_validator("rotation")
    @classmethod
    def _unit_quaternion(cls, rotation: QuaternionXYZW) -> QuaternionXYZW:
        if abs(math.hypot(*rotation) - 1) > UNIT_QUATERNION_TOLERANCE:
            raise ValueError(f"{rotation} is not a unit quaternion")
        return rotation


class VisualSkeleton(Frozen):
    """Written to build/intake/skeleton.json. Metres, Z-up, quaternions XYZW."""

    source: str
    """The SourceAsset file this was read from, relative to the repo."""
    source_sha256: Sha256
    blender: PatchVersion
    importer: str
    """What turned the SourceAsset into Blender data, with its version."""
    bones: Annotated[tuple[Bone, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _bones_form_trees(self) -> Self:
        parents = {bone.name: bone.parent for bone in self.bones}
        if len(parents) != len(self.bones):
            raise ValueError("two bones share a name")
        for bone in self.bones:
            if bone.copies is not None and bone.copies.bone not in parents:
                raise ValueError(f"{bone.name} copies {bone.copies.bone}, which is not a bone")
            seen = {bone.name}
            ancestor = bone.parent
            while ancestor is not None:
                if ancestor not in parents:
                    raise ValueError(f"{ancestor} is named as a parent and is not a bone")
                if ancestor in seen:
                    raise ValueError(f"{bone.name} is its own ancestor")
                seen.add(ancestor)
                ancestor = parents[ancestor]
        return self

    def bone(self, name: str) -> Bone:
        return next(bone for bone in self.bones if bone.name == name)
