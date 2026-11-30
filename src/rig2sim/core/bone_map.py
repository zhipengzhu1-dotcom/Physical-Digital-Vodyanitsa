"""CanonicalJoint, the closed set of joints this repo understands, and BoneMap onto it."""

from enum import StrEnum
from typing import Final, Self

from pydantic import model_validator

from rig2sim.core.skeleton import VisualSkeleton
from rig2sim.core.stack import Frozen


class CanonicalJoint(StrEnum):
    """The joints of Isaac Lab's stock AMP humanoid, read from the joint names in its dance
    motion file, plus the free joint of its root Link. Every one of them is required."""

    PELVIS = "pelvis"
    """The bone that moves the pelvis Link, where the joint tree starts. The stock humanoid's
    free joint sits on its torso Link."""
    ABDOMEN = "abdomen"
    NECK = "neck"
    LEFT_SHOULDER = "left_shoulder"
    LEFT_ELBOW = "left_elbow"
    LEFT_HIP = "left_hip"
    LEFT_KNEE = "left_knee"
    LEFT_ANKLE = "left_ankle"
    RIGHT_SHOULDER = "right_shoulder"
    RIGHT_ELBOW = "right_elbow"
    RIGHT_HIP = "right_hip"
    RIGHT_KNEE = "right_knee"
    RIGHT_ANKLE = "right_ankle"

    @property
    def is_limb(self) -> bool:
        """An arm or leg joint. A VisualRig without one is a different task (CONTRACT.md M1)."""
        return self.value.startswith(("left_", "right_"))

    @property
    def is_leg(self) -> bool:
        """A hip, knee or ankle: the joints that hold the body up in stance."""
        return self.value.endswith(("_hip", "_knee", "_ankle"))

    @property
    def mirrored(self) -> "CanonicalJoint":
        """The same joint on the other side. A joint on the centre line is its own mirror."""
        if not self.is_limb:
            return self
        side, _, joint = self.value.partition("_")
        return CanonicalJoint(f"{'right' if side == 'left' else 'left'}_{joint}")


class BoneMap(Frozen):
    """Written to build/intake/bone_map.json."""

    joints: dict[str, CanonicalJoint]
    """By VisualRig bone name: the bone a motion drives to move that joint."""

    @model_validator(mode="after")
    def _one_bone_per_joint(self) -> Self:
        mapped = list(self.joints.values())
        twice = sorted({joint.value for joint in mapped if mapped.count(joint) > 1})
        if twice:
            raise ValueError(f"more than one bone is mapped to {', '.join(twice)}")
        return self

    def bone_of(self, joint: CanonicalJoint) -> str | None:
        return next((bone for bone, mapped in self.joints.items() if mapped is joint), None)


MMD_BONE_NAMES: Final = {
    CanonicalJoint.PELVIS: "下半身",
    CanonicalJoint.ABDOMEN: "上半身",
    CanonicalJoint.NECK: "首",
    CanonicalJoint.LEFT_SHOULDER: "左腕",
    CanonicalJoint.LEFT_ELBOW: "左ひじ",
    CanonicalJoint.LEFT_HIP: "左足",
    CanonicalJoint.LEFT_KNEE: "左ひざ",
    CanonicalJoint.LEFT_ANKLE: "左足首",
    CanonicalJoint.RIGHT_SHOULDER: "右腕",
    CanonicalJoint.RIGHT_ELBOW: "右ひじ",
    CanonicalJoint.RIGHT_HIP: "右足",
    CanonicalJoint.RIGHT_KNEE: "右ひざ",
    CanonicalJoint.RIGHT_ANKLE: "右足首",
}
"""The standard bone names of an MMD rig: the bones an MMD motion keys for these joints.
On a rig with separate deform bones, such as 左足D, those copy the bones named here."""


def propose_bone_map(skeleton: VisualSkeleton) -> BoneMap:
    """Map each CanonicalJoint whose standard bone name the VisualRig has. A joint without one
    stays unmapped, which `validate_intake` reports."""
    names = {bone.name for bone in skeleton.bones}
    return BoneMap(joints={name: joint for joint, name in MMD_BONE_NAMES.items() if name in names})
