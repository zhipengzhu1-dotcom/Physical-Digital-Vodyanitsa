"""CanonicalJoint is a closed set with two sides, and a BoneMap gives each joint one bone."""

import pytest
from pydantic import ValidationError
from visual_rigs import rows, skeleton

from rig2sim.core.bone_map import BoneMap, CanonicalJoint, propose_bone_map

STOCK_JOINTS = {
    "abdomen",
    "neck",
    "right_shoulder",
    "right_elbow",
    "left_shoulder",
    "left_elbow",
    "right_hip",
    "right_knee",
    "right_ankle",
    "left_hip",
    "left_knee",
    "left_ankle",
}
"""The joints in `dof_names` of humanoid_dance.npz at the pinned Isaac Lab commit, without the
axis suffixes."""


def test_canonical_joints_are_the_stock_humanoid_joints_plus_its_root() -> None:
    assert {joint.value for joint in CanonicalJoint} == STOCK_JOINTS | {"pelvis"}


def test_every_limb_joint_mirrors_to_the_other_side_and_back() -> None:
    for joint in CanonicalJoint:
        assert joint.mirrored.mirrored is joint
        assert (joint.mirrored is joint) == (not joint.is_limb)
    assert CanonicalJoint.LEFT_KNEE.mirrored is CanonicalJoint.RIGHT_KNEE


def test_arm_and_leg_joints_are_limb_joints() -> None:
    assert {joint.value for joint in CanonicalJoint if not joint.is_limb} == {
        "pelvis",
        "abdomen",
        "neck",
    }


def test_bone_map_refuses_two_bones_for_one_joint() -> None:
    with pytest.raises(ValidationError, match="more than one bone is mapped to neck"):
        BoneMap(joints={"首": CanonicalJoint.NECK, "頭": CanonicalJoint.NECK})


def test_bone_map_refuses_a_joint_outside_the_closed_set() -> None:
    with pytest.raises(ValidationError):
        BoneMap.model_validate({"joints": {"尻尾": "tail"}})


def test_proposal_maps_every_joint_of_a_rig_with_standard_mmd_names() -> None:
    bone_map = propose_bone_map(skeleton())
    assert set(bone_map.joints.values()) == set(CanonicalJoint)
    assert bone_map.bone_of(CanonicalJoint.LEFT_HIP) == "左足"
    assert bone_map.bone_of(CanonicalJoint.PELVIS) == "下半身"


def test_proposal_leaves_a_joint_unmapped_when_its_bone_is_absent() -> None:
    without_neck = [
        (name, "上半身" if parent == "首" else parent, head, vertices)
        for name, parent, head, vertices in rows()
        if name != "首"
    ]
    bone_map = propose_bone_map(skeleton(without_neck))
    assert bone_map.bone_of(CanonicalJoint.NECK) is None
    assert len(bone_map.joints) == len(CanonicalJoint) - 1
