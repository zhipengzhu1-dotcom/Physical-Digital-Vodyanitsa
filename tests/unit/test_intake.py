"""Intake: the validators, and the class every bone of a VisualRig gets."""

from typing import Any

from hypothesis import given
from hypothesis import strategies as st
from visual_rigs import Row, mesh, rows, skeleton

from rig2sim.core.bone_map import BoneMap, CanonicalJoint, propose_bone_map
from rig2sim.core.intake import (
    BoneKind,
    ClassifiedBone,
    classify_bones,
    missing_limb_joints,
    render_report,
    validate_intake,
)
from rig2sim.core.mesh import MeshStatistics
from rig2sim.core.skeleton import VisualSkeleton

JOINTS_MAPPED = "every CanonicalJoint mapped"
SYMMETRIC = "left and right sides symmetric"
HEIGHT = "standing height plausible"
FEET = "feet on the ground plane"
ACCOUNTED_FOR = "every bone classified, none left behind"


def failures(bones: list[Row] | None = None, **mesh_changes: float) -> dict[str, tuple[str, ...]]:
    """The failing checks of the synthetic rig, by check name."""
    rig = skeleton(bones)
    checks = validate_intake(rig, mesh(bones, **mesh_changes), propose_bone_map(rig))
    return {check.name: check.failures for check in checks if check.failures}


def moved(name: str, dx: float) -> list[Row]:
    return [
        (bone, parent, (x + dx, y, z), vertices)
        if bone == name
        else (bone, parent, (x, y, z), vertices)
        for bone, parent, (x, y, z), vertices in rows()
    ]


def classes() -> dict[str, ClassifiedBone]:
    rig = skeleton()
    return {entry.bone: entry for entry in classify_bones(rig, mesh(), propose_bone_map(rig))}


def test_standard_humanoid_passes_every_check() -> None:
    assert failures() == {}


def test_rig_with_no_leg_bones_is_missing_six_limb_joints() -> None:
    legless = [row for row in rows() if "足" not in row[0] and "ひざ" not in row[0]]
    assert missing_limb_joints(propose_bone_map(skeleton(legless))) == [
        CanonicalJoint.LEFT_HIP,
        CanonicalJoint.LEFT_KNEE,
        CanonicalJoint.LEFT_ANKLE,
        CanonicalJoint.RIGHT_HIP,
        CanonicalJoint.RIGHT_KNEE,
        CanonicalJoint.RIGHT_ANKLE,
    ]
    found = failures(legless)
    assert len(found[JOINTS_MAPPED]) == 6
    assert found[FEET] == ("no vertex moves with left_ankle", "no vertex moves with right_ankle")


def test_standard_humanoid_is_missing_no_limb_joint() -> None:
    assert missing_limb_joints(propose_bone_map(skeleton())) == []


def test_limb_joint_off_its_mirror_image_fails_symmetry() -> None:
    found = failures(moved("左ひじ", dx=0.005))
    assert found.keys() == {SYMMETRIC}
    assert found[SYMMETRIC] == ("left_elbow and right_elbow differ by 5.00 mm after mirroring",)


def test_centre_joint_off_the_centre_plane_fails_symmetry() -> None:
    found = failures(moved("首", dx=0.005))
    assert found[SYMMETRIC] == ("neck is 5.00 mm off the centre plane",)


def test_rig_left_in_mmd_units_fails_the_height_check() -> None:
    assert failures(top=1.6 / 0.08).keys() == {HEIGHT}


def test_rig_left_y_up_fails_the_height_check() -> None:
    """Its height along Z is then its depth."""
    assert failures(top=0.2).keys() == {HEIGHT}


def test_feet_above_the_ground_fail() -> None:
    assert len(failures(sole_height=0.05)[FEET]) == 2


def test_feet_below_the_ground_fail() -> None:
    assert len(failures(sole_height=-0.05)[FEET]) == 2


def test_bone_in_the_map_is_a_canonical_joint() -> None:
    entry = classes()["左ひざ"]
    assert entry.kind is BoneKind.CANONICAL_JOINT
    assert entry.moves_with is CanonicalJoint.LEFT_KNEE


def test_deform_bone_that_copies_a_mapped_bone_moves_with_its_joint() -> None:
    entry = classes()["左足首D"]
    assert entry.kind is BoneKind.IGNORED
    assert entry.moves_with is CanonicalJoint.LEFT_ANKLE
    assert entry.note == "deform bone outside the BoneMap; copies 左足首 x1"


def test_bone_outside_the_map_moves_with_the_joint_above_it() -> None:
    assert classes()["頭"].moves_with is CanonicalJoint.NECK
    assert classes()["右手首"].moves_with is CanonicalJoint.RIGHT_ELBOW


def test_simulated_bone_and_what_hangs_from_it_are_secondary_motion() -> None:
    simulated, hanging = classes()["髪1"], classes()["髪2"]
    assert simulated.kind is hanging.kind is BoneKind.SECONDARY_MOTION
    assert simulated.moves_with is hanging.moves_with is CanonicalJoint.NECK
    assert hanging.note == "hangs from simulated bone 髪1"


def test_control_bone_above_every_joint_is_ignored_without_failing() -> None:
    entry = classes()["センター"]
    assert entry.kind is BoneKind.IGNORED
    assert entry.moves_with is None
    assert entry.note == "deforms no vertex"


def test_deform_bone_that_no_joint_carries_fails() -> None:
    stray: Row = ("飾り", "全ての親", (0.3, 0.0, 1.0), 40)
    assert failures([*rows(), stray]) == {
        ACCOUNTED_FOR: ("飾り deforms 40 vertices and moves with no CanonicalJoint",)
    }


def test_bone_map_that_names_a_bone_the_rig_lacks_fails() -> None:
    rig = skeleton()
    joints = {bone: joint for bone, joint in propose_bone_map(rig).joints.items() if bone != "首"}
    checks = validate_intake(rig, mesh(), BoneMap(joints={**joints, "くび": CanonicalJoint.NECK}))
    assert checks[0].failures == ("the BoneMap names くび, which the VisualRig does not have",)


def test_mesh_statistics_that_name_a_bone_the_rig_lacks_fail() -> None:
    rig = skeleton()
    stray: Row = ("飾り", "頭", (0.0, 0.0, 1.5), 40)
    checks = validate_intake(rig, mesh([*rows(), stray]), propose_bone_map(rig))
    assert checks[-1].failures == (
        "the mesh statistics name 飾り, which the VisualRig does not have",
    )


def test_report_has_a_row_for_every_bone_and_names_every_failure() -> None:
    bones = moved("左ひじ", dx=0.005)
    rig, statistics = skeleton(bones), mesh(bones)
    bone_map = propose_bone_map(rig)
    report = render_report(rig, statistics, bone_map, validate_intake(rig, statistics, bone_map))
    table = report.split("## Classification of every bone")[1]
    assert table.count("\n| ") == len(rig.bones) + 2
    for bone in rig.bones:
        assert f"\n| {bone.name} | " in table
    assert "left_elbow and right_elbow differ by 5.00 mm after mirroring" in report


@st.composite
def any_rig(draw: st.DrawFn) -> tuple[VisualSkeleton, MeshStatistics, BoneMap]:
    """Any forest of bones, with arbitrary copies, simulated flags, weights and BoneMap."""
    count = draw(st.integers(1, 24))
    names = [f"bone{index}" for index in range(count)]
    bones: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        copied = draw(st.none() | st.sampled_from(names))
        bones.append(
            {
                "name": name,
                "parent": draw(st.none() | st.sampled_from(names[:index])) if index else None,
                "head": (0.0, 0.0, 0.0),
                "tail": (0.0, 0.0, 0.1),
                "rotation": (0.0, 0.0, 0.0, 1.0),
                "deform": draw(st.booleans()),
                "copies": copied
                and {
                    "bone": copied,
                    "influence": draw(st.sampled_from([1.0, 0.5, -1.0])),
                    "rotation": draw(st.booleans()),
                    "location": False,
                },
                "simulated": draw(st.booleans()),
            }
        )
    rig = VisualSkeleton.model_validate(
        {
            "source": "assets/source/synthetic/rig.pmx",
            "source_sha256": "0" * 64,
            "blender": "5.2.3",
            "importer": "none",
            "bones": bones,
        }
    )
    weighted = draw(st.lists(st.sampled_from(names), unique=True))
    point = (0.0, 0.0, 0.0)
    statistics = MeshStatistics.model_validate(
        {
            "meshes": 1,
            "vertices": 10,
            "faces": 10,
            "triangles": 10,
            "materials": 0,
            "low": point,
            "high": point,
            "unweighted_vertices": 0,
            "deformation": {
                name: {"vertices": 1, "low": point, "high": point} for name in weighted
            },
        }
    )
    mapped = draw(st.lists(st.sampled_from(names), unique=True, max_size=len(CanonicalJoint)))
    return rig, statistics, BoneMap(joints=dict(zip(mapped, CanonicalJoint, strict=False)))


@given(any_rig())
def test_every_bone_of_any_rig_gets_exactly_one_class(
    rig: tuple[VisualSkeleton, MeshStatistics, BoneMap],
) -> None:
    visual_skeleton, statistics, bone_map = rig
    classified = classify_bones(visual_skeleton, statistics, bone_map)
    assert [entry.bone for entry in classified] == [bone.name for bone in visual_skeleton.bones]
    for entry in classified:
        joint = bone_map.joints.get(entry.bone)
        assert (entry.kind is BoneKind.CANONICAL_JOINT) == (joint is not None)
        if joint is not None:
            assert entry.moves_with is joint
