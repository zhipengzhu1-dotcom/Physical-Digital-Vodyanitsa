"""VisualSkeleton refuses bones that do not form trees."""

from typing import Any

import pytest
from pydantic import ValidationError

from rig2sim.core.skeleton import VisualSkeleton


def bone(name: str, parent: str | None = None, **changes: Any) -> dict[str, Any]:
    return {
        "name": name,
        "parent": parent,
        "head": (0.0, 0.0, 0.0),
        "tail": (0.0, 0.0, 0.1),
        "rotation": (0.0, 0.0, 0.0, 1.0),
        "deform": True,
        "copies": None,
        "simulated": False,
    } | changes


def skeleton(*bones: dict[str, Any]) -> VisualSkeleton:
    return VisualSkeleton.model_validate(
        {
            "source": "assets/source/synthetic/rig.pmx",
            "source_sha256": "0" * 64,
            "blender": "5.2.3",
            "importer": "none",
            "bones": bones,
        }
    )


def test_skeleton_of_parents_and_children_is_accepted() -> None:
    assert len(skeleton(bone("root"), bone("spine", "root"), bone("head", "spine")).bones) == 3


def test_two_bones_with_one_name_are_refused() -> None:
    with pytest.raises(ValidationError, match="two bones share a name"):
        skeleton(bone("root"), bone("root"))


def test_parent_that_is_not_a_bone_is_refused() -> None:
    with pytest.raises(ValidationError, match="ghost is named as a parent and is not a bone"):
        skeleton(bone("root", "ghost"))


def test_bone_that_is_its_own_ancestor_is_refused() -> None:
    with pytest.raises(ValidationError, match="is its own ancestor"):
        skeleton(bone("a", "b"), bone("b", "a"))


def test_copy_of_a_bone_that_does_not_exist_is_refused() -> None:
    copies = {"bone": "ghost", "influence": 1.0, "rotation": True, "location": False}
    with pytest.raises(ValidationError, match="root copies ghost, which is not a bone"):
        skeleton(bone("root", copies=copies))


def test_rotation_that_is_not_a_unit_quaternion_is_refused() -> None:
    with pytest.raises(ValidationError, match="is not a unit quaternion"):
        skeleton(bone("root", rotation=(0.0, 0.0, 0.0, 2.0)))


def test_skeleton_without_bones_is_refused() -> None:
    with pytest.raises(ValidationError):
        skeleton()
