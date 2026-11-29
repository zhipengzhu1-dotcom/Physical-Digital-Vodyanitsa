"""C3: Isaac Lab 3.0 API only. Catches the 2.x method names that ruff's banned-api cannot match.

Isaac Lab 3.0 split every write_*_to_sim method into write_*_to_sim_index and
write_*_to_sim_mask (docs/source/isaaclab/migrating.rst at the pinned commit). The 2.x names
still forward with a DeprecationWarning, so only a check on the source catches them.
InteractiveScene.write_data_to_sim is not one of them: 3.0 keeps it, and its own DirectRLEnv
calls it.
"""

import ast
import re
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src"
ISAACLAB_2_WRITE_METHOD = re.compile(r"^write_(?!data_to_sim$)\w+_to_sim$")


def isaaclab_2_write_calls(source: str) -> list[str]:
    return [
        node.attr
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute) and ISAACLAB_2_WRITE_METHOD.match(node.attr)
    ]


def test_check_tells_the_2x_method_from_its_3_0_replacements() -> None:
    assert isaaclab_2_write_calls("robot.write_root_pose_to_sim(pose, ids)") == [
        "write_root_pose_to_sim"
    ]
    assert (
        isaaclab_2_write_calls("robot.write_root_pose_to_sim_index(root_pose=p, env_ids=i)") == []
    )
    assert (
        isaaclab_2_write_calls("robot.write_root_pose_to_sim_mask(root_pose=p, env_mask=m)") == []
    )
    assert isaaclab_2_write_calls("scene.write_data_to_sim()") == []


def test_source_uses_no_isaaclab_2_write_method() -> None:
    found = {
        path.relative_to(SOURCE_ROOT).as_posix(): calls
        for path in sorted(SOURCE_ROOT.rglob("*.py"))
        if (calls := isaaclab_2_write_calls(path.read_text(encoding="utf-8")))
    }
    assert found == {}
