"""A small synthetic VisualRig with standard MMD bone names, for the intake tests.

It stands 1.6 m tall, faces -Y, and has what makes a real PMX awkward: leg deform bones that
copy the bones a motion drives, a control bone above everything, and a simulated hair chain.
"""

from typing import Any

from rig2sim.core.mesh import MeshStatistics
from rig2sim.core.skeleton import VisualSkeleton

Row = tuple[str, str | None, tuple[float, float, float], int]
"""Name, parent, head, and how many vertices the bone deforms."""

CENTRE: list[Row] = [
    ("全ての親", None, (0.0, 0.0, 0.0), 0),
    ("センター", "全ての親", (0.0, 0.0, 0.8), 0),
    ("下半身", "センター", (0.0, 0.0, 1.0), 300),
    ("上半身", "センター", (0.0, 0.0, 1.0), 500),
    ("首", "上半身", (0.0, 0.0, 1.3), 100),
    ("頭", "首", (0.0, 0.0, 1.4), 900),
    ("髪1", "頭", (0.0, 0.1, 1.5), 200),
    ("髪2", "髪1", (0.0, 0.1, 1.3), 150),
]
LEFT: list[Row] = [
    ("左腕", "上半身", (0.1, 0.0, 1.25), 80),
    ("左ひじ", "左腕", (0.3, 0.0, 1.15), 80),
    ("左手首", "左ひじ", (0.45, 0.0, 1.05), 60),
    ("左足", "下半身", (0.08, 0.0, 0.9), 0),
    ("左ひざ", "左足", (0.055, -0.01, 0.5), 0),
    ("左足首", "左ひざ", (0.03, 0.0, 0.1), 0),
    ("左足D", "下半身", (0.08, 0.0, 0.9), 120),
    ("左ひざD", "左足D", (0.055, -0.01, 0.5), 120),
    ("左足首D", "左ひざD", (0.03, 0.0, 0.1), 90),
]
COPIES = {"足D": "足", "ひざD": "ひざ", "足首D": "足首"}
SIMULATED = {"髪1"}
SOLE_HEIGHT = 0.002
TOP = 1.6


def rows() -> list[Row]:
    """Every bone of the rig: the centre line, the left side, and its mirror image."""
    right = [
        (name.replace("左", "右"), parent and parent.replace("左", "右"), (-x, y, z), vertices)
        for name, parent, (x, y, z), vertices in LEFT
    ]
    return [*CENTRE, *LEFT, *right]


def skeleton(bones: list[Row] | None = None) -> VisualSkeleton:
    return VisualSkeleton.model_validate(
        {
            "source": "assets/source/synthetic/rig.pmx",
            "source_sha256": "0" * 64,
            "blender": "5.2.3",
            "importer": "MMD Tools 4.5.14",
            "bones": [_bone(row) for row in (rows() if bones is None else bones)],
        }
    )


def _bone(row: Row) -> dict[str, Any]:
    name, parent, (x, y, z), _ = row
    side, base = name[0], name[1:]
    return {
        "name": name,
        "parent": parent,
        "head": (x, y, z),
        "tail": (x, y, z - 0.1),
        "rotation": (0.0, 0.0, 0.0, 1.0),
        "deform": True,
        "copies": (
            {"bone": side + COPIES[base], "influence": 1.0, "rotation": True, "location": False}
            if base in COPIES
            else None
        ),
        "simulated": name in SIMULATED,
    }


def mesh(
    bones: list[Row] | None = None, *, sole_height: float = SOLE_HEIGHT, top: float = TOP
) -> MeshStatistics:
    """Every deforming bone moves the vertices from 10 cm below its head up to its head. The
    ankle deform bones reach down to the soles."""
    deformation: dict[str, Any] = {}
    for name, _, (x, y, z), vertices in rows() if bones is None else bones:
        if vertices == 0:
            continue
        low = sole_height if name.endswith("足首D") else z - 0.1
        deformation[name] = {"vertices": vertices, "low": (x, y, low), "high": (x, y, z)}
    return MeshStatistics.model_validate(
        {
            "meshes": 1,
            "vertices": 3000,
            "faces": 2800,
            "triangles": 5600,
            "materials": 4,
            "low": (-0.5, -0.1, sole_height),
            "high": (0.5, 0.2, top),
            "unweighted_vertices": 0,
            "deformation": deformation,
        }
    )
