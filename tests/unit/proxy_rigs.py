"""Vertices for the synthetic VisualRig of visual_rigs.py, so the generator has a body to fit.

Each deforming bone gets points on a shape around it: rings around the limbs, a box for the
chest, a ball for the head and hands, and a box for each foot. The simulated hair gets points
too, which the generator has to leave out.
"""

import math

from visual_rigs import Row, rows, skeleton

from rig2sim.core.mesh import DominantVertices
from rig2sim.core.skeleton import VisualSkeleton

Point = tuple[float, float, float]


def _ring(start: Point, end: Point, radius: float, count: int = 60) -> list[Point]:
    """Points on a cylinder around the segment, which is close to vertical or horizontal."""
    axis = [e - s for s, e in zip(start, end, strict=True)]
    length = math.sqrt(sum(a * a for a in axis))
    u = [a / length for a in axis]
    helper = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
    v = _unit(_cross(u, helper))
    w = _cross(u, v)
    points: list[Point] = []
    for index in range(count):
        t = (index % 10 + 0.5) / 10
        angle = 2 * math.pi * (index // 10) / (count // 10) + index
        points.append(
            (
                start[0] + axis[0] * t + radius * (math.cos(angle) * v[0] + math.sin(angle) * w[0]),
                start[1] + axis[1] * t + radius * (math.cos(angle) * v[1] + math.sin(angle) * w[1]),
                start[2] + axis[2] * t + radius * (math.cos(angle) * v[2] + math.sin(angle) * w[2]),
            )
        )
    return points


def _ball(center: Point, radius: float, count: int = 60) -> list[Point]:
    golden = math.pi * (3 - math.sqrt(5))
    points: list[Point] = []
    for index in range(count):
        z = 1 - 2 * (index + 0.5) / count
        r = math.sqrt(1 - z * z)
        points.append(
            (
                center[0] + radius * r * math.cos(golden * index),
                center[1] + radius * r * math.sin(golden * index),
                center[2] + radius * z,
            )
        )
    return points


def _box(low: Point, high: Point, count: int = 6) -> list[Point]:
    return [
        tuple(
            lo + (hi - lo) * (k + 0.5) / count
            for lo, hi, k in zip(low, high, (i, j, m), strict=True)
        )  # pyright: ignore[reportReturnType]
        for i in range(count)
        for j in range(count)
        for m in range(count)
    ]


def _cross(a: list[float] | tuple[float, ...], b: tuple[float, ...] | list[float]) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _unit(a: list[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in a))
    return [x / length for x in a]


def posed(arm_drop_deg: float) -> list[Row]:
    """The synthetic rig with both arms lowered this far below horizontal, in the frontal plane,
    keeping their bone lengths."""
    placed = {name: head for name, _, head, _ in rows()}
    turned: dict[str, tuple[float, float, float]] = {}
    for side, sign in (("左", 1.0), ("右", -1.0)):
        shoulder = placed[f"{side}腕"]
        cos, sin = math.cos(math.radians(arm_drop_deg)), math.sin(math.radians(arm_drop_deg))
        reach = 0.0
        for start, end in ((f"{side}腕", f"{side}ひじ"), (f"{side}ひじ", f"{side}手首")):
            reach += math.dist(placed[start], placed[end])
            turned[end] = (shoulder[0] + sign * reach * cos, shoulder[1], shoulder[2] - reach * sin)
    return [
        (name, parent, turned.get(name, head), vertices) for name, parent, head, vertices in rows()
    ]


def body(
    *, limb_radius: float = 1.0, arm_drop_deg: float = 26.6
) -> tuple[VisualSkeleton, DominantVertices]:
    """The synthetic rig and its vertices. `limb_radius` scales the arms and legs, and
    `arm_drop_deg` lowers the arms from horizontal; the rig's own arms drop 26.6 deg."""
    rig = skeleton(posed(arm_drop_deg))
    head = {bone.name: bone.head for bone in rig.bones}
    by_bone: dict[str, list[Point]] = {
        "下半身": _ring((-0.12, 0.0, 0.97), (0.12, 0.0, 0.97), 0.07),
        "上半身": _box((-0.12, -0.08, 1.05), (0.12, 0.08, 1.27)),
        "首": _ring(head["首"], head["頭"], 0.04),
        "頭": _ball((0.0, 0.0, 1.5), 0.09),
        "髪1": _ball((0.0, 0.12, 1.4), 0.05),
        "髪2": _ball((0.0, 0.12, 1.25), 0.05),
    }
    for side in ("左", "右"):
        by_bone[f"{side}腕"] = _ring(head[f"{side}腕"], head[f"{side}ひじ"], 0.035 * limb_radius)
        by_bone[f"{side}ひじ"] = _ring(head[f"{side}ひじ"], head[f"{side}手首"], 0.03 * limb_radius)
        wrist = head[f"{side}手首"]
        elbow = head[f"{side}ひじ"]
        hand = [w + 0.3 * (w - e) for w, e in zip(wrist, elbow, strict=True)]
        by_bone[f"{side}手首"] = _ball((hand[0], hand[1], hand[2]), 0.035)
        by_bone[f"{side}足D"] = _ring(head[f"{side}足D"], head[f"{side}ひざD"], 0.05 * limb_radius)
        by_bone[f"{side}ひざD"] = _ring(
            head[f"{side}ひざD"], head[f"{side}足首D"], 0.035 * limb_radius
        )
        ankle = head[f"{side}足首D"]
        by_bone[f"{side}足首D"] = _box(
            (ankle[0] - 0.035, ankle[1] - 0.15, 0.002), (ankle[0] + 0.035, ankle[1] + 0.05, 0.08)
        )
    return rig, DominantVertices.model_validate({"by_bone": by_bone})
