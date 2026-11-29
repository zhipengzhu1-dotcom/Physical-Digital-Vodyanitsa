"""Vectors, rotations and distances between Collider shapes, in plain Python. Metres, Z-up."""

import math
from collections.abc import Iterable

Vector = tuple[float, float, float]
Matrix = tuple[Vector, Vector, Vector]
"""Rows of a 3x3 matrix."""

ORIGIN: Vector = (0.0, 0.0, 0.0)


def add(a: Vector, b: Vector) -> Vector:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vector, b: Vector) -> Vector:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a: Vector, factor: float) -> Vector:
    return (a[0] * factor, a[1] * factor, a[2] * factor)


def dot(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vector, b: Vector) -> Vector:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a: Vector) -> float:
    return math.sqrt(dot(a, a))


def unit(a: Vector) -> Vector:
    length = norm(a)
    if length == 0:
        raise ValueError("a zero vector has no direction")
    return scale(a, 1 / length)


def mean(points: Iterable[Vector]) -> Vector:
    listed = list(points)
    return scale(
        (sum(p[0] for p in listed), sum(p[1] for p in listed), sum(p[2] for p in listed)),
        1 / len(listed),
    )


def rotate(point: Vector, axis: Vector, angle: float) -> Vector:
    """Rodrigues' rotation of `point` about the unit `axis` through the origin."""
    cos, sin = math.cos(angle), math.sin(angle)
    return add(
        add(scale(point, cos), scale(cross(axis, point), sin)),
        scale(axis, dot(axis, point) * (1 - cos)),
    )


def quantile(values: Iterable[float], fraction: float) -> float:
    """The value at `fraction` of the sorted values, by linear interpolation."""
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def point_segment_distance(point: Vector, start: Vector, end: Vector) -> float:
    return norm(sub(point, closest_on_segment(point, start, end)))


def closest_on_segment(point: Vector, start: Vector, end: Vector) -> Vector:
    along = sub(end, start)
    length_squared = dot(along, along)
    if length_squared == 0:
        return start
    t = min(1.0, max(0.0, dot(sub(point, start), along) / length_squared))
    return add(start, scale(along, t))


def segment_segment_distance(a0: Vector, a1: Vector, b0: Vector, b1: Vector) -> float:
    """Closest distance between two segments (Ericson, Real-Time Collision Detection, 5.1.9)."""
    d1, d2, r = sub(a1, a0), sub(b1, b0), sub(a0, b0)
    a, e, f = dot(d1, d1), dot(d2, d2), dot(d2, r)
    if a == 0 and e == 0:
        return norm(r)
    if a == 0:
        s, t = 0.0, min(1.0, max(0.0, f / e))
    else:
        c = dot(d1, r)
        if e == 0:
            s, t = min(1.0, max(0.0, -c / a)), 0.0
        else:
            b = dot(d1, d2)
            denominator = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / denominator)) if denominator != 0 else 0.0
            t = (b * s + f) / e
            if t < 0:
                s, t = min(1.0, max(0.0, -c / a)), 0.0
            elif t > 1:
                s, t = min(1.0, max(0.0, (b - c) / a)), 1.0
    return norm(sub(add(a0, scale(d1, s)), add(b0, scale(d2, t))))


def point_box_distance(point: Vector, low: Vector, high: Vector) -> float:
    """Distance from a point to an axis-aligned box. Negative inside: minus the depth to the
    nearest face."""
    outside = [max(low[i] - point[i], 0.0, point[i] - high[i]) for i in range(3)]
    if any(outside):
        return math.sqrt(sum(value * value for value in outside))
    return -min(min(point[i] - low[i], high[i] - point[i]) for i in range(3))


def segment_box_distance(start: Vector, end: Vector, low: Vector, high: Vector) -> float:
    """Smallest point-box distance along a segment. It is a convex function of the position on
    the segment, so a golden-section search finds its minimum."""
    golden = (math.sqrt(5) - 1) / 2

    def at(t: float) -> float:
        return point_box_distance(add(start, scale(sub(end, start), t)), low, high)

    a, b = 0.0, 1.0
    for _ in range(80):
        c, d = b - golden * (b - a), a + golden * (b - a)
        if at(c) < at(d):
            b = d
        else:
            a = c
    return min(at(0.0), at(1.0), at((a + b) / 2))


def box_box_distance(low_a: Vector, high_a: Vector, low_b: Vector, high_b: Vector) -> float:
    """Distance between two axis-aligned boxes. Negative when they overlap: minus the overlap
    along the axis where it is smallest."""
    gaps = [max(low_b[i] - high_a[i], low_a[i] - high_b[i]) for i in range(3)]
    if any(gap > 0 for gap in gaps):
        return math.sqrt(sum(max(gap, 0.0) ** 2 for gap in gaps))
    return max(gaps)


def symmetric_eigenvalues(matrix: Matrix) -> Vector:
    """Eigenvalues of a symmetric 3x3 matrix, smallest first (Smith's trigonometric method)."""
    (a, d, e), (_, b, f), (_, _, c) = matrix
    off = d * d + e * e + f * f
    if off == 0:
        low, middle, high = sorted((a, b, c))
        return (low, middle, high)
    q = (a + b + c) / 3
    p = math.sqrt(((a - q) ** 2 + (b - q) ** 2 + (c - q) ** 2 + 2 * off) / 6)
    scaled: Matrix = (
        ((a - q) / p, d / p, e / p),
        (d / p, (b - q) / p, f / p),
        (e / p, f / p, (c - q) / p),
    )
    half_determinant = determinant(scaled) / 2
    phi = math.acos(min(1.0, max(-1.0, half_determinant))) / 3
    high = q + 2 * p * math.cos(phi)
    low = q + 2 * p * math.cos(phi + 2 * math.pi / 3)
    return (low, 3 * q - high - low, high)


def determinant(m: Matrix) -> float:
    return dot(m[0], cross(m[1], m[2]))
