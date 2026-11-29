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


Quaternion = tuple[float, float, float, float]
"""A rotation as a unit quaternion, scalar last, as everywhere in core. Identity is (0, 0, 0, 1)."""
IDENTITY: Quaternion = (0.0, 0.0, 0.0, 1.0)

Pose = tuple[Vector, Quaternion]
"""Where a frame sits: its origin, and the rotation from its axes to the parent frame's."""


def quat_multiply(a: Quaternion, b: Quaternion) -> Quaternion:
    """The rotation `b`, then `a`."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def conjugate(q: Quaternion) -> Quaternion:
    return (-q[0], -q[1], -q[2], q[3])


def rotate_by(q: Quaternion, v: Vector) -> Vector:
    axis = (q[0], q[1], q[2])
    twice = scale(cross(axis, v), 2)
    return add(add(v, scale(twice, q[3])), cross(axis, twice))


def from_rotation_vector(v: Vector) -> Quaternion:
    """The rotation by |v| about v. PhysX reads a spherical joint's three DOF positions this way:
    as the components of one rotation vector, not as three angles turned in sequence."""
    angle = norm(v)
    half = 0.5 if angle < 1e-12 else math.sin(angle / 2) / angle
    return (v[0] * half, v[1] * half, v[2] * half, math.cos(angle / 2))


def rotation_vector(q: Quaternion) -> Vector:
    """The inverse of `from_rotation_vector`, for the shorter of the two turns: at most pi."""
    x, y, z, w = q if q[3] >= 0 else (-q[0], -q[1], -q[2], -q[3])
    sine = norm((x, y, z))
    if sine < 1e-12:
        return (2 * x, 2 * y, 2 * z)
    return scale((x, y, z), 2 * math.atan2(sine, w) / sine)


def from_axis_angle(axis: Vector, angle: float) -> Quaternion:
    return from_rotation_vector(scale(unit(axis), angle))


def between(a: Vector, b: Vector) -> Quaternion:
    """The smallest rotation that turns direction `a` onto direction `b`."""
    a, b = unit(a), unit(b)
    cosine = dot(a, b)
    if cosine < -1 + 1e-12:
        helper = (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0)
        return from_axis_angle(cross(a, helper), math.pi)
    axis = cross(a, b)
    q = (axis[0], axis[1], axis[2], 1 + cosine)
    length = math.sqrt(sum(value * value for value in q))
    return (q[0] / length, q[1] / length, q[2] / length, q[3] / length)


def rotation_angle(a: Quaternion, b: Quaternion) -> float:
    """The angle of the turn from rotation `a` to rotation `b`. From the turn's sine and cosine,
    which keeps small angles exact; the arccosine of a dot product near 1 turns float32
    rounding into hundredths of a degree."""
    x, y, z, w = quat_multiply(conjugate(a), b)
    return 2 * math.atan2(math.sqrt(x * x + y * y + z * z), abs(w))


def transform(pose: Pose, point: Vector) -> Vector:
    return add(pose[0], rotate_by(pose[1], point))


def compose(outer: Pose, inner: Pose) -> Pose:
    """The pose `inner`, given in the frame `outer` describes."""
    return transform(outer, inner[0]), quat_multiply(outer[1], inner[1])


def inverse(pose: Pose) -> Pose:
    rotation = conjugate(pose[1])
    return scale(rotate_by(rotation, pose[0]), -1), rotation


def box_box_separation(
    half_a: Vector, half_b: Vector, center_b: Vector, rotation_b: Quaternion
) -> float:
    """Separating-axis test of two boxes, the second given in the first's frame. The largest
    separation along the 15 candidate axes: positive when apart, a lower bound on their
    distance; otherwise minus the depth of the overlap along the axis where it is smallest."""
    if rotation_angle(rotation_b, IDENTITY) < 1e-9:
        return box_box_distance(
            scale(half_a, -1), half_a, sub(center_b, half_b), add(center_b, half_b)
        )
    frame_a = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    frame_b = tuple(rotate_by(rotation_b, axis) for axis in frame_a)
    candidates = [*frame_a, *frame_b, *(cross(a, b) for a in frame_a for b in frame_b)]
    separations: list[float] = []
    for candidate in candidates:
        if norm(candidate) < 1e-9:
            continue
        axis = unit(candidate)
        reach_a = sum(h * abs(dot(e, axis)) for h, e in zip(half_a, frame_a, strict=True))
        reach_b = sum(h * abs(dot(e, axis)) for h, e in zip(half_b, frame_b, strict=True))
        separations.append(abs(dot(center_b, axis)) - reach_a - reach_b)
    return max(separations)
