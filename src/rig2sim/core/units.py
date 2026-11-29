"""INV-05: the one place where units, axes and quaternion order change.

Inside `core`, lengths are metres, the up axis is Z and quaternions are scalar last. A value of
one of the types below is already in that convention. Only the helpers in this module make such
values (tests/invariants/test_units_boundary.py), so data from another program has to pass
through one of them before `core` accepts it.

The PMX importer turns MMD units into metres, at the scale config/vodyanitsa.toml declares, and
the Y-up PMX axes into Blender's Z-up.
"""

import math
from collections.abc import Sequence
from typing import NewType

PositionM = NewType("PositionM", tuple[float, float, float])
"""A point in metres, Z-up."""

QuaternionXYZW = NewType("QuaternionXYZW", tuple[float, float, float, float])
"""A rotation as a unit quaternion, scalar last. Identity is (0, 0, 0, 1)."""


def position_from_blender(xyz: Sequence[float], scale_length: float) -> PositionM:
    """A point in Blender world space. Blender is Z-up, and one of its units is
    `scale_length` metres (`scene.unit_settings.scale_length`)."""
    x, y, z = xyz
    return PositionM((x * scale_length, y * scale_length, z * scale_length))


def quaternion_from_blender(wxyz: Sequence[float]) -> QuaternionXYZW:
    """A Blender quaternion, which is scalar first."""
    w, x, y, z = wxyz
    return QuaternionXYZW((x, y, z, w))


def radians_from_usd(degrees: float) -> float:
    """A UsdPhysics angle, such as a joint limit, which is in degrees."""
    return math.radians(degrees)


def usd_from_radians(radians: float) -> float:
    return math.degrees(radians)


def angular_gain_from_usd(per_degree: float) -> float:
    """A UsdPhysics angular drive stiffness or damping, which is per degree, as per radian."""
    return per_degree * 180 / math.pi


def usd_from_angular_gain(per_radian: float) -> float:
    return per_radian * math.pi / 180
