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
from typing import Final, NewType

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


MOTION_LOADER_TO_XYZW: Final = (1, 2, 3, 0)
"""The index order that turns MotionLoader quaternions, scalar first, into scalar last along an
array's last axis: `rotations[..., MOTION_LOADER_TO_XYZW]`. For the Isaac Lab task, which loads a
whole clip at once; `quaternion_from_motion_loader` is the same for one quaternion."""


def quaternion_from_motion_loader(wxyz: Sequence[float]) -> QuaternionXYZW:
    """A body rotation in an Isaac Lab MotionLoader .npz, which is scalar first. Confirmed for
    Isaac Lab 3.0 on the stock dance clip: forward kinematics of its DOF values matches its body
    rotations within 0.05 deg read scalar first, and not at all read scalar last."""
    w, x, y, z = wxyz
    return QuaternionXYZW((x, y, z, w))


def motion_loader_from_quaternion(xyzw: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, z, w = xyzw
    return (w, x, y, z)


def blender_from_quaternion(xyzw: Sequence[float]) -> tuple[float, float, float, float]:
    """A rotation for Blender, which takes quaternions scalar first."""
    x, y, z, w = xyzw
    return (w, x, y, z)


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
