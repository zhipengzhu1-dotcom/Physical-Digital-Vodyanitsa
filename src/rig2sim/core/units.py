"""INV-05: the one place where units, axes and quaternion order change.

Inside `core`, lengths are metres, the up axis is Z and quaternions are scalar last. A value of
one of the types below is already in that convention. Only the helpers in this module make such
values (tests/invariants/test_units_boundary.py), so data from another program has to pass
through one of them before `core` accepts it.
"""

from collections.abc import Sequence
from typing import Final, NewType

PositionM = NewType("PositionM", tuple[float, float, float])
"""A point in metres, Z-up."""

QuaternionXYZW = NewType("QuaternionXYZW", tuple[float, float, float, float])
"""A rotation as a unit quaternion, scalar last. Identity is (0, 0, 0, 1)."""

METRES_PER_MMD_UNIT: Final = 0.08
"""PMX lengths are in MMD units, which have no fixed size. 0.08 m is the convention: it is the
scale MMD Tools imports with by default, and at it the Vodyanitsa VisualRig stands 1.58 m tall.
The importer applies it, and turns the Y-up PMX axes into Blender's Z-up, while it loads."""


def position_from_blender(xyz: Sequence[float], scale_length: float) -> PositionM:
    """A point in Blender world space. Blender is Z-up, and one of its units is
    `scale_length` metres (`scene.unit_settings.scale_length`)."""
    x, y, z = xyz
    return PositionM((x * scale_length, y * scale_length, z * scale_length))


def quaternion_from_blender(wxyz: Sequence[float]) -> QuaternionXYZW:
    """A Blender quaternion, which is scalar first."""
    w, x, y, z = wxyz
    return QuaternionXYZW((x, y, z, w))
