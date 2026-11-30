"""INV-05: the boundary helpers put Blender data into metres and XYZW."""

import math

from rig2sim.core.units import (
    MOTION_LOADER_TO_XYZW,
    position_from_blender,
    quaternion_from_blender,
    quaternion_from_motion_loader,
)


def test_blender_identity_quaternion_becomes_scalar_last_identity() -> None:
    assert quaternion_from_blender((1.0, 0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0, 1.0)


def test_blender_quarter_turn_about_z_keeps_its_axis_and_angle() -> None:
    half = math.sqrt(0.5)
    assert quaternion_from_blender((half, 0.0, 0.0, half)) == (0.0, 0.0, half, half)


def test_blender_point_is_scaled_to_metres_and_stays_z_up() -> None:
    assert position_from_blender((1.0, -2.0, 3.0), 0.01) == (0.01, -0.02, 0.03)


def test_the_array_index_order_converts_motion_loader_quaternions_like_the_helper() -> None:
    wxyz = (0.9, 0.1, -0.3, 0.2)
    reordered = tuple(wxyz[i] for i in MOTION_LOADER_TO_XYZW)
    assert reordered == quaternion_from_motion_loader(wxyz) == (0.1, -0.3, 0.2, 0.9)
