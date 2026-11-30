"""The distances and eigenvalues the static checks rely on, against brute force and numpy."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rig2sim.core import geometry as g

coordinate = st.floats(-1.0, 1.0)
point = st.tuples(coordinate, coordinate, coordinate)
SAMPLES = np.linspace(0.0, 1.0, 401)


def on_segment(start: g.Vector, end: g.Vector) -> np.ndarray:
    return np.array(start) + SAMPLES[:, None] * (np.array(end) - np.array(start))


@given(a0=point, a1=point, b0=point, b1=point)
@settings(max_examples=200, deadline=None)
def test_segment_distance_matches_brute_force(
    a0: g.Vector, a1: g.Vector, b0: g.Vector, b1: g.Vector
) -> None:
    a, b = on_segment(a0, a1), on_segment(b0, b1)
    brute = float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min())
    exact = g.segment_segment_distance(a0, a1, b0, b1)
    assert exact <= brute + 1e-9
    assert exact == pytest.approx(brute, abs=0.01)


@given(start=point, end=point, corner=point, size=point)
@settings(max_examples=200, deadline=None)
def test_segment_box_distance_matches_brute_force(
    start: g.Vector, end: g.Vector, corner: g.Vector, size: g.Vector
) -> None:
    low = corner
    high = g.add(corner, tuple(abs(value) + 0.01 for value in size))  # pyright: ignore[reportArgumentType]
    brute = min(g.point_box_distance(tuple(p), low, high) for p in on_segment(start, end))  # pyright: ignore[reportArgumentType]
    assert g.segment_box_distance(start, end, low, high) == pytest.approx(brute, abs=0.01)


def test_point_inside_a_box_is_a_negative_distance_to_its_nearest_face() -> None:
    assert g.point_box_distance((0.1, 0.0, 0.0), (-1, -1, -1), (1, 1, 1)) == pytest.approx(-0.9)
    assert g.point_box_distance((3.0, 0.0, 4.0), (-1, -1, -1), (1, 1, 1)) == pytest.approx(
        math.hypot(2, 3)
    )


def test_overlapping_boxes_are_a_negative_distance_along_their_smallest_overlap() -> None:
    assert g.box_box_distance((0, 0, 0), (1, 1, 1), (0.9, 0.5, 0.5), (2, 2, 2)) == pytest.approx(
        -0.1
    )
    assert g.box_box_distance((0, 0, 0), (1, 1, 1), (2, 0, 0), (3, 1, 1)) == pytest.approx(1.0)


NOT_TINY = st.floats(-2.0, 2.0).map(lambda x: x if abs(x) > 1e-100 else 0.0)
"""numpy is the oracle, and it is wrong when a squared entry is subnormal: for the matrix with
xz = 2 and yz = 8e-161, eigenvalues 2, 0 and -2 to 1e-160, eigvalsh returns 1.9985 and -1.9985."""


@given(values=st.lists(NOT_TINY, min_size=6, max_size=6))
@settings(max_examples=200, deadline=None)
def test_eigenvalues_match_numpy(values: list[float]) -> None:
    xx, yy, zz, xy, xz, yz = values
    matrix: g.Matrix = ((xx, xy, xz), (xy, yy, yz), (xz, yz, zz))
    expected = np.linalg.eigvalsh(np.array(matrix))
    assert g.symmetric_eigenvalues(matrix) == pytest.approx(tuple(expected), abs=1e-6)


def test_rotation_turns_by_the_right_hand_rule() -> None:
    turned = g.rotate((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), math.pi / 2)
    assert turned == pytest.approx((0.0, 1.0, 0.0))
