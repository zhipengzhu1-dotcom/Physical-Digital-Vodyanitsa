"""Clip framing: a subject in mid-frame passes, one cut off by the frame edge does not."""

import numpy as np
from numpy.typing import NDArray

from rig2sim.core.clip import ClipFraming, judge_framing, measure_framing

FRAMES, HEIGHT, WIDTH = 20, 90, 160
SUBJECT = 12
"""Side of the square subject in pixels: 1% of the frame when all of it shows."""
SLIVER = 3
"""Rows of the subject that still show when the top edge of the frame cuts it off."""


def clip(tops: list[int], lefts: list[int], rows_showing: int = SUBJECT) -> NDArray[np.uint8]:
    """A still, textured floor with a bright subject at one position per frame."""
    floor = np.random.default_rng(0).integers(100, 140, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)
    frames = np.repeat(floor[np.newaxis], FRAMES, axis=0)
    for frame, top, left in zip(frames, tops, lefts, strict=True):
        frame[top : top + rows_showing, left : left + SUBJECT] = 250
    return frames


def across(start: int, stop: int) -> list[int]:
    return [round(value) for value in np.linspace(start, stop, FRAMES)]


def test_subject_moving_through_mid_frame_is_framed_in_every_frame() -> None:
    framing = measure_framing(clip(across(30, 50), across(20, 120)))
    assert framing == ClipFraming(frames=FRAMES, frames_with_subject=FRAMES, frames_framed=FRAMES)
    assert judge_framing(framing) == []


def test_subject_cut_off_by_the_top_edge_is_seen_but_not_framed() -> None:
    framing = measure_framing(clip([0] * FRAMES, across(20, 120), rows_showing=SLIVER))
    assert framing.frames_with_subject == FRAMES
    assert framing.frames_framed == 0
    assert len(judge_framing(framing)) == 1


def test_clip_in_which_nothing_moves_shows_no_subject() -> None:
    framing = measure_framing(clip([40] * FRAMES, [70] * FRAMES))
    assert framing.frames_with_subject == 0
    assert len(judge_framing(framing)) == 1


def test_blank_first_frame_is_not_taken_for_a_subject() -> None:
    frames = clip(across(30, 50), across(20, 120))
    frames[0] = 0
    framing = measure_framing(frames)
    assert framing.frames_with_subject == FRAMES - 1
    assert framing.frames_framed == FRAMES - 1
    assert judge_framing(framing) == []


def test_clip_framed_in_half_its_frames_is_refused() -> None:
    framed_half = clip(across(30, 50), across(20, 120))
    cut_off_half = clip([0] * FRAMES, across(20, 120), rows_showing=SLIVER)
    frames = np.concatenate([framed_half[: FRAMES // 2], cut_off_half[FRAMES // 2 :]])
    framing = measure_framing(frames)
    assert framing.frames_framed == FRAMES // 2
    assert len(judge_framing(framing)) == 1
