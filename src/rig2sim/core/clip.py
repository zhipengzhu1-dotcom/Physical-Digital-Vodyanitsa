"""Whether a recorded clip keeps its moving subject in frame."""

import numpy as np
from numpy.typing import NDArray
from pydantic import NonNegativeInt, PositiveInt

from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    CLIP_BORDER_FRACTION,
    CLIP_MAX_SUBJECT_SHARE_IN_BORDER,
    CLIP_MIN_FRAMED_FRACTION,
    CLIP_SUBJECT_MAX_FRAME_FRACTION,
    CLIP_SUBJECT_MIN_CHANGE,
    CLIP_SUBJECT_MIN_FRAME_FRACTION,
)


class ClipFraming(Frozen):
    """What `measure_framing` found in the frames of a clip."""

    frames: PositiveInt
    """Frames looked at."""
    frames_with_subject: NonNegativeInt
    """Frames where a plausible share of pixels differs from the still background."""
    frames_framed: NonNegativeInt
    """Frames where that subject is present and clear of the frame border."""


def measure_framing(frames: NDArray[np.uint8]) -> ClipFraming:
    """Find the moving subject in `frames` (time, height, width, colour) and where it sits.

    The background is each pixel's median over time, so this needs a still camera and a subject
    that moves. A subject cut off by the frame edge has much of itself in the border band. A
    frame that differs almost everywhere, such as a blank first frame, shows no subject.
    """
    background = np.rint(np.median(frames, axis=0)).astype(np.int16)
    moved = np.abs(frames.astype(np.int16) - background).max(axis=-1) > CLIP_SUBJECT_MIN_CHANGE
    height, width = moved.shape[1:]
    band_h, band_w = round(height * CLIP_BORDER_FRACTION), round(width * CLIP_BORDER_FRACTION)
    subject_pixels = moved.sum(axis=(1, 2))
    clear_pixels = moved[:, band_h : height - band_h, band_w : width - band_w].sum(axis=(1, 2))
    share_of_frame = subject_pixels / (height * width)
    present = (share_of_frame >= CLIP_SUBJECT_MIN_FRAME_FRACTION) & (
        share_of_frame <= CLIP_SUBJECT_MAX_FRAME_FRACTION
    )
    framed = present & (clear_pixels >= (1 - CLIP_MAX_SUBJECT_SHARE_IN_BORDER) * subject_pixels)
    return ClipFraming(
        frames=len(frames),
        frames_with_subject=int(present.sum()),
        frames_framed=int(framed.sum()),
    )


def judge_framing(framing: ClipFraming) -> list[str]:
    """Why a clip does not frame its subject. Empty when it does."""
    if framing.frames_framed >= CLIP_MIN_FRAMED_FRACTION * framing.frames:
        return []
    return [
        f"the clip keeps its subject in frame in {framing.frames_framed} of {framing.frames} "
        f"frames looked at ({framing.frames_with_subject} show a subject at all); "
        f"{CLIP_MIN_FRAMED_FRACTION:.0%} are needed"
    ]
