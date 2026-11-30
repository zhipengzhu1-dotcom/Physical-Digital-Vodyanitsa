"""How much of its ReferenceMotion a Rollout covers (M4, user, 2026-11-30).

A Rollout is kept in the ReferenceMotion's own form, a MotionLoader .npz with the PhysicsProxySpec
hash in it (INV-09), so the two compare frame by frame. A pose is every Link's position relative
to the torso, turned so the torso faces +x: where the body stands and which way it faces do not
count. Two poses lie the mean Link distance apart.
"""

import math
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from rig2sim.core import geometry as g
from rig2sim.core.motion import Clip
from rig2sim.core.stack import Frozen

ROLLOUT_SECONDS: Final = 10.0
REFERENCE_BODY: Final = "torso"
COVERAGE_DISTANCE_M: Final = 0.10
"""A ReferenceMotion frame is covered when a Rollout pose lies within this of it. Guessed: about
a hand's width per Link on average."""
REPORTED_DISTANCES_M: Final = (0.05, 0.10, 0.15, 0.20)
WINDOW_S: Final = 1.0
"""The clip is cut into windows this long to count how much of it the Rollout passes."""
BACKWARD_JUMP_S: Final = 1 / 3
"""A matched Rollout frame whose nearest ReferenceMotion frame lies this much earlier in the clip
than the last matched one's jumps back: the Rollout started a stretch of the clip again."""

Verdict = Literal["moves through the clip", "loops a fragment", "neither", "too few matches"]


class Coverage(Frozen):
    distance_m: float
    reference_frames: int
    rollout_frames: int
    covered_share: float
    """Of the ReferenceMotion's frames, those with a Rollout pose within `distance_m`."""
    matched_share: float
    """Of the Rollout's frames, those within `distance_m` of some ReferenceMotion frame."""
    nearest_frames: tuple[int, ...]
    """For each Rollout frame, the nearest ReferenceMotion frame."""
    nearest_distances_m: tuple[float, ...]
    windows_visited: int
    """Distinct WINDOW_S windows of the clip that matched Rollout frames fall in."""
    backward_jumps: int
    """Matched Rollout frames whose nearest ReferenceMotion frame jumps back by BACKWARD_JUMP_S
    or more from the last matched one's."""
    verdict: Verdict


def local_poses(clip: Clip, body_names: tuple[str, ...]) -> NDArray[np.float64]:
    """Frames x Links x 3: each Link relative to the torso, turned to face the torso's +x."""
    index = [clip.body_names.index(name) for name in body_names]
    root = clip.body_names.index(REFERENCE_BODY)
    positions = np.asarray(clip.body_positions, dtype=np.float64)[:, index]
    origins = np.asarray(clip.body_positions, dtype=np.float64)[:, root]
    headings = np.array(
        [
            math.atan2(forward[1], forward[0])
            for forward in (
                g.rotate_by(frame[root], (1.0, 0.0, 0.0)) for frame in clip.body_rotations
            )
        ]
    )
    cos, sin = np.cos(-headings)[:, None], np.sin(-headings)[:, None]
    relative = positions - origins[:, None, :]
    x, y = relative[..., 0], relative[..., 1]
    return np.stack([cos * x - sin * y, sin * x + cos * y, relative[..., 2]], axis=-1)


def coverage(reference: Clip, rollout: Clip, distance_m: float) -> Coverage:
    names = tuple(name for name in reference.body_names if name in rollout.body_names)
    ours = local_poses(reference, names)
    theirs = local_poses(rollout, names)
    distances = np.linalg.norm(ours[:, None] - theirs[None], axis=-1).mean(axis=-1)
    nearest = distances.argmin(axis=0)
    nearest_distance = distances.min(axis=0)
    matched = nearest_distance <= distance_m
    path = nearest[matched]
    windows = {int(frame) // max(1, round(WINDOW_S * reference.fps)) for frame in path}
    jumps = int((np.diff(path) <= -BACKWARD_JUMP_S * reference.fps).sum())
    return Coverage(
        distance_m=distance_m,
        reference_frames=reference.frames,
        rollout_frames=rollout.frames,
        covered_share=float((distances.min(axis=1) <= distance_m).mean()),
        matched_share=float(matched.mean()),
        nearest_frames=tuple(int(frame) for frame in nearest),
        nearest_distances_m=tuple(float(value) for value in nearest_distance),
        windows_visited=len(windows),
        backward_jumps=jumps,
        verdict=_verdict(float(matched.mean()), len(windows), jumps, rollout.frames, rollout.fps),
    )


def _verdict(matched_share: float, visited: int, jumps: int, frames: int, fps: int) -> Verdict:
    """Moving through: the matched frames visit at least half the windows the Rollout's length
    could pass at the clip's pace, and jump back at most once. Looping: they visit at most a
    quarter of them and jump back at least twice. Under a fifth of the Rollout matched is too few
    to say."""
    if matched_share < 0.2:
        return "too few matches"
    reachable = frames / fps / WINDOW_S
    if visited >= reachable / 2 and jumps <= 1:
        return "moves through the clip"
    if visited <= reachable / 4 and jumps >= 2:
        return "loops a fragment"
    return "neither"
