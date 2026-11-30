"""A Rollout: how it is recorded and chosen (M5, user, 2026-11-30), and how much of its
ReferenceMotion it covers (M4, user, 2026-11-30).

A Rollout is kept in the ReferenceMotion's own form, a MotionLoader .npz with the PhysicsProxySpec
hash in it (INV-09), so the two compare frame by frame. A pose is every Link's position relative
to the torso, turned so the torso faces +x: where the body stands and which way it faces do not
count. Two poses lie the mean Link distance apart.
"""

import math
from collections.abc import Sequence
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveInt, model_validator

from rig2sim.core import geometry as g
from rig2sim.core.motion import Clip
from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import UPRIGHT_MAX_TILT_RAD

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

ROLLOUT_CANDIDATE_ENVS: Final = 16
"""Envs a Rollout records at once, so that one can be chosen by ENV_CHOICE_RULE."""
INITIAL_STATE_RULE: Final = (
    "Every candidate env starts from the task's ReferenceMotion at time 0, in the pose and "
    "velocities the task's own reset takes from that time, on the nominal body, standing on the "
    "ground: the 0.15 m the task lifts the body by at a reset in training is left out."
)
ENV_CHOICE_RULE: Final = (
    "Of the candidate envs whose reference body stays at or above the task's termination height, "
    f"its up axis within {math.degrees(UPRIGHT_MAX_TILT_RAD):g} deg of the world's, at every "
    "control step, the one whose pushes added the most horizontal speed in total; ties go to the "
    "lowest index, so without pushes it is the first upright env."
)


def choose_env(upright: Sequence[bool], push_speed_totals_m_s: Sequence[float]) -> int | None:
    """ENV_CHOICE_RULE. None when no env stayed upright."""
    standing = [env for env, stood in enumerate(upright) if stood]
    if not standing:
        return None
    return max(standing, key=lambda env: (push_speed_totals_m_s[env], -env))


class Push(Frozen):
    step: NonNegativeInt
    """The control step before which the push was applied; frame `step` is the first after it."""
    speed_m_s: NonNegativeFloat
    direction_rad: float
    """Of the added horizontal velocity, from +x towards +y, in the proxy's world frame."""


class RolloutRecord(Frozen):
    """What chose a Rollout, beside its .npz. Written by sim/rollout.py."""

    task_id: str
    checkpoint: str
    spec_hash: str
    pushes_on: bool
    candidates: PositiveInt
    initial_state_rule: str
    env_choice_rule: str
    upright: tuple[bool, ...]
    push_speed_totals_m_s: tuple[NonNegativeFloat, ...]
    chosen_env: NonNegativeInt
    pushes: tuple[Push, ...]
    """The chosen env's."""

    @model_validator(mode="after")
    def _chosen_by_the_rule(self) -> "RolloutRecord":
        if len(self.upright) != self.candidates or len(self.push_speed_totals_m_s) != len(
            self.upright
        ):
            raise ValueError(f"{self.candidates} candidates, but not one result for each")
        if choose_env(self.upright, self.push_speed_totals_m_s) != self.chosen_env:
            raise ValueError(f"env {self.chosen_env} is not the one the rule chooses")
        if not self.pushes_on and self.pushes:
            raise ValueError("pushes in a Rollout without pushes")
        return self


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


class TrackingError(Frozen):
    """How far a Rollout is from its ReferenceMotion frame by frame, both from the clip's start
    (D1). AMP holds no phase with the clip, so its numbers say how far a Policy that only keeps
    the style ends up from the choreography."""

    frames: PositiveInt
    """Frames compared: the clip's from `first`, or its frame 1, to `stop` or the shorter clip's
    end."""
    mean_joint_error_rad: NonNegativeFloat
    """The absolute difference of DOF positions, averaged over the DOFs and the frames."""
    worst_frame_joint_error_rad: NonNegativeFloat
    """The largest one-frame average over the DOFs."""
    mean_root_drift_m: NonNegativeFloat
    """The horizontal distance between the two reference bodies, averaged over the frames."""
    largest_root_drift_m: NonNegativeFloat
    largest_root_drift_frame: NonNegativeInt
    final_root_drift_m: NonNegativeFloat
    mean_root_turn_rad: NonNegativeFloat
    """The angle between the two reference bodies' orientations, averaged over the frames."""


def tracking_error(
    reference: Clip, rollout: Clip, first: int = 0, stop: int | None = None
) -> TrackingError:
    """Over the ReferenceMotion's frames from `first` to `stop`, or to the shorter clip's end;
    the frame it names counts from `first`. A Rollout records the state after each control step,
    so its frame k is the clip's frame k + 1, and the clip's first frame, where it starts, has none.
    The two name their DOFs in different orders: the ReferenceMotion in the stock clip's, a
    Rollout in the articulation's."""
    if set(reference.dof_names) != set(rollout.dof_names) or reference.fps != rollout.fps:
        raise ValueError("the Rollout and the ReferenceMotion differ in DOFs or frame rate")
    start = max(first, 1)
    end = min(reference.frames, rollout.frames + 1, reference.frames if stop is None else stop)
    if end <= start:
        raise ValueError(f"no frames from {first} to {end}")
    frames = end - start
    theirs = reference.body_names.index(REFERENCE_BODY)
    ours = rollout.body_names.index(REFERENCE_BODY)
    order = [rollout.dof_names.index(name) for name in reference.dof_names]
    joint = np.abs(
        np.asarray(rollout.dof_positions[start - 1 : end - 1])[:, order]
        - np.asarray(reference.dof_positions[start:end])
    ).mean(axis=1)
    offsets = (
        np.asarray(rollout.body_positions[start - 1 : end - 1])[:, ours]
        - np.asarray(reference.body_positions[start:end])[:, theirs]
    )
    drift = np.linalg.norm(offsets[:, :2], axis=1)
    turns = [
        g.rotation_angle(
            reference.body_rotations[frame][theirs], rollout.body_rotations[frame - 1][ours]
        )
        for frame in range(start, end)
    ]
    return TrackingError(
        frames=frames,
        mean_joint_error_rad=float(joint.mean()),
        worst_frame_joint_error_rad=float(joint.max()),
        mean_root_drift_m=float(drift.mean()),
        largest_root_drift_m=float(drift.max()),
        largest_root_drift_frame=start - first + int(drift.argmax()),
        final_root_drift_m=float(drift[-1]),
        mean_root_turn_rad=float(np.mean(turns)),
    )
