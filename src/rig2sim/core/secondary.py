"""SecondaryMotion: the SourceAsset's own rigid bodies, built and simulated by MMD Tools over the
Bake (M5, D3). blender/bake.py records the pose of every rigid body in every frame, lead-in
included, and the frame and limits of every joint. A chain is a set of dynamic rigid bodies its
joints connect; it hangs from the bodies that follow bones. This judges each chain over the clip's
frames, after the lead-in. It explodes when a body leaves the numbers or moves too fast, or when a
joint lets its two bodies past the joint's own limits by more than a margin (user, 2026-11-30). It
passes through the body when a body's centre goes deeper into a PhysicsProxy Collider than it sat
at rest, in the lead-in's first frame. The thresholds are guessed (core/thresholds.py), so a chain
is reported, never failed.

A joint is judged as Bullet's 6DOF spring constraint (MMD Tools builds SPRING2 ones) holds it.
Bullet fixes the joint's frame in each of its two bodies when the rigid body world starts, on the
first frame. In every later frame the second body's joint frame is offset from the first's along
each axis of the first's, and turned from it by Bullet's XYZ angles (btGeneric6DofSpring2Constraint
matrixToEulerXYZ). Each is held between the joint's lower and upper limit on that axis, unless the
axis is free.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveInt

from rig2sim.core import geometry as g
from rig2sim.core.proxy_spec import Box, Capsule, PhysicsProxySpec, Sphere
from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    SECONDARY_LIMIT_MARGIN_M,
    SECONDARY_LIMIT_MARGIN_RAD,
    SECONDARY_MAX_SPEED_M_S,
    SECONDARY_PASS_THROUGH_M,
)


@dataclass(frozen=True)
class RigidBodies:
    """What blender/bake.py records of the SourceAsset's rigid bodies over a Bake
    (rigid_bodies.npz): the VisualRig's frame, metres, radians, XYZW. Frame 0 is the rest pose."""

    names: tuple[str, ...]
    dynamic: tuple[bool, ...]
    joints: tuple[tuple[int, int], ...]
    """Each joint's two bodies, by index."""
    joint_frames: NDArray[np.float64]
    """Joints x 7: each joint's place, then its turn, in frame 0."""
    linear_limits: NDArray[np.float64]
    """Joints x 3 x 2: each axis's lower and upper limit; NaN on a free axis."""
    angular_limits: NDArray[np.float64]
    """Joints x 3 x 2, likewise, on Bullet's XYZ angles."""
    centres: NDArray[np.float64]
    """Frames x bodies x 3."""
    rotations: NDArray[np.float64]
    """Frames x bodies x 4."""


class Excess(Frozen):
    """How far past its limits a joint of a chain went, at the most."""

    amount: NonNegativeFloat
    frame: NonNegativeInt
    """The clip frame, counted from 0 after the lead-in; likewise below."""
    joint: str
    """Its two bodies' names."""


NO_EXCESS: Final = Excess(amount=0.0, frame=0, joint="")


class Chain(Frozen):
    name: str
    """Its first rigid body in the SourceAsset's order."""
    bodies: PositiveInt
    hangs_from: tuple[str, ...]
    non_finite: bool
    linear: Excess
    """Metres past a linear limit."""
    angular: Excess
    """Radians past an angular limit."""
    speed_m_s: NonNegativeFloat
    speed_frame: NonNegativeInt
    pass_through_m: NonNegativeFloat
    """How much deeper than at rest a body's centre went into a Collider, at the most."""
    pass_through_frame: NonNegativeInt
    pass_through_link: str

    @property
    def explodes(self) -> bool:
        return (
            self.non_finite
            or self.linear.amount > SECONDARY_LIMIT_MARGIN_M
            or self.angular.amount > SECONDARY_LIMIT_MARGIN_RAD
            or self.speed_m_s > SECONDARY_MAX_SPEED_M_S
        )

    @property
    def passes_through(self) -> bool:
        return self.pass_through_m > SECONDARY_PASS_THROUGH_M


def chains_of(dynamic: Sequence[bool], joints: Sequence[tuple[int, int]]) -> list[list[int]]:
    """The dynamic bodies, grouped by the joints between them, each group in body order."""
    parent = list(range(len(dynamic)))

    def root(body: int) -> int:
        while parent[body] != body:
            parent[body] = parent[parent[body]]
            body = parent[body]
        return body

    for a, b in joints:
        if dynamic[a] and dynamic[b]:
            parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for body, moves in enumerate(dynamic):
        if moves:
            groups.setdefault(root(body), []).append(body)
    return sorted(groups.values(), key=lambda group: group[0])


def judge_chains(
    bodies: RigidBodies,
    link_poses: Sequence[Mapping[str, g.Pose]],
    spec: PhysicsProxySpec,
    fps: int,
    lead_in: int,
) -> tuple[Chain, ...]:
    """`link_poses` holds each frame's Link poses in the PhysicsProxy's frame. The clip starts at
    frame `lead_in`, at least 1."""
    names, dynamic, joints = bodies.names, bodies.dynamic, bodies.joints
    finite = np.isfinite(bodies.centres).all(axis=2) & np.isfinite(bodies.rotations).all(axis=2)
    centres = np.where(finite[..., None], bodies.centres, 0.0)
    rotations = np.where(finite[..., None], bodies.rotations, (0.0, 0.0, 0.0, 1.0))
    speeds = np.zeros(centres.shape[:2])
    speeds[1:] = np.linalg.norm(np.diff(centres, axis=0), axis=2) * fps
    linear, angular = _past_limits(bodies, centres, rotations)
    depths = {
        link: values[lead_in:]
        for link, values in _depths_past_rest(centres, link_poses, spec).items()
    }
    finite, speeds = finite[lead_in:], speeds[lead_in:]
    linear, angular = linear[lead_in:], angular[lead_in:]
    out: list[Chain] = []
    for group in chains_of(dynamic, joints):
        members = set(group)
        mine = [n for n, (a, b) in enumerate(joints) if a in members or b in members]
        speed = speeds[:, group]
        frame, column = np.unravel_index(int(speed.argmax()), speed.shape)
        depth, depth_frame, depth_link = max(
            (
                (float(values[:, group].max()), int(values[:, group].max(axis=1).argmax()), link)
                for link, values in depths.items()
            ),
            default=(0.0, 0, ""),
        )
        out.append(
            Chain(
                name=names[group[0]],
                bodies=len(group),
                hangs_from=tuple(
                    sorted(
                        {
                            names[other]
                            for a, b in joints
                            for body, other in ((a, b), (b, a))
                            if body in members and not dynamic[other]
                        }
                    )
                ),
                non_finite=not bool(finite[:, group].all()),
                linear=_largest(linear, mine, names, joints),
                angular=_largest(angular, mine, names, joints),
                speed_m_s=float(speed[frame, column]),
                speed_frame=int(frame),
                pass_through_m=max(depth, 0.0),
                pass_through_frame=depth_frame,
                pass_through_link=depth_link,
            )
        )
    return tuple(out)


def _past_limits(
    bodies: RigidBodies, centres: NDArray[np.float64], rotations: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Frames x joints: how far past its linear limits, and past its angular limits, each joint
    holds its two bodies, on its worst axis."""
    if not bodies.joints:
        return np.zeros((len(centres), 0)), np.zeros((len(centres), 0))
    a, b = np.array(bodies.joints).T
    turns = _matrices(rotations)
    place, turn = bodies.joint_frames[:, :3], _matrices(bodies.joint_frames[:, 3:])
    turn_in_a = np.einsum("jki,jkl->jil", turns[0, a], turn)
    turn_in_b = np.einsum("jki,jkl->jil", turns[0, b], turn)
    place_in_a = np.einsum("jki,jk->ji", turns[0, a], place - centres[0, a])
    place_in_b = np.einsum("jki,jk->ji", turns[0, b], place - centres[0, b])
    turn_a = np.einsum("fjik,jkl->fjil", turns[:, a], turn_in_a)
    turn_b = np.einsum("fjik,jkl->fjil", turns[:, b], turn_in_b)
    place_a = np.einsum("fjik,jk->fji", turns[:, a], place_in_a) + centres[:, a]
    place_b = np.einsum("fjik,jk->fji", turns[:, b], place_in_b) + centres[:, b]
    offset = np.einsum("fjki,fjk->fji", turn_a, place_b - place_a)
    relative = np.einsum("fjki,fjkl->fjil", turn_a, turn_b)
    angles = np.stack(
        [
            np.arctan2(-relative[..., 2, 1], relative[..., 2, 2]),
            np.arcsin(np.clip(relative[..., 2, 0], -1.0, 1.0)),
            np.arctan2(-relative[..., 1, 0], relative[..., 0, 0]),
        ],
        axis=-1,
    )
    return _beyond(offset, bodies.linear_limits), _beyond(angles, bodies.angular_limits)


def _beyond(values: NDArray[np.float64], limits: NDArray[np.float64]) -> NDArray[np.float64]:
    lower, upper = limits[None, ..., 0], limits[None, ..., 1]
    past = np.maximum(np.maximum(lower - values, values - upper), 0.0)
    return np.where(np.isnan(lower), 0.0, past).max(axis=2)


def _largest(
    past: NDArray[np.float64],
    mine: Sequence[int],
    names: Sequence[str],
    joints: Sequence[tuple[int, int]],
) -> Excess:
    if not mine:
        return NO_EXCESS
    values = past[:, mine]
    frame, column = np.unravel_index(int(values.argmax()), values.shape)
    a, b = joints[mine[int(column)]]
    return Excess(
        amount=float(values[frame, column]), frame=int(frame), joint=f"{names[a]} / {names[b]}"
    )


def _depths_past_rest(
    centres: NDArray[np.float64], link_poses: Sequence[Mapping[str, g.Pose]], spec: PhysicsProxySpec
) -> dict[str, NDArray[np.float64]]:
    """By Link: frame by frame, for each body, how much deeper its centre is inside the Link's
    Collider than at rest. Zero where it is outside."""
    turned = np.stack([-centres[..., 1], centres[..., 0], centres[..., 2]], axis=-1)
    out: dict[str, NDArray[np.float64]] = {}
    for link in spec.links:
        depths = np.stack(
            [
                _depth(link.collider, poses[link.name], turned[frame])
                for frame, poses in enumerate(link_poses)
            ]
        )
        inside = np.maximum(depths, 0.0)
        out[link.name] = np.where(depths > 0, inside - inside[0], 0.0)
    return out


def _depth(
    collider: Capsule | Sphere | Box, pose: g.Pose, points: NDArray[np.float64]
) -> NDArray[np.float64]:
    """How deep each point is inside the Collider at `pose`; negative outside."""
    position, rotation = g.inverse(pose)
    matrix = _matrix(rotation)
    local = points @ matrix.T + np.asarray(position)
    if isinstance(collider, Sphere):
        return collider.radius - np.linalg.norm(local - np.asarray(collider.center), axis=1)
    if isinstance(collider, Capsule):
        start, end = np.asarray(collider.start), np.asarray(collider.end)
        along = end - start
        share = np.clip((local - start) @ along / max(float(along @ along), 1e-12), 0.0, 1.0)
        nearest = start + share[:, None] * along
        return collider.radius - np.linalg.norm(local - nearest, axis=1)
    offset = np.abs(local - np.asarray(collider.center)) - np.asarray(collider.half_extents)
    outside = np.linalg.norm(np.maximum(offset, 0.0), axis=1)
    return -(outside + np.minimum(offset.max(axis=1), 0.0))


def _matrix(q: g.Quaternion) -> NDArray[np.float64]:
    return _matrices(np.asarray(q, dtype=np.float64))


def _matrices(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotation matrices of XYZW quaternions, over any leading axes."""
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )
