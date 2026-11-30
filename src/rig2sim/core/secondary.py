"""SecondaryMotion: the SourceAsset's own rigid bodies, built and simulated by MMD Tools over the
Bake (M5, D3). blender/bake.py records the centre of every rigid body in every frame, lead-in
included. A chain is a set of dynamic rigid bodies its joints connect; it hangs from the bodies
that follow bones. This judges each chain over the clip's frames, after the lead-in: it explodes
when a body leaves the numbers, a joint grows past its settled length, the one it has at the end
of the lead-in, or a body moves too fast, and it passes through
the body when a body's centre goes deeper into a PhysicsProxy Collider than it sat at rest, in the
lead-in's first frame. The thresholds are guessed (core/thresholds.py), so a chain is reported,
never failed.
"""

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveInt

from rig2sim.core import geometry as g
from rig2sim.core.proxy_spec import Box, Capsule, PhysicsProxySpec, Sphere
from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    SECONDARY_MAX_SPEED_M_S,
    SECONDARY_MAX_STRETCH,
    SECONDARY_PASS_THROUGH_M,
)

MIN_JOINT_LENGTH_M: Final = 0.04
"""A joint's stretch is measured against its settled length or this, whichever is longer. A joint
must then grow at least 2 cm to come apart, as far as SECONDARY_PASS_THROUGH_M, about a hair body's
radius. Guessed. In the M5 Rollout a floor of 1 cm judges every joint the same."""


class Chain(Frozen):
    name: str
    """Its first rigid body in the SourceAsset's order."""
    bodies: PositiveInt
    hangs_from: tuple[str, ...]
    non_finite: bool
    stretch: NonNegativeFloat
    """The largest share a joint of the chain grew past its settled length."""
    stretch_frame: NonNegativeInt
    """The clip frame of the stretch, counted from 0 after the lead-in; likewise below."""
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
            or self.stretch > SECONDARY_MAX_STRETCH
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
    names: Sequence[str],
    dynamic: Sequence[bool],
    joints: Sequence[tuple[int, int]],
    centres: NDArray[np.float64],
    link_poses: Sequence[Mapping[str, g.Pose]],
    spec: PhysicsProxySpec,
    fps: int,
    lead_in: int,
) -> tuple[Chain, ...]:
    """`centres` is frames x bodies x 3 in the VisualRig's frame; `link_poses` holds each frame's
    Link poses in the PhysicsProxy's frame. Frame 0 is the rest pose, and the clip starts at frame
    `lead_in`, at least 1."""
    finite = np.isfinite(centres).all(axis=2)
    filled = np.where(finite[..., None], centres, 0.0)
    speeds = np.zeros(centres.shape[:2])
    speeds[1:] = np.linalg.norm(np.diff(filled, axis=0), axis=2) * fps
    stretches = _stretches(filled[lead_in - 1 :], joints, dynamic)
    stretches = {joint: values[1:] for joint, values in stretches.items()}
    depths = {
        link: values[lead_in:]
        for link, values in _depths_past_rest(filled, link_poses, spec).items()
    }
    finite, speeds = finite[lead_in:], speeds[lead_in:]
    out: list[Chain] = []
    for group in chains_of(dynamic, joints):
        members = set(group)
        stretch = max(
            (
                (float(values.max()), int(values.argmax()))
                for (a, b), values in stretches.items()
                if a in members or b in members
            ),
            default=(0.0, 0),
        )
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
                stretch=max(stretch[0], 0.0),
                stretch_frame=stretch[1],
                speed_m_s=float(speed[frame, column]),
                speed_frame=int(frame),
                pass_through_m=max(depth, 0.0),
                pass_through_frame=depth_frame,
                pass_through_link=depth_link,
            )
        )
    return tuple(out)


def _stretches(
    centres: NDArray[np.float64], joints: Sequence[tuple[int, int]], dynamic: Sequence[bool]
) -> dict[tuple[int, int], NDArray[np.float64]]:
    """By joint with a dynamic body: frame by frame, its growth past its length in the first
    frame, as a share."""
    out: dict[tuple[int, int], NDArray[np.float64]] = {}
    for a, b in joints:
        if not (dynamic[a] or dynamic[b]):
            continue
        lengths = np.linalg.norm(centres[:, a] - centres[:, b], axis=1)
        out[(a, b)] = (lengths - lengths[0]) / max(float(lengths[0]), MIN_JOINT_LENGTH_M)
    return out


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
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
