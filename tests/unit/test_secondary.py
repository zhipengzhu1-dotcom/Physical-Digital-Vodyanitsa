"""SecondaryMotion chains: grouped by their joints, and judged for coming apart, against each
joint's own limits, and for passing into the body, on the synthetic rig's PhysicsProxy."""

import math

import numpy as np
import pytest
from proxy_rigs import body

from rig2sim.core import geometry as g
from rig2sim.core.bone_map import propose_bone_map
from rig2sim.core.config import load_config
from rig2sim.core.proxy import build_proxy
from rig2sim.core.proxy_spec import Box, PhysicsProxySpec, rest_poses
from rig2sim.core.secondary import Chain, RigidBodies, chains_of, judge_chains
from rig2sim.verify.repo import CONFIG

NAMES = ("頭", "髪1", "髪2", "スカート1", "スカート2")
DYNAMIC = (False, True, True, True, True)
JOINTS = ((0, 1), (1, 2), (0, 3), (3, 4))
FRAMES = 10
LEAD_IN = 3
"""The frames before the clip; something that happens only in them is not reported."""
FREE = math.nan
LOCKED = ((0.0, 0.0),) * 3
"""Linear limits that hold a joint's two bodies together."""
TURNS = ((math.radians(-20), math.radians(1)), (math.radians(-20), math.radians(20)), (FREE, FREE))
"""Angular limits: x one-sided as the SourceAsset's skirt joints have it, z free."""


def spec() -> PhysicsProxySpec:
    rig, vertices = body()
    return build_proxy(rig, propose_bone_map(rig), vertices, load_config(CONFIG).proxy)[0]


def still() -> np.ndarray:
    """Every body hanging behind the rig, away from every Collider, in every frame."""
    rest = np.array(
        [[0.0, 0.5, 1.5], [0.0, 0.5, 1.4], [0.0, 0.5, 1.3], [0.0, 0.6, 1.0], [0.0, 0.6, 0.9]]
    )
    return np.repeat(rest[None], FRAMES, axis=0)


def unturned() -> np.ndarray:
    return np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (FRAMES, len(NAMES), 1))


def rigid(
    centres: np.ndarray, rotations: np.ndarray | None = None, linear: object = LOCKED
) -> RigidBodies:
    """The bodies with each joint halfway between its two bodies in frame 0, square to the
    world."""
    pivots = [(centres[0, a] + centres[0, b]) / 2 for a, b in JOINTS]
    return RigidBodies(
        names=NAMES,
        dynamic=DYNAMIC,
        joints=JOINTS,
        joint_frames=np.array([[*pivot, 0.0, 0.0, 0.0, 1.0] for pivot in pivots]),
        linear_limits=np.array([linear] * len(JOINTS), dtype=np.float64),
        angular_limits=np.array([TURNS] * len(JOINTS)),
        centres=centres,
        rotations=unturned() if rotations is None else rotations,
    )


def chains(bodies: RigidBodies) -> dict[str, Chain]:
    proxy = spec()
    poses = [rest_poses(proxy)] * FRAMES
    return {chain.name: chain for chain in judge_chains(bodies, poses, proxy, 30, LEAD_IN)}


def judged(bodies: RigidBodies) -> dict[str, tuple[bool, bool]]:
    return {name: (c.explodes, c.passes_through) for name, c in chains(bodies).items()}


def turned_about_its_joint(axis: g.Vector, degrees: float) -> RigidBodies:
    """スカート2 turned about the x axis through its joint with スカート1, from the clip's
    first frame on."""
    centres, rotations = still(), unturned()
    pivot = (centres[0, 3] + centres[0, 4]) / 2
    turn = g.from_axis_angle(axis, math.radians(degrees))
    x, y, z = (float(value) for value in centres[0, 4] - pivot)
    offset = g.rotate_by(turn, (x, y, z))
    centres[LEAD_IN:, 4] = pivot + np.array(offset)
    rotations[LEAD_IN:, 4] = turn
    return rigid(centres, rotations)


def test_chains_are_the_dynamic_bodies_their_joints_connect() -> None:
    assert chains_of(DYNAMIC, JOINTS) == [[1, 2], [3, 4]]


def test_still_chains_neither_explode_nor_pass_through() -> None:
    assert judged(rigid(still())) == {"髪1": (False, False), "スカート1": (False, False)}


def test_a_joint_that_comes_apart_explodes_its_chain_only() -> None:
    centres = still()
    centres[5:, 2] += (0.0, 0.0, -0.2)
    assert judged(rigid(centres)) == {"髪1": (True, False), "スカート1": (False, False)}


def test_a_body_that_flies_off_or_leaves_the_numbers_explodes() -> None:
    fast, lost = still(), still()
    fast[5:, 4] += (1.0, 0.0, 0.0)
    lost[5, 4] = np.nan
    free = ((FREE, FREE),) * 3
    assert judged(rigid(fast, linear=free))["スカート1"][0]
    assert judged(rigid(lost))["スカート1"][0]


def test_a_joint_turned_past_its_own_limits_by_the_margin_explodes() -> None:
    """Bullet's angle about an axis is minus the second body's turn about it, so the skirt's
    one-sided x limits let it swing one way only (measured on the SourceAsset: 318_q_5_2 settles at
    Bullet's -20 deg limit from 317_q_5_1). A free axis turns as far as it likes."""
    swung = chains(turned_about_its_joint((1.0, 0.0, 0.0), 15))["スカート1"]
    back = chains(turned_about_its_joint((1.0, 0.0, 0.0), -15))["スカート1"]
    spun = chains(turned_about_its_joint((0.0, 0.0, 1.0), 90))["スカート1"]

    assert (swung.explodes, swung.angular.amount) == (False, 0.0)
    assert back.explodes
    assert math.degrees(back.angular.amount) == pytest.approx(14.0)
    assert back.angular.joint == "スカート1 / スカート2"
    assert back.linear.amount < 1e-9
    assert not spun.explodes


def test_a_body_that_moves_into_a_collider_passes_through() -> None:
    proxy = spec()
    box = proxy.link("torso").collider
    assert isinstance(box, Box)
    centre = g.transform(rest_poses(proxy)["torso"], box.center)
    inside = np.array([centre[1], -centre[0], centre[2]])
    centres = still()
    centres[5:, 4] = inside
    centres[5:, 3] = inside + np.array([0.0, 0.0, 0.1])
    assert judged(rigid(centres, linear=((FREE, FREE),) * 3))["スカート1"] == (False, True)


def test_only_the_clip_is_judged_and_its_frames_are_counted_from_its_start() -> None:
    lead_in_only, in_clip = still(), still()
    lead_in_only[1:LEAD_IN, 4] += (0.0, 0.0, -0.2)
    in_clip[LEAD_IN + 2 :, 4] += (0.0, 0.0, -0.2)
    assert judged(rigid(lead_in_only))["スカート1"] == (False, False)
    chain = chains(rigid(in_clip))["スカート1"]
    assert (chain.explodes, chain.linear.frame) == (True, 2)
