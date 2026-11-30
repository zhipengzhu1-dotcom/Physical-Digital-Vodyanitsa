"""SecondaryMotion chains: grouped by their joints, and judged for coming apart and for passing
into the body, on the synthetic rig's PhysicsProxy."""

import numpy as np
from proxy_rigs import body

from rig2sim.core import geometry as g
from rig2sim.core.bone_map import propose_bone_map
from rig2sim.core.config import load_config
from rig2sim.core.proxy import build_proxy
from rig2sim.core.proxy_spec import Box, PhysicsProxySpec, rest_poses
from rig2sim.core.secondary import chains_of, judge_chains
from rig2sim.verify.repo import CONFIG

NAMES = ("頭", "髪1", "髪2", "スカート1", "スカート2")
DYNAMIC = (False, True, True, True, True)
JOINTS = ((0, 1), (1, 2), (0, 3), (3, 4))
FRAMES = 10
LEAD_IN = 3
"""The frames before the clip; something that happens only in them is not reported."""


def spec() -> PhysicsProxySpec:
    rig, vertices = body()
    return build_proxy(rig, propose_bone_map(rig), vertices, load_config(CONFIG).proxy)[0]


def still() -> np.ndarray:
    """Every body hanging behind the rig, away from every Collider, in every frame."""
    rest = np.array(
        [[0.0, 0.5, 1.5], [0.0, 0.5, 1.4], [0.0, 0.5, 1.3], [0.0, 0.6, 1.0], [0.0, 0.6, 0.9]]
    )
    return np.repeat(rest[None], FRAMES, axis=0)


def judged(centres: np.ndarray) -> dict[str, tuple[bool, bool]]:
    proxy = spec()
    poses = [rest_poses(proxy)] * FRAMES
    return {
        chain.name: (chain.explodes, chain.passes_through)
        for chain in judge_chains(NAMES, DYNAMIC, JOINTS, centres, poses, proxy, 30, LEAD_IN)
    }


def test_chains_are_the_dynamic_bodies_their_joints_connect() -> None:
    assert chains_of(DYNAMIC, JOINTS) == [[1, 2], [3, 4]]


def test_still_chains_neither_explode_nor_pass_through() -> None:
    assert judged(still()) == {"髪1": (False, False), "スカート1": (False, False)}


def test_a_joint_that_comes_apart_explodes_its_chain_only() -> None:
    centres = still()
    centres[5:, 2] += (0.0, 0.0, -0.2)
    assert judged(centres) == {"髪1": (True, False), "スカート1": (False, False)}


def test_a_body_that_flies_off_or_leaves_the_numbers_explodes() -> None:
    fast, lost = still(), still()
    fast[5:, 4] += (1.0, 0.0, 0.0)
    lost[5, 4] = np.nan
    assert judged(fast)["スカート1"][0]
    assert judged(lost)["スカート1"][0]


def test_a_body_that_moves_into_a_collider_passes_through() -> None:
    proxy = spec()
    box = proxy.link("torso").collider
    assert isinstance(box, Box)
    centre = g.transform(rest_poses(proxy)["torso"], box.center)
    inside = np.array([centre[1], -centre[0], centre[2]])
    centres = still()
    centres[5:, 4] = inside
    centres[5:, 3] = inside + np.array([0.0, 0.0, 0.1])
    assert judged(centres)["スカート1"] == (False, True)


def test_only_the_clip_is_judged_and_its_frames_are_counted_from_its_start() -> None:
    lead_in_only, in_clip = still(), still()
    lead_in_only[1:LEAD_IN, 4] += (0.0, 0.0, -0.2)
    in_clip[LEAD_IN + 2 :, 4] += (0.0, 0.0, -0.2)
    proxy = spec()
    poses = [rest_poses(proxy)] * FRAMES
    assert judged(lead_in_only)["スカート1"] == (False, False)
    chain = judge_chains(NAMES, DYNAMIC, JOINTS, in_clip, poses, proxy, 30, LEAD_IN)[1]
    assert (chain.explodes, chain.stretch_frame) == (True, 2)


def test_a_joint_judged_against_its_settled_length() -> None:
    """A skirt joint that hangs longer once settled, at the end of the lead-in, and stays so
    has not come apart; one that grows by more than half its settled length has."""
    settled, torn = still(), still()
    settled[1:, 4] += (0.0, 0.0, -0.06)
    torn[1:, 4] += (0.0, 0.0, -0.06)
    torn[LEAD_IN + 1 :, 4] += (0.0, 0.0, -0.1)
    assert judged(settled)["スカート1"] == (False, False)
    assert judged(torn)["スカート1"] == (True, False)
