"""The Bake keys the VisualRig so that each keyed bone moves as its Link does, on the synthetic
rig. Blender's pose evaluation is stood in for by forward kinematics over the bone tree: a bone's
pose is its parent's, times its rest offset from the parent, times its key."""

import itertools
import math
import random

import pytest
from proxy_rigs import body

from rig2sim.core import geometry as g
from rig2sim.core.bake import (
    CAMERA_OFFSET_M,
    LEAD_IN_FRAMES,
    LEAD_IN_REST,
    ROOT_LINK,
    TURN,
    Key,
    KeyedBone,
    Motions,
    bone_keys,
    camera_path,
    continuous,
    copied_keyed_bones,
    heading,
    keyed_bones,
    lead_in,
    link_motions,
    segments,
)
from rig2sim.core.bone_map import BoneMap, propose_bone_map
from rig2sim.core.config import load_config
from rig2sim.core.proxy import build_proxy
from rig2sim.core.proxy_spec import PhysicsProxySpec, link_poses, rest_poses
from rig2sim.core.skeleton import VisualSkeleton
from rig2sim.verify.repo import CONFIG

PROXY = load_config(CONFIG).proxy


def rig_and_spec() -> tuple[VisualSkeleton, BoneMap, PhysicsProxySpec]:
    rig, vertices = body()
    bone_map = propose_bone_map(rig)
    return rig, bone_map, build_proxy(rig, bone_map, vertices, PROXY)[0]


def turned_bones(rig: VisualSkeleton, seed: int) -> VisualSkeleton:
    """The same rig with every bone's rest frame turned at random, as a PMX's bones are."""
    generator = random.Random(seed)
    return rig.model_copy(
        update={
            "bones": tuple(
                bone.model_copy(update={"rotation": _random_rotation(generator)})
                for bone in rig.bones
            )
        }
    )


def _random_rotation(generator: random.Random) -> g.Quaternion:
    return g.from_rotation_vector(
        (generator.uniform(-2, 2), generator.uniform(-2, 2), generator.uniform(-2, 2))
    )


def random_pose(spec: PhysicsProxySpec, seed: int) -> dict[str, g.Pose]:
    generator = random.Random(seed)
    positions = {
        dof.name: generator.uniform(dof.lower, dof.upper)
        for link in spec.links
        if link.joint is not None
        for dof in link.joint.dofs
    }
    root: g.Pose = (
        (generator.uniform(-2, 2), generator.uniform(-2, 2), generator.uniform(0.5, 1.0)),
        _random_rotation(generator),
    )
    return link_poses(spec, positions, (ROOT_LINK, root))


def posed_bones(
    rig: VisualSkeleton, keyed: tuple[KeyedBone, ...], keys: tuple[Key, ...]
) -> dict[str, g.Pose]:
    """Each bone's pose in the world, every bone but the keyed ones at rest relative to its
    parent."""
    basis = {entry.bone: key for entry, key in zip(keyed, keys, strict=True)}
    rest = {bone.name: (bone.head, bone.rotation) for bone in rig.bones}
    parents = {bone.name: bone.parent for bone in rig.bones}
    posed: dict[str, g.Pose] = {}

    def pose(name: str) -> g.Pose:
        if name not in posed:
            parent = parents[name]
            local = basis.get(name, (g.ORIGIN, g.IDENTITY))
            offset = (
                rest[name] if parent is None else g.compose(g.inverse(rest[parent]), rest[name])
            )
            above = (g.ORIGIN, g.IDENTITY) if parent is None else pose(parent)
            posed[name] = g.compose(above, g.compose(offset, local))
        return posed[name]

    for name in rest:
        pose(name)
    return posed


@pytest.mark.parametrize("seed", range(4))
def test_each_keyed_bone_moves_as_its_link(seed: int) -> None:
    rig, bone_map, spec = rig_and_spec()
    rig = turned_bones(rig, seed)
    keyed = keyed_bones(rig, bone_map)
    motions = link_motions(random_pose(spec, seed), rest_poses(spec))
    posed = posed_bones(rig, keyed, bone_keys(rig, keyed, motions))
    for entry in keyed:
        bone = rig.bone(entry.bone)
        moved = g.compose(posed[entry.bone], g.inverse((bone.head, bone.rotation)))
        position, rotation = motions[entry.link]
        assert g.norm(g.sub(moved[0], position)) < 1e-9, entry.bone
        assert g.rotation_angle(moved[1], rotation) < 1e-9, entry.bone


def test_a_bone_that_rides_its_link_follows_it_rigidly() -> None:
    rig, bone_map, spec = rig_and_spec()
    keyed = keyed_bones(rig, bone_map)
    motions = link_motions(random_pose(spec, 7), rest_poses(spec))
    posed = posed_bones(rig, keyed, bone_keys(rig, keyed, motions))
    head = rig.bone("頭")
    moved = g.compose(posed["頭"], g.inverse((head.head, head.rotation)))
    assert g.rotation_angle(moved[1], motions["head"][1]) < 1e-9


def test_the_rest_pose_keys_every_bone_at_rest() -> None:
    rig, bone_map, spec = rig_and_spec()
    rest = rest_poses(spec)
    for location, rotation in bone_keys(rig, keyed_bones(rig, bone_map), link_motions(rest, rest)):
        assert g.norm(location) < 1e-12
        assert g.rotation_angle(rotation, g.IDENTITY) < 1e-12


def test_the_root_bone_carries_the_pelvis_and_the_joint_bones_their_links() -> None:
    rig, bone_map, _ = rig_and_spec()
    keyed = {entry.bone: (entry.link, entry.parent_link) for entry in keyed_bones(rig, bone_map)}
    assert keyed["全ての親"] == ("pelvis", None)
    assert keyed["左ひざ"] == ("left_shin", "left_thigh")
    assert keyed["上半身"] == ("torso", "pelvis")
    assert "下半身" not in keyed
    assert "頭" not in keyed


def test_segments_are_measured_on_the_bones_the_mesh_follows() -> None:
    rig, bone_map, _ = rig_and_spec()
    by_link = {segment.link: segment for segment in segments(rig, bone_map, PROXY)}
    assert (by_link["left_thigh"].start_bone, by_link["left_thigh"].end_bone) == (
        "左足D",
        "左ひざD",
    )
    assert (by_link["left_lower_arm"].start_bone, by_link["left_lower_arm"].end_bone) == (
        "左ひじ",
        PROXY.hand_bones.left,
    )
    assert len(by_link) == 8


def test_the_d_bones_are_the_copies_checked() -> None:
    rig, bone_map, _ = rig_and_spec()
    copies = set(copied_keyed_bones(rig, keyed_bones(rig, bone_map)))
    assert copies == {
        (f"{side}{name}D", f"{side}{name}") for side in "左右" for name in ("足", "ひざ", "足首")
    }


def test_the_lead_in_starts_at_rest_on_the_ground_and_ends_on_the_first_frame() -> None:
    _, _, spec = rig_and_spec()
    rest = rest_poses(spec)
    first = link_motions(random_pose(spec, 3), rest)
    rest_root = g.rotate_by(g.conjugate(TURN[1]), rest[ROOT_LINK][0])
    frames = lead_in(first, rest_root)
    assert len(frames) == LEAD_IN_FRAMES
    start, held = frames[0], frames[LEAD_IN_REST - 1]
    place = start[ROOT_LINK]
    for name in first:
        assert g.norm(g.sub(start[name][0], place[0])) < 1e-12
        assert g.rotation_angle(start[name][1], place[1]) < 1e-12
        assert g.norm(g.sub(held[name][0], place[0])) < 1e-12
        assert g.norm(g.sub(frames[-1][name][0], first[name][0])) < 1e-9
        assert g.rotation_angle(frames[-1][name][1], first[name][1]) < 1e-9
    placed_root = g.transform(place, rest_root)
    reached = g.transform(first[ROOT_LINK], rest_root)
    assert placed_root[:2] == pytest.approx(reached[:2])
    assert placed_root[2] == pytest.approx(rest_root[2])
    assert heading(place[1]) == pytest.approx(heading(first[ROOT_LINK][1]))


def test_the_lead_in_moves_smoothly() -> None:
    _, _, spec = rig_and_spec()
    rest = rest_poses(spec)
    first: Motions = link_motions(random_pose(spec, 5), rest)
    frames = lead_in(first, g.rotate_by(g.conjugate(TURN[1]), rest[ROOT_LINK][0]))
    total = max(g.rotation_angle(frames[0][name][1], first[name][1]) for name in first)
    for before, after in itertools.pairwise(frames):
        for name in first:
            assert g.rotation_angle(before[name][1], after[name][1]) <= total / 20


def test_keys_stay_on_the_side_of_the_sphere_of_the_frame_before() -> None:
    turn = g.from_axis_angle((0.0, 0.0, 1.0), 0.1)
    flipped: g.Quaternion = (-turn[0], -turn[1], -turn[2], -turn[3])
    keys = continuous([((g.ORIGIN, turn),), ((g.ORIGIN, flipped),)])
    assert keys[1][0][1] == pytest.approx(turn)


def test_the_camera_keeps_its_offset_turned_to_the_first_heading() -> None:
    torso = [(1.0, 2.0, 1.2)] * 40
    path = camera_path(torso, math.pi / 2)
    camera, target = path[20]
    turned = g.rotate_by(g.from_axis_angle((0.0, 0.0, 1.0), math.pi / 2), CAMERA_OFFSET_M)
    assert camera == pytest.approx(g.add(torso[0], turned))
    assert target == pytest.approx((1.0, 2.0, 0.95))
