"""The PhysicsProxySpec generator, and the static checks it has to pass: INV-04 and the joint
directions. Static-validation tests use the synthetic VisualRig (C2)."""

import math
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from proxy_rigs import body, posed
from pydantic import ValidationError
from visual_rigs import skeleton

from rig2sim.core import geometry as g
from rig2sim.core.bone_map import CanonicalJoint, propose_bone_map
from rig2sim.core.config import JointConfig, load_config
from rig2sim.core.description import collider_bounds
from rig2sim.core.proxy import LinkFit, build_proxy, dof_names, rigid_carrier
from rig2sim.core.proxy_spec import (
    Dof,
    PhysicsProxySpec,
    centre_of_mass_height,
    collider_distance,
    leg_length,
    link_poses,
    moved_inertias,
    non_adjacent_pairs,
    place,
    placed,
    rest_poses,
)
from rig2sim.core.skeleton import Bone
from rig2sim.verify.repo import CONFIG, REPO_ROOT

PROXY = load_config(CONFIG).proxy
STOCK_LINKS = [
    "pelvis", "torso", "head",
    "right_upper_arm", "right_lower_arm", "right_hand",
    "left_upper_arm", "left_lower_arm", "left_hand",
    "right_thigh", "right_shin", "right_foot",
    "left_thigh", "left_shin", "left_foot",
]  # fmt: skip
"""The body names of the stock dance motion file."""
STOCK_DOFS = [
    *(f"{joint}_{axis}" for joint in ("abdomen", "neck") for axis in "xyz"),
    *(
        f"{side}_{joint}_{axis}"
        for side in ("right", "left")
        for joint in ("shoulder", "hip", "ankle")
        for axis in "xyz"
    ),
    *(f"{side}_{joint}" for side in ("right", "left") for joint in ("elbow", "knee")),
]  # fmt: skip
"""The DOF names of the stock dance motion file."""


def build(
    limb_radius: float = 1.0, arm_drop_deg: float = 26.6, **changes: Any
) -> tuple[PhysicsProxySpec, tuple[LinkFit, ...]]:
    rig, vertices = body(limb_radius=limb_radius, arm_drop_deg=arm_drop_deg)
    return build_proxy(rig, propose_bone_map(rig), vertices, PROXY.model_copy(update=changes))


def rest_gap(spec: PhysicsProxySpec, a: str, b: str) -> float:
    poses = rest_poses(spec)
    return collider_distance(
        place(spec.link(a).collider, poses[a]), place(spec.link(b).collider, poses[b])
    )


def test_the_proxy_has_the_stock_humanoids_links_and_dof_names() -> None:
    spec, _ = build()
    assert [link.name for link in spec.links] == STOCK_LINKS
    names = [dof.name for link in spec.links if link.joint for dof in link.joint.dofs]
    assert sorted(names) == sorted(STOCK_DOFS)


@given(
    limb_radius=st.floats(0.6, 1.4),
    arm_drop_deg=st.floats(10.0, 60.0),
    total_mass_kg=st.floats(30.0, 90.0),
)
@settings(max_examples=25, deadline=None)
def test_a_plausible_body_gives_a_spec_that_passes_every_check(
    limb_radius: float, arm_drop_deg: float, total_mass_kg: float
) -> None:
    spec, _ = build(limb_radius, arm_drop_deg, total_mass_kg=total_mass_kg)
    assert math.isclose(sum(link.mass for link in spec.links), total_mass_kg)
    closest = min(rest_gap(spec, a.name, b.name) for a, b in non_adjacent_pairs(spec))
    assert closest >= PROXY.rest_clearance_m * 0.999
    shoulder = spec.link("left_upper_arm").joint
    assert shoulder is not None
    assert math.degrees(shoulder.dofs[0].rest) == pytest.approx(90 - arm_drop_deg, abs=1e-6)


def test_touching_feet_are_parted_to_the_clearance() -> None:
    """The synthetic feet overlap by 1 cm at rest."""
    spec, fits = build()
    gap = rest_gap(spec, "left_foot", "right_foot")
    assert gap == pytest.approx(PROXY.rest_clearance_m, rel=1e-3)
    assert {fit.link: fit for fit in fits}["left_foot"].shrunk_m > 0


def test_the_rest_pose_puts_every_link_on_its_bone() -> None:
    """Forward kinematics at the rest values lands each Link frame on the head of the bone that
    moves it, as the VisualRig stands, turned to face +x."""
    rig, _ = body()
    spec, _ = build()
    heads = {bone.name: bone.head for bone in rig.bones}
    poses = rest_poses(spec)
    for link, bone in (
        ("left_lower_arm", "左ひじ"),
        ("left_hand", "左手首"),
        ("right_foot", "右足首D"),
    ):
        x, y, z = heads[bone]
        assert g.norm(g.sub(poses[link][0], (-y, x, z))) < 1e-9


def test_at_zero_the_arms_hang_straight_down_as_on_the_stock_humanoid() -> None:
    spec, _ = build()
    zero = link_poses(spec, dict.fromkeys(STOCK_DOFS, 0.0))
    shoulder, hand = zero["right_upper_arm"][0], zero["right_hand"][0]
    assert hand[0] == pytest.approx(shoulder[0], abs=1e-9)
    assert hand[1] == pytest.approx(shoulder[1], abs=1e-9)
    assert hand[2] < shoulder[2]


def test_a_three_dof_joint_turns_by_one_rotation_vector() -> None:
    """Ninety degrees about x and ninety about y at once is one turn of 127 degrees about the
    diagonal, not x then y."""
    spec, _ = build()
    positions = dict.fromkeys(STOCK_DOFS, 0.0) | {
        "neck_x": math.pi / 2,
        "neck_y": math.pi / 2,
    }
    turn = g.quat_multiply(
        g.conjugate(link_poses(spec, positions)["torso"][1]), link_poses(spec, positions)["head"][1]
    )
    assert g.rotation_vector(turn) == pytest.approx((math.pi / 2, math.pi / 2, 0.0))


def test_a_knee_bent_sideways_in_the_rest_pose_is_refused() -> None:
    """Knees moved 5 mm outward bend each leg 1.4 deg in the frontal plane, which a knee
    hinge could only make with the thigh twisted a quarter turn."""
    kinked = [
        (name, parent, (math.copysign(0.06, head[0]), 0.0, head[2]) if "ひざ" in name else head, n)
        for name, parent, head, n in posed(26.6)
    ]
    rig = skeleton(kinked)
    _, vertices = body()
    with pytest.raises(ValueError, match=r"knee: the rest pose bends it 1\.4 deg, 90 deg away"):
        build_proxy(rig, propose_bone_map(rig), vertices, PROXY)


def test_simulated_hair_is_left_out_of_the_head() -> None:
    _, fits = build()
    assert {fit.link: fit for fit in fits}["head"].vertices == 120  # neck and head, no hair


def bone(name: str, parent: str, copies: tuple[str, float] | None = None) -> Bone:
    return Bone.model_validate(
        {
            "name": name,
            "parent": parent,
            "head": (0.0, 0.0, 1.0),
            "tail": (0.0, 0.0, 1.1),
            "rotation": (0.0, 0.0, 0.0, 1.0),
            "deform": True,
            "copies": None
            if copies is None
            else {"bone": copies[0], "influence": copies[1], "rotation": True, "location": False},
            "simulated": False,
        }
    )


def test_a_partial_copy_rides_rigidly_only_when_the_copied_bone_never_moves() -> None:
    rig, _ = body()
    bones = {b.name: b for b in rig.bones}
    bones["左ひざ補助"] = bone("左ひざ補助", "左足D", ("左ひざD", 0.5))
    bones["左腕捩1"] = bone("左腕捩1", "左腕", ("全ての親", 0.25))
    bone_map = propose_bone_map(rig)
    assert rigid_carrier("左ひざ補助", bones, bone_map) is None
    assert rigid_carrier("左腕捩1", bones, bone_map) is not None
    assert rigid_carrier("左足首D", bones, bone_map) is not None
    assert rigid_carrier("髪2", bones, bone_map) is None


def refused(change: Callable[[dict[str, Any]], None]) -> str:
    """The error a valid spec raises once `change` has been made to its data."""
    spec, _ = build()
    data = spec.model_dump()
    change(data)
    with pytest.raises(ValidationError) as error:
        PhysicsProxySpec.model_validate(data)
    return str(error.value)


def link(data: dict[str, Any], name: str) -> dict[str, Any]:
    return next(entry for entry in data["links"] if entry["name"] == name)


def test_a_knee_axis_turned_round_fails_the_direction_check() -> None:
    def flip(data: dict[str, Any]) -> None:
        dof = link(data, "left_shin")["joint"]["dofs"][0]
        dof["axis"] = tuple(-value for value in dof["axis"])

    assert "flexing left_knee moves the ankle" in refused(flip)


def test_an_elbow_axis_turned_round_fails_the_direction_check() -> None:
    def flip(data: dict[str, Any]) -> None:
        dof = link(data, "right_lower_arm")["joint"]["dofs"][0]
        dof["axis"] = tuple(-value for value in dof["axis"])

    assert "flexing right_elbow moves the wrist" in refused(flip)


def test_a_two_sided_knee_range_fails() -> None:
    def widen(data: dict[str, Any]) -> None:
        link(data, "right_shin")["joint"]["dofs"][0]["lower"] = math.radians(-30)

    assert "right_knee: range -30.0 to 160.0 deg does not stop near zero" in refused(widen)


def test_limits_in_the_wrong_order_fail() -> None:
    def swap(data: dict[str, Any]) -> None:
        dof = link(data, "torso")["joint"]["dofs"][1]
        dof["lower"], dof["upper"] = dof["upper"], dof["lower"]

    assert "abdomen_y: lower 90.0 deg is not below upper -60.0 deg" in refused(swap)


def test_a_rest_value_outside_the_limits_fails() -> None:
    def bend(data: dict[str, Any]) -> None:
        link(data, "left_shin")["joint"]["dofs"][0]["rest"] = math.radians(-10)

    assert "left_knee: rest -10.0 deg is outside 0.0 to 160.0 deg" in refused(bend)


def test_a_zero_pose_off_the_stock_humanoids_fails() -> None:
    def splay(data: dict[str, Any]) -> None:
        x, y, z = link(data, "left_hand")["origin"]
        link(data, "left_hand")["origin"] = (x, y + 0.1, z)

    assert "left_lower_arm to left_hand points" in refused(splay)


def test_overlapping_non_adjacent_colliders_fail() -> None:
    def fatten(data: dict[str, Any]) -> None:
        link(data, "left_thigh")["collider"]["radius"] = 0.2

    assert "right_thigh and left_thigh overlap by" in refused(fatten)


def test_inertia_that_is_not_positive_definite_fails() -> None:
    def break_inertia(data: dict[str, Any]) -> None:
        link(data, "head")["inertia"]["ixx"] = -1.0

    assert "head: principal moment" in refused(break_inertia)


def test_inertia_that_breaks_the_triangle_inequality_fails() -> None:
    def break_inertia(data: dict[str, Any]) -> None:
        inertia = link(data, "head")["inertia"]
        inertia["izz"] = 3 * (inertia["ixx"] + inertia["iyy"])

    assert "head: principal moments" in refused(break_inertia)


def test_a_spherical_joint_off_the_frame_axes_fails() -> None:
    def turn(data: dict[str, Any]) -> None:
        link(data, "left_thigh")["joint"]["dofs"][0]["axis"] = (0.0, 1.0, 0.0)

    assert "left_thigh: a spherical joint turns about x, y and z, in order" in refused(turn)


def test_a_hinge_axis_that_is_not_a_unit_vector_fails() -> None:
    def stretch(data: dict[str, Any]) -> None:
        dof = link(data, "left_shin")["joint"]["dofs"][0]
        dof["axis"] = tuple(5 * value for value in dof["axis"])

    assert "left_knee: axis" in refused(stretch)


def test_an_infinite_value_fails() -> None:
    def infinite(data: dict[str, Any]) -> None:
        link(data, "head")["mass"] = math.inf

    assert "finite number" in refused(infinite)


def test_two_dofs_with_one_name_fail() -> None:
    def rename(data: dict[str, Any]) -> None:
        link(data, "left_shin")["joint"]["dofs"][0]["name"] = "right_knee"

    assert "two DOFs share a name: right_knee" in refused(rename)


def test_an_articulation_root_that_is_not_a_link_fails() -> None:
    def rename(data: dict[str, Any]) -> None:
        data["articulation_root"] = "chest"

    assert "the articulation root chest is not a Link" in refused(rename)


def test_a_second_root_fails() -> None:
    def cut(data: dict[str, Any]) -> None:
        torso = link(data, "torso")
        torso["parent"], torso["joint"] = None, None

    assert "2 root Links: pelvis, torso" in refused(cut)


def _published() -> dict[str, tuple[CanonicalJoint, JointConfig, float]]:
    return {
        dof: (joint, settings_, inertia)
        for joint, settings_ in PROXY.joints.items()
        for dof, inertia in zip(
            dof_names(joint, len(settings_.lower_deg)),
            settings_.stock_moved_inertia_kg_m2,
            strict=True,
        )
    }


def _dofs(spec: PhysicsProxySpec) -> list[Dof]:
    return [dof for link in spec.links for dof in (link.joint.dofs if link.joint else ())]


@settings(max_examples=10, deadline=None)
@given(total_mass_kg=st.floats(30.0, 90.0), limb_radius=st.floats(0.6, 1.4))
def test_arm_trunk_and_neck_dofs_keep_the_stock_natural_frequency_and_damping_ratio(
    total_mass_kg: float, limb_radius: float
) -> None:
    """Their gains scale with the inertia each DOF moves, armature included, so stiffness over
    that inertia and the damping ratio are the published ones on the stock humanoid's inertia."""
    spec, _ = build(limb_radius, total_mass_kg=total_mass_kg)
    moved = moved_inertias(spec)
    published = _published()
    checked = 0
    for dof in _dofs(spec):
        joint, settings_, stock = published[dof.name]
        if joint.is_leg:
            continue
        hers = moved[dof.name] + dof.armature
        theirs = stock + dof.armature
        assert dof.stiffness / hers == pytest.approx(settings_.stiffness / theirs, rel=1e-9)
        assert dof.damping / math.sqrt(dof.stiffness * hers) == pytest.approx(
            settings_.damping / math.sqrt(settings_.stiffness * theirs), rel=1e-9
        )
        checked += 1
    assert checked == 14


@settings(max_examples=10, deadline=None)
@given(total_mass_kg=st.floats(30.0, 90.0), limb_radius=st.floats(0.6, 1.4))
def test_leg_dofs_have_the_stock_stance_authority(total_mass_kg: float, limb_radius: float) -> None:
    """Hip, knee and ankle stiffness over m g h, h the centre-of-mass height, is the stock
    humanoid's, and damping scales with stiffness."""
    spec, _ = build(limb_radius, total_mass_kg=total_mass_kg)
    weight_moment = total_mass_kg * centre_of_mass_height(spec)
    stock = PROXY.stock.total_mass_kg * PROXY.stock.com_height_m
    published = _published()
    legs = [dof for dof in _dofs(spec) if published[dof.name][0].is_leg]
    assert len(legs) == 14
    for dof in legs:
        settings_ = published[dof.name][1]
        assert dof.stiffness / weight_moment == pytest.approx(settings_.stiffness / stock, rel=1e-9)
        assert dof.damping / dof.stiffness == pytest.approx(
            settings_.damping / settings_.stiffness, rel=1e-9
        )


@settings(max_examples=10, deadline=None)
@given(total_mass_kg=st.floats(30.0, 90.0), limb_radius=st.floats(0.6, 1.4))
def test_every_effort_limit_is_its_gear_times_one_mass_and_leg_length_ratio(
    total_mass_kg: float, limb_radius: float
) -> None:
    spec, _ = build(limb_radius, total_mass_kg=total_mass_kg)
    ratio = (
        total_mass_kg * leg_length(spec) / (PROXY.stock.total_mass_kg * PROXY.stock.leg_length_m)
    )
    published = _published()
    for dof in _dofs(spec):
        assert dof.effort_limit == pytest.approx(published[dof.name][1].gear * ratio, rel=1e-9)


def test_the_centre_of_mass_height_is_measured_from_the_lowest_collider_point() -> None:
    """Lifting the whole body leaves it unchanged; it lies within the body's height."""
    spec, _ = build()
    lifted = PhysicsProxySpec.model_validate(
        spec.model_dump()
        | {
            "links": tuple(
                link.model_copy(update={"origin": g.add(link.origin, (0.0, 0.0, 0.3))})
                for link in spec.links
            )
        }
    )
    assert centre_of_mass_height(lifted) == pytest.approx(centre_of_mass_height(spec), abs=1e-12)
    assert 0.3 < centre_of_mass_height(spec) / _height(spec) < 0.7


def _height(spec: PhysicsProxySpec) -> float:
    bounds = [collider_bounds(placed(link)) for link in spec.links]
    return max(high[2] for _, high in bounds) - min(low[2] for low, _ in bounds)


def test_the_spec_hash_does_not_depend_on_string_hashing() -> None:
    """Python orders a set of strings by a hash it seeds anew in each process. Summed in set order,
    the moved inertias changed in their last bits, and the spec hash with them, from one verify
    run to the next (build/checks/m35-close/verify-sim-seed*.log)."""
    script = (
        "import sys; sys.path.insert(0, 'tests/unit')\n"
        "from test_proxy import build\n"
        "print(build()[0].spec_hash())\n"
    )
    hashes = {
        subprocess.run(
            [sys.executable, "-c", script],
            env=os.environ | {"PYTHONHASHSEED": str(seed)},
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for seed in (1, 2, 3)
    }
    assert len(hashes) == 1, hashes
