"""Intake: what every bone of the VisualRig is to this repo, and whether the VisualRig can
become a PhysicsProxy at all."""

from collections import Counter
from enum import StrEnum

from rig2sim.core.bone_map import BoneMap, CanonicalJoint
from rig2sim.core.mesh import MeshStatistics
from rig2sim.core.skeleton import Bone, VisualSkeleton
from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    GROUND_TOLERANCE_M,
    STANDING_HEIGHT_RANGE_M,
    SYMMETRY_TOLERANCE_M,
)


class BoneKind(StrEnum):
    CANONICAL_JOINT = "CanonicalJoint"
    SECONDARY_MOTION = "SecondaryMotion"
    IGNORED = "ignored"


class ClassifiedBone(Frozen):
    bone: str
    kind: BoneKind
    moves_with: CanonicalJoint | None
    """The CanonicalJoint whose motion carries the bone: its own, the one it copies, or the
    nearest one above it. For SecondaryMotion, the one its chain hangs from."""
    note: str


class Check(Frozen):
    """One validator of the intake, with what it measured."""

    name: str
    measured: str
    failures: tuple[str, ...]


def classify_bones(
    skeleton: VisualSkeleton, mesh: MeshStatistics, bone_map: BoneMap
) -> tuple[ClassifiedBone, ...]:
    """Classify every bone, in the order the VisualSkeleton lists them. No bone is left out.

    A bone in the BoneMap is a CanonicalJoint. A bone the SourceAsset simulates, or one that
    hangs from such a bone, is SecondaryMotion. Every other bone is ignored: nothing drives
    it, so it keeps its rest pose on its parent or follows the bone it copies.
    """
    bones = {bone.name: bone for bone in skeleton.bones}
    classified: list[ClassifiedBone] = []
    for bone in skeleton.bones:
        joint = bone_map.joints.get(bone.name)
        chain = _simulated_chain(bone, bones)
        if joint is not None:
            classified.append(
                ClassifiedBone(
                    bone=bone.name, kind=BoneKind.CANONICAL_JOINT, moves_with=joint, note=""
                )
            )
        elif chain:
            anchor = chain[-1].parent
            note = (
                "simulated by the SourceAsset"
                if bone.simulated
                else f"hangs from simulated bone {chain[0].name}"
            )
            classified.append(
                ClassifiedBone(
                    bone=bone.name,
                    kind=BoneKind.SECONDARY_MOTION,
                    moves_with=None if anchor is None else _carrier(anchor, bones, bone_map),
                    note=note,
                )
            )
        else:
            classified.append(
                ClassifiedBone(
                    bone=bone.name,
                    kind=BoneKind.IGNORED,
                    moves_with=_carrier(bone.name, bones, bone_map),
                    note=_ignored_note(bone, mesh),
                )
            )
    return tuple(classified)


def _simulated_chain(bone: Bone, bones: dict[str, Bone]) -> list[Bone]:
    """The simulated bones at or above `bone`, nearest first. Empty when nothing above it is
    simulated."""
    chain: list[Bone] = []
    current: Bone | None = bone
    while current is not None:
        if current.simulated:
            chain.append(current)
        current = None if current.parent is None else bones[current.parent]
    return chain


def _carrier(
    name: str, bones: dict[str, Bone], bone_map: BoneMap, seen: frozenset[str] = frozenset()
) -> CanonicalJoint | None:
    """The CanonicalJoint whose motion moves this bone. A bone that fully copies the rotation
    of another moves with that one; any other bone moves with its parent."""
    if name in seen:
        return None
    joint = bone_map.joints.get(name)
    if joint is not None:
        return joint
    bone = bones[name]
    copies = bone.copies
    if copies is not None and copies.rotation and copies.influence == 1:
        return _carrier(copies.bone, bones, bone_map, seen | {name})
    if bone.parent is None:
        return None
    return _carrier(bone.parent, bones, bone_map, seen | {name})


def _ignored_note(bone: Bone, mesh: MeshStatistics) -> str:
    if not bone.deform:
        note = "not a deform bone"
    elif bone.name in mesh.deformation:
        note = "deform bone outside the BoneMap"
    else:
        note = "deforms no vertex"
    if bone.copies is None:
        return note
    return f"{note}; copies {bone.copies.bone} x{bone.copies.influence:g}"


def missing_limb_joints(bone_map: BoneMap) -> list[CanonicalJoint]:
    """The arm and leg joints no bone is mapped to. Any of them is the Stop condition of M1."""
    return [joint for joint in CanonicalJoint if joint.is_limb and bone_map.bone_of(joint) is None]


def validate_intake(
    skeleton: VisualSkeleton, mesh: MeshStatistics, bone_map: BoneMap
) -> tuple[Check, ...]:
    classified = classify_bones(skeleton, mesh, bone_map)
    return (
        _joints_mapped(skeleton, bone_map),
        _sides_symmetric(skeleton, bone_map),
        _standing_height(mesh),
        _feet_on_ground(mesh, classified),
        _bones_accounted_for(skeleton, mesh, classified),
    )


def _joints_mapped(skeleton: VisualSkeleton, bone_map: BoneMap) -> Check:
    names = {bone.name for bone in skeleton.bones}
    missing = [joint for joint in CanonicalJoint if bone_map.bone_of(joint) is None]
    unknown = [bone for bone in bone_map.joints if bone not in names]
    return Check(
        name="every CanonicalJoint mapped",
        measured=f"{len(CanonicalJoint) - len(missing)} of {len(CanonicalJoint)}",
        failures=(
            *(f"no bone is mapped to {joint.value}" for joint in missing),
            *(f"the BoneMap names {bone}, which the VisualRig does not have" for bone in unknown),
        ),
    )


def _sides_symmetric(skeleton: VisualSkeleton, bone_map: BoneMap) -> Check:
    """Each joint against the other side, mirrored in the plane x = 0. A joint on the centre
    line has to lie in that plane."""
    heads = {
        joint: skeleton.bone(bone).head
        for bone, joint in bone_map.joints.items()
        if any(bone == known.name for known in skeleton.bones)
    }
    mismatches: dict[CanonicalJoint, float] = {}
    for joint, (x, y, z) in heads.items():
        if joint.mirrored not in heads or joint.value.startswith("right_"):
            continue
        other_x, other_y, other_z = heads[joint.mirrored]
        if joint.is_limb:
            mismatches[joint] = max(abs(x + other_x), abs(y - other_y), abs(z - other_z))
        else:
            mismatches[joint] = abs(x)
    return Check(
        name="left and right sides symmetric",
        measured=(
            f"largest mismatch {max(mismatches.values()) * 1000:.2f} mm over "
            f"{len(mismatches)} comparisons (limit {SYMMETRY_TOLERANCE_M * 1000:g} mm)"
            if mismatches
            else "nothing to compare"
        ),
        failures=tuple(
            (
                f"{joint.value} and {joint.mirrored.value} differ by {mismatch * 1000:.2f} mm "
                "after mirroring"
                if joint.is_limb
                else f"{joint.value} is {mismatch * 1000:.2f} mm off the centre plane"
            )
            for joint, mismatch in mismatches.items()
            if mismatch > SYMMETRY_TOLERANCE_M
        ),
    )


def _standing_height(mesh: MeshStatistics) -> Check:
    """The top of the mesh above the ground plane z = 0."""
    lowest, highest = STANDING_HEIGHT_RANGE_M
    height = mesh.high[2]
    return Check(
        name="standing height plausible",
        measured=f"{height:.3f} m (plausible from {lowest:g} to {highest:g} m)",
        failures=()
        if lowest <= height <= highest
        else (
            f"the VisualRig stands {height:.3f} m tall: wrong units, wrong up axis, "
            "or not a standing humanoid",
        ),
    )


def foot_bones(
    mesh: MeshStatistics, classified: tuple[ClassifiedBone, ...]
) -> dict[CanonicalJoint, tuple[str, ...]]:
    """By ankle: the bones whose vertices are that foot. Every bone that moves with the ankle and
    moves a vertex, SecondaryMotion left out."""
    return {
        ankle: tuple(
            entry.bone
            for entry in classified
            if entry.moves_with is ankle
            and entry.kind is not BoneKind.SECONDARY_MOTION
            and entry.bone in mesh.deformation
        )
        for ankle in (CanonicalJoint.LEFT_ANKLE, CanonicalJoint.RIGHT_ANKLE)
    }


def _feet_on_ground(mesh: MeshStatistics, classified: tuple[ClassifiedBone, ...]) -> Check:
    """The lowest vertex that moves with each ankle, against the ground plane z = 0."""
    measured: list[str] = []
    failures: list[str] = []
    for ankle, bones in foot_bones(mesh, classified).items():
        soles = [mesh.deformation[bone].low[2] for bone in bones]
        if not soles:
            failures.append(f"no vertex moves with {ankle.value}")
            continue
        measured.append(f"{ankle.value} lowest vertex at {min(soles) * 1000:+.1f} mm")
        if abs(min(soles)) > GROUND_TOLERANCE_M:
            failures.append(
                f"the lowest vertex that moves with {ankle.value} is "
                f"{min(soles) * 1000:+.1f} mm from the ground plane"
            )
    return Check(
        name="feet on the ground plane",
        measured=f"{', '.join(measured) or 'no foot found'} "
        f"(limit {GROUND_TOLERANCE_M * 1000:g} mm)",
        failures=tuple(failures),
    )


def _bones_accounted_for(
    skeleton: VisualSkeleton, mesh: MeshStatistics, classified: tuple[ClassifiedBone, ...]
) -> Check:
    """`classify_bones` gives every bone a class. What is left to check is that no bone that
    deforms the mesh would be left behind when the CanonicalJoints move."""
    names = {bone.name for bone in skeleton.bones}
    kinds = Counter(entry.kind for entry in classified)
    return Check(
        name="every bone classified, none left behind",
        measured=(
            f"{len(classified)} bones, {sum(bone.deform for bone in skeleton.bones)} marked "
            f"as deform bones, {len(mesh.deformation)} that deform vertices: "
            + ", ".join(f"{kinds[kind]} {kind.value}" for kind in BoneKind)
        ),
        failures=(
            *(
                f"the mesh statistics name {bone}, which the VisualRig does not have"
                for bone in mesh.deformation
                if bone not in names
            ),
            *(
                f"{entry.bone} deforms {mesh.deformation[entry.bone].vertices} vertices and "
                "moves with no CanonicalJoint"
                for entry in classified
                if entry.moves_with is None and entry.bone in mesh.deformation
            ),
        ),
    )


def render_report(
    skeleton: VisualSkeleton, mesh: MeshStatistics, bone_map: BoneMap, checks: tuple[Check, ...]
) -> str:
    """The intake report in Markdown, with one table row for every bone."""
    classified = classify_bones(skeleton, mesh, bone_map)
    parents = {bone.name: bone.parent for bone in skeleton.bones}
    lines = [
        "# Intake report",
        "",
        f"- SourceAsset: `{skeleton.source}`, sha256 `{skeleton.source_sha256}`",
        f"- Loaded with Blender {skeleton.blender} and {skeleton.importer}",
        f"- Mesh: {mesh.meshes} mesh objects, {mesh.vertices} vertices, {mesh.faces} faces, "
        f"{mesh.triangles} triangles, {mesh.materials} materials, "
        f"{mesh.unweighted_vertices} vertices that no bone deforms",
        f"- Bounds in metres, Z-up: {_point(mesh.low)} to {_point(mesh.high)}",
        "",
        "## Validators",
        "",
        "| Check | Measured | Result |",
        "| :--- | :--- | :--- |",
        *(
            _row(check.name, check.measured, "; ".join(check.failures) or "pass")
            for check in checks
        ),
        "",
        "## Proposed BoneMap",
        "",
        "| CanonicalJoint | Bone | Head in metres |",
        "| :--- | :--- | :--- |",
    ]
    for joint in CanonicalJoint:
        bone = bone_map.bone_of(joint)
        known = bone is not None and bone in parents
        lines.append(
            _row(
                joint.value,
                bone or "not mapped",
                _point(skeleton.bone(bone).head) if bone is not None and known else "",
            )
        )
    lines += [
        "",
        "## Classification of every bone",
        "",
        "| Bone | Class | Moves with | Vertices | Parent | Note |",
        "| :--- | :--- | :--- | ---: | :--- | :--- |",
    ]
    for entry in classified:
        deformation = mesh.deformation.get(entry.bone)
        lines.append(
            _row(
                entry.bone,
                entry.kind.value,
                entry.moves_with.value if entry.moves_with is not None else "",
                str(deformation.vertices) if deformation is not None else "0",
                parents[entry.bone] or "",
                entry.note,
            )
        )
    return "\n".join(lines) + "\n"


def _point(point: tuple[float, float, float]) -> str:
    return "(" + ", ".join(f"{value:+.4f}" for value in point) + ")"


def _row(*cells: str) -> str:
    return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"
