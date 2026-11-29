"""Intake: load a SourceAsset in Blender and write what the VisualRig is at rest.

Runs inside Blender. `verify fast` starts it (verify/intake.py):

    blender --background --factory-startup --python-use-system-env --python-exit-code 1
        --python src/rig2sim/blender/intake.py -- --source <file> --out <directory>
        --metres-per-mmd-unit <scale>

It writes skeleton.json, mesh_statistics.json, vertices.json and bone_map.json into the
directory. Only the
loader knows the format of the SourceAsset. Everything after it reads plain Blender data.
"""

import argparse
import hashlib
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import addon_utils
import bpy

from rig2sim.core.bone_map import propose_bone_map
from rig2sim.core.mesh import BoneDeformation, DominantVertices, MeshStatistics
from rig2sim.core.skeleton import Bone, BoneCopy, VisualSkeleton
from rig2sim.core.units import position_from_blender, quaternion_from_blender


@dataclass(frozen=True)
class Loaded:
    """What a loader knows about the SourceAsset that plain Blender data does not show."""

    importer: str
    copies: dict[str, BoneCopy]
    simulated: frozenset[str]


MMD_DYNAMIC_RIGID_TYPES = {"1", "2"}
"""MMD Tools rigid types "Physics" and "Physics + Bone": the body moves the bone. Type "0"
is a body that follows its bone."""


def load_pmx(source: Path, metres_per_unit: float) -> Loaded:
    """Import with MMD Tools, which converts the Y-up PMX axes to Blender's Z-up. Bones keep
    the names the SourceAsset gives them."""
    module = next((m for m in addon_utils.modules() if m.__name__.endswith(".mmd_tools")), None)
    if module is None:
        raise SystemExit("MMD Tools is not installed in this Blender, so it cannot load a PMX")
    addon_utils.enable(module.__name__, default_set=False)
    bpy.ops.mmd_tools.import_model(
        filepath=str(source),
        scale=metres_per_unit,
        types={"MESH", "ARMATURE", "PHYSICS"},
        rename_bones=False,
        log_level="ERROR",
    )
    copies: dict[str, BoneCopy] = {}
    for pose_bone in the_armature().pose.bones:
        mmd = pose_bone.mmd_bone
        copied = mmd.additional_transform_bone
        if copied and (mmd.has_additional_rotation or mmd.has_additional_location):
            copies[pose_bone.name] = BoneCopy(
                bone=copied,
                influence=mmd.additional_transform_influence,
                rotation=mmd.has_additional_rotation,
                location=mmd.has_additional_location,
            )
    version = ".".join(str(part) for part in addon_utils.module_bl_info(module)["version"])
    return Loaded(
        importer=f"MMD Tools {version}",
        copies=copies,
        simulated=frozenset(
            rigid.mmd_rigid.bone
            for rigid in bpy.data.objects
            if rigid.mmd_type == "RIGID_BODY"
            and rigid.mmd_rigid.type in MMD_DYNAMIC_RIGID_TYPES
            and rigid.mmd_rigid.bone
        ),
    )


LOADERS: dict[str, Callable[[Path, float], Loaded]] = {".pmx": load_pmx}


def the_armature() -> bpy.types.Object:
    armatures = [item for item in bpy.data.objects if item.type == "ARMATURE"]
    if len(armatures) != 1:
        raise SystemExit(f"a VisualRig has one armature; this SourceAsset has {len(armatures)}")
    return armatures[0]


def read_bones(armature: bpy.types.Object, loaded: Loaded, scale_length: float) -> list[Bone]:
    world = armature.matrix_world
    return [
        Bone(
            name=bone.name,
            parent=bone.parent.name if bone.parent else None,
            head=position_from_blender(world @ bone.head_local, scale_length),
            tail=position_from_blender(world @ bone.tail_local, scale_length),
            rotation=quaternion_from_blender((world @ bone.matrix_local).to_quaternion()),
            deform=bone.use_deform,
            copies=loaded.copies.get(bone.name),
            simulated=bone.name in loaded.simulated,
        )
        for bone in armature.data.bones
    ]


class Box:
    """The box around the points added to it."""

    def __init__(self) -> None:
        self.low = [math.inf] * 3
        self.high = [-math.inf] * 3

    def add(self, point: tuple[float, float, float]) -> None:
        for axis, value in enumerate(point):
            self.low[axis] = min(self.low[axis], value)
            self.high[axis] = max(self.high[axis], value)


def read_mesh(
    armature: bpy.types.Object, scale_length: float
) -> tuple[MeshStatistics, DominantVertices]:
    """Read the mesh the armature deforms, at rest. A vertex counts in the statistics for every
    bone it carries a non-zero weight for, and among the dominant vertices for the bone it
    carries the largest weight for."""
    meshes = [
        item
        for item in bpy.data.objects
        if item.type == "MESH"
        and any(m.type == "ARMATURE" and m.object == armature for m in item.modifiers)
    ]
    if not meshes:
        raise SystemExit("the armature of this SourceAsset deforms no mesh")
    bones = {bone.name for bone in armature.data.bones}
    everything = Box()
    by_bone: dict[str, tuple[list[int], Box]] = {}
    dominant: dict[str, list[tuple[float, float, float]]] = {}
    unweighted = 0
    for mesh in meshes:
        groups = {group.index: group.name for group in mesh.vertex_groups if group.name in bones}
        world = mesh.matrix_world
        for vertex in mesh.data.vertices:
            point = tuple(world @ vertex.co)
            everything.add(point)
            heaviest: tuple[float, str] | None = None
            for element in vertex.groups:
                name = groups.get(element.group)
                if name is None or element.weight <= 0:
                    continue
                count, box = by_bone.setdefault(name, ([0], Box()))
                count[0] += 1
                box.add(point)
                if heaviest is None or element.weight > heaviest[0]:
                    heaviest = (element.weight, name)
            if heaviest is None:
                unweighted += 1
            else:
                dominant.setdefault(heaviest[1], []).append(point)
    polygons = [polygon for mesh in meshes for polygon in mesh.data.polygons]
    statistics = MeshStatistics(
        meshes=len(meshes),
        vertices=sum(len(mesh.data.vertices) for mesh in meshes),
        faces=len(polygons),
        triangles=sum(polygon.loop_total - 2 for polygon in polygons),
        materials=len({m.name for mesh in meshes for m in mesh.data.materials if m}),
        low=position_from_blender(everything.low, scale_length),
        high=position_from_blender(everything.high, scale_length),
        unweighted_vertices=unweighted,
        deformation={
            name: BoneDeformation(
                vertices=count[0],
                low=position_from_blender(box.low, scale_length),
                high=position_from_blender(box.high, scale_length),
            )
            for name, (count, box) in by_bone.items()
        },
    )
    return statistics, DominantVertices(
        by_bone={
            name: tuple(position_from_blender(point, scale_length) for point in points)
            for name, points in dominant.items()
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the intake files of one SourceAsset.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metres-per-mmd-unit", type=float, required=True)
    arguments = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    source: Path = arguments.source

    loader = LOADERS.get(source.suffix.lower())
    if loader is None:
        raise SystemExit(
            f"intake has no loader for {source.suffix} files, only for {', '.join(LOADERS)}"
        )
    bpy.ops.wm.read_factory_settings(use_empty=True)
    loaded = loader(source, arguments.metres_per_mmd_unit)
    armature = the_armature()
    scale_length = bpy.context.scene.unit_settings.scale_length

    skeleton = VisualSkeleton(
        source=source.as_posix(),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        blender=".".join(str(part) for part in bpy.app.version),
        importer=loaded.importer,
        bones=tuple(read_bones(armature, loaded, scale_length)),
    )
    statistics, vertices = read_mesh(armature, scale_length)
    arguments.out.mkdir(parents=True, exist_ok=True)
    for name, written, indent in (
        ("skeleton.json", skeleton, 1),
        ("mesh_statistics.json", statistics, 1),
        ("vertices.json", vertices, None),
        ("bone_map.json", propose_bone_map(skeleton), 1),
    ):
        (arguments.out / name).write_text(written.model_dump_json(indent=indent), encoding="utf-8")
    print(f"[intake] {len(skeleton.bones)} bones of {skeleton.source} written to {arguments.out}")


if __name__ == "__main__":
    main()
