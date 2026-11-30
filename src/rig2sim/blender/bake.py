"""Bake: key a BakePlan onto the VisualRig, simulate its SecondaryMotion, measure, and render.

Runs inside Blender. `verify all` starts it (verify/bake.py), with the same environment as the
intake:

    blender --background --factory-startup --python-use-system-env --python-exit-code 1
        --python src/rig2sim/blender/bake.py -- --source <file> --metres-per-mmd-unit <scale>
        --substeps-per-frame <n> --solver-iterations <n> --plan <plan.json> --out <directory>

It loads the SourceAsset as intake does, mutes the rig's IK, keys the plan's bones, builds the
SourceAsset's own rigid bodies with MMD Tools and bakes them over the keyed animation, in a rigid
body world with the given substeps per frame and solver iterations (config/vodyanitsa.toml,
[secondary]). Into the directory it writes measurements.json (core/bake.py BakeMeasurements),
rigid_bodies.npz (every rigid body's pose in every frame, and every joint's frame and limits, for
core/secondary.py), baked.blend, and clip.mp4: the plan's clip frames, after the lead-in, seen
from the plan's camera. With --no-render it writes rigid_bodies.npz and baked.blend alone.
"""

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from rig2sim.blender.intake import MMD_DYNAMIC_RIGID_TYPES, load_pmx, the_armature
from rig2sim.core import geometry as g
from rig2sim.core.bake import BakeMeasurements, BakePlan, CopyError
from rig2sim.core.thresholds import BAKE_REST_ANGLE_TOLERANCE_RAD, BAKE_REST_POSITION_TOLERANCE_M
from rig2sim.core.units import blender_from_quaternion, quaternion_from_blender

RESOLUTION = (1280, 720)
RENDER_SAMPLES = 16
LENS_MM = 35
SKY = (0.30, 0.32, 0.36)
FLOOR_SQUARE_M = 0.5
FLOOR_SIZE_M = 40.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake a BakePlan onto the VisualRig.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--metres-per-mmd-unit", type=float, required=True)
    parser.add_argument("--substeps-per-frame", type=int, required=True)
    parser.add_argument("--solver-iterations", type=int, required=True)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    plan = BakePlan.model_validate_json(arguments.plan.read_text(encoding="utf-8"))
    out: Path = arguments.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_pmx(arguments.source, arguments.metres_per_mmd_unit)
    armature = the_armature()
    if armature.matrix_world != Matrix.Identity(4):
        raise SystemExit("the Bake keys bones in the world frame; this armature is moved in it")
    scene = bpy.context.scene
    unit = scene.unit_settings.scale_length
    frames = len(plan.keys)
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.fps = plan.fps

    muted = mute_ik(armature)
    rest_error = None if plan.rest_keys is None else rest_pose_error(armature, plan, unit)
    key_plan(armature, plan, unit)
    stage(scene, plan)

    scene.frame_set(1)
    root = armature.parent
    bpy.context.view_layer.objects.active = root
    bpy.ops.mmd_tools.build_rig()
    rigid_bodies = [item for item in bpy.data.objects if item.mmd_type == "RIGID_BODY"]
    joints = [item for item in bpy.data.objects if item.mmd_type == "JOINT"]
    for item in bpy.data.objects:
        if item.rigid_body or item.rigid_body_constraint or item.type == "EMPTY":
            item.hide_render = True
    world = scene.rigidbody_world
    world.substeps_per_frame = arguments.substeps_per_frame
    world.solver_iterations = arguments.solver_iterations
    cache = world.point_cache
    cache.frame_start, cache.frame_end = 1, frames
    started = time.perf_counter()
    with bpy.context.temp_override(scene=scene, point_cache=cache):
        bpy.ops.ptcache.bake(bake=True)
    print(
        f"[bake] rigid body world: {world.substeps_per_frame} substeps per frame, "
        f"{world.solver_iterations} solver iterations, {frames} frames baked in "
        f"{time.perf_counter() - started:.1f} s"
    )

    active_ik = tuple(
        f"{bone.name}: {constraint.name}"
        for bone in armature.pose.bones
        for constraint in bone.constraints
        if constraint.type == "IK" and not constraint.mute
    )
    scene.frame_set(1)
    joint_frames = [joint_frame(joint, unit) for joint in joints]
    measured = measure(armature, plan, unit, rigid_bodies)
    index = {item.name: number for number, item in enumerate(rigid_bodies)}
    with (out / "rigid_bodies.npz").open("wb") as file:
        np.savez(
            file,
            names=np.array([item.name for item in rigid_bodies]),
            dynamic=np.array(
                [item.mmd_rigid.type in MMD_DYNAMIC_RIGID_TYPES for item in rigid_bodies]
            ),
            joints=np.array(
                [
                    (
                        index[joint.rigid_body_constraint.object1.name],
                        index[joint.rigid_body_constraint.object2.name],
                    )
                    for joint in joints
                ],
                dtype=np.int64,
            ).reshape(-1, 2),
            joint_frames=np.array(joint_frames, dtype=np.float64).reshape(-1, 7),
            linear_limits=np.array(
                [limits(joint, "lin", unit) for joint in joints], dtype=np.float64
            ).reshape(-1, 3, 2),
            angular_limits=np.array(
                [limits(joint, "ang", 1.0) for joint in joints], dtype=np.float64
            ).reshape(-1, 3, 2),
            centres=np.asarray(measured.centres, dtype=np.float64) * unit,
            rotations=np.asarray(measured.body_rotations, dtype=np.float64),
        )
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "baked.blend"))
    if arguments.no_render:
        remove_constraints()
        return

    scene.frame_start = plan.lead_in + 1
    scene.render.filepath = str(out / "clip.mp4")
    bpy.ops.render.render(animation=True)
    rendered = bpy.data.movieclips.load(str(out / "clip.mp4"))

    measurements = BakeMeasurements(
        muted=muted,
        active_ik=active_ik,
        rest_position_error_m=None if rest_error is None else rest_error[0],
        rest_angle_error_rad=None if rest_error is None else rest_error[1],
        rest_worst_bone=None if rest_error is None else rest_error[2],
        rotations=measured.rotations,
        heads=measured.heads,
        copies=measured.copies,
        foot_lowest_m=measured.foot_lowest,
        rendered_frames=rendered.frame_duration,
        rendered_fps=rendered.fps,
    )
    (out / "measurements.json").write_text(measurements.model_dump_json(), encoding="utf-8")
    remove_constraints()
    print(f"[bake] {frames} frames of {plan.clip} baked, measured and rendered to {out}")


def remove_constraints() -> None:
    """Blender frees objects in no set order at exit, and a rigid body constraint freed after its
    bodies crashes it inside Bullet. Without the constraints it exits cleanly."""
    for item in [item for item in bpy.data.objects if item.rigid_body_constraint is not None]:
        bpy.data.objects.remove(item)


def mute_ik(armature: Any) -> tuple[str, ...]:
    """Mute every IK constraint, and the rotation limit MMD Tools adds to an IK chain."""
    muted: list[str] = []
    for bone in armature.pose.bones:
        for constraint in bone.constraints:
            if constraint.type == "IK" or constraint.name == "mmd_ik_limit_override":
                constraint.mute = True
                muted.append(f"{bone.name}: {constraint.name}")
    return tuple(muted)


def set_keys(armature: Any, plan: BakePlan, keys: Any, unit: float) -> None:
    for entry, (location, rotation) in zip(plan.keyed, keys, strict=True):
        bone = armature.pose.bones[entry.bone]
        bone.rotation_mode = "QUATERNION"
        bone.location = Vector(location) / unit
        bone.rotation_quaternion = Quaternion(blender_from_quaternion(rotation))


def rest_pose_error(armature: Any, plan: BakePlan, unit: float) -> tuple[float, float, str]:
    """With the rest keys set: the farthest any bone's head is from its rest place and the
    largest angle any bone turns from its rest orientation, and the bone with the larger share of
    its tolerance. The keys are cleared after."""
    set_keys(armature, plan, plan.rest_keys, unit)
    bpy.context.view_layer.update()
    position, angle, worst = 0.0, 0.0, ("", 0.0)
    for bone in armature.pose.bones:
        rest = bone.bone.matrix_local
        off = (bone.matrix.translation - rest.translation).length * unit
        turned = angle_between(bone.matrix.to_quaternion(), rest.to_quaternion())
        position, angle = max(position, off), max(angle, turned)
        share = max(off / BAKE_REST_POSITION_TOLERANCE_M, turned / BAKE_REST_ANGLE_TOLERANCE_RAD)
        if share > worst[1]:
            worst = (bone.name, share)
    identity = tuple((g.ORIGIN, g.IDENTITY) for _ in plan.keyed)
    set_keys(armature, plan, identity, unit)
    bpy.context.view_layer.update()
    return position, angle, worst[0]


def key_plan(armature: Any, plan: BakePlan, unit: float) -> None:
    """One linear key per frame per channel, frame 1 first."""
    action = bpy.data.actions.new("bake")
    armature.animation_data_create()
    armature.animation_data.action = action
    for column, entry in enumerate(plan.keyed):
        armature.pose.bones[entry.bone].rotation_mode = "QUATERNION"
        rows = [keys[column] for keys in plan.keys]
        channels = [
            ("rotation_quaternion", [blender_from_quaternion(rotation) for _, rotation in rows])
        ]
        if entry.parent_link is None:
            channels.append(
                ("location", [tuple(x / unit for x in location) for location, _ in rows])
            )
        for path, values in channels:
            for channel in range(len(values[0])):
                curve = action.fcurve_ensure_for_datablock(
                    armature, f'pose.bones["{entry.bone}"].{path}', index=channel
                )
                curve.keyframe_points.add(len(values))
                curve.keyframe_points.foreach_set(
                    "co",
                    [
                        x
                        for frame, value in enumerate(values, start=1)
                        for x in (frame, value[channel])
                    ],
                )
                for point in curve.keyframe_points:
                    point.interpolation = "LINEAR"
                curve.update()


def stage(scene: Any, plan: BakePlan) -> None:
    """Camera keyed to the plan, a sun from the camera's side, a checker floor, and the render
    settings."""
    target = bpy.data.objects.new("camera target", None)
    scene.collection.objects.link(target)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.lens = LENS_MM
    scene.collection.objects.link(camera)
    scene.camera = camera
    track = camera.constraints.new(type="TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    for frame, (place, look) in enumerate(plan.camera, start=plan.lead_in + 1):
        camera.location = place
        camera.keyframe_insert("location", frame=frame)
        target.location = look
        target.keyframe_insert("location", frame=frame)

    first, look = plan.camera[0]
    toward = Vector(look) - Vector(first)
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    # A sun shines along its -z: turned by x then z, it travels at the z turn plus 90 degrees. This
    # one travels 30 degrees off the camera's first view, from behind the camera's shoulder.
    sun.rotation_euler = (math.radians(50), 0.0, math.atan2(toward.y, toward.x) - math.radians(60))
    scene.collection.objects.link(sun)

    bpy.ops.mesh.primitive_plane_add(size=FLOOR_SIZE_M)
    floor = bpy.context.object
    material = bpy.data.materials.new("floor")
    nodes = material.node_tree.nodes
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    checker = nodes.new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = FLOOR_SIZE_M / FLOOR_SQUARE_M
    checker.inputs["Color1"].default_value = (0.55, 0.56, 0.58, 1.0)
    checker.inputs["Color2"].default_value = (0.42, 0.43, 0.45, 1.0)
    material.node_tree.links.new(checker.outputs["Color"], shader.inputs["Base Color"])
    floor.data.materials.append(material)

    world = bpy.data.worlds.new("world")
    background = next(node for node in world.node_tree.nodes if node.type == "BACKGROUND")
    background.inputs["Color"].default_value = (*SKY, 1.0)
    scene.world = world
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = RENDER_SAMPLES
    scene.render.resolution_x, scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    image = scene.render.image_settings
    if "media_type" in type(image).bl_rna.properties:  # Blender 5 offers FFMPEG only for video
        image.media_type = "VIDEO"
    image.file_format = "FFMPEG"
    ffmpeg = scene.render.ffmpeg
    ffmpeg.format = "MPEG4"
    ffmpeg.codec = "H264"
    ffmpeg.constant_rate_factor = "HIGH"
    scene.render.use_file_extension = False


class Measured:
    def __init__(self) -> None:
        self.rotations: list[tuple[g.Quaternion, ...]] = []
        self.heads: list[tuple[g.Vector, ...]] = []
        self.copies: tuple[CopyError, ...] = ()
        self.foot_lowest: dict[str, tuple[float, ...]] = {}
        self.centres: list[list[tuple[float, float, float]]] = []
        self.body_rotations: list[list[g.Quaternion]] = []


def measure(armature: Any, plan: BakePlan, unit: float, rigid_bodies: list[Any]) -> Measured:
    """Every frame, in order: the keyed bones' rotations, the measured bones' heads, how far each
    copy strays from its bone's motion, each foot's lowest vertex, and every rigid body's centre
    and rotation."""
    scene = bpy.context.scene
    bones = armature.pose.bones
    feet = foot_vertices(armature, plan)
    worst: dict[tuple[str, str], tuple[float, float, int]] = dict.fromkeys(
        plan.copies, (0.0, 0.0, 0)
    )
    lowest: dict[str, list[float]] = {side: [] for side in feet}
    found = Measured()
    for frame in range(1, len(plan.keys) + 1):
        scene.frame_set(frame)
        found.rotations.append(
            tuple(
                quaternion_from_blender(bones[entry.bone].rotation_quaternion)
                for entry in plan.keyed
            )
        )
        found.heads.append(
            tuple(
                tuple(x * unit for x in armature.matrix_world @ bones[name].head)
                for name in plan.measured_bones
            )
        )
        for copy, source in plan.copies:
            off, turned = copy_error(bones[copy], bones[source], unit)
            before = worst[(copy, source)]
            worst[(copy, source)] = (
                max(before[0], off),
                max(before[1], turned),
                frame - 1 if turned > before[1] else before[2],
            )
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for side, by_mesh in feet.items():
            heights = [
                lowest_height(mesh.evaluated_get(depsgraph), vertices) for mesh, vertices in by_mesh
            ]
            lowest[side].append(min(heights) * unit)
        found.centres.append([tuple(body.matrix_world.translation) for body in rigid_bodies])
        found.body_rotations.append(
            [quaternion_from_blender(body.matrix_world.to_quaternion()) for body in rigid_bodies]
        )
    found.copies = tuple(
        CopyError(bone=copy, source=source, position_m=off, angle_rad=turned, frame=at)
        for (copy, source), (off, turned, at) in worst.items()
    )
    found.foot_lowest = {side: tuple(values) for side, values in lowest.items()}
    return found


def copy_error(copy: Any, source: Any, unit: float) -> tuple[float, float]:
    """How far `copy` moved differently from `source`: the distance between where each one's
    motion takes the copy's rest head, and the angle between the two motions."""
    moved = copy.matrix @ copy.bone.matrix_local.inverted()
    wanted = source.matrix @ source.bone.matrix_local.inverted()
    head = copy.bone.head_local
    off = (moved @ head - wanted @ head).length * unit
    turned = angle_between(moved.to_quaternion(), wanted.to_quaternion())
    return off, turned


def angle_between(a: Quaternion, b: Quaternion) -> float:
    """The angle of the rotation from `a` to `b`, whichever sign either quaternion has."""
    return g.rotation_angle(quaternion_from_blender(a), quaternion_from_blender(b))


def foot_vertices(armature: Any, plan: BakePlan) -> dict[str, list[tuple[Any, Any]]]:
    """By side: each deformed mesh with the indices of its vertices whose heaviest bone weight is
    on one of that foot's bones."""
    out: dict[str, list[tuple[Any, Any]]] = {side: [] for side in plan.foot_bones}
    meshes = [
        item
        for item in bpy.data.objects
        if item.type == "MESH"
        and any(m.type == "ARMATURE" and m.object == armature for m in item.modifiers)
    ]
    bones = {bone.name for bone in armature.data.bones}
    for mesh in meshes:
        names = {group.index: group.name for group in mesh.vertex_groups if group.name in bones}
        heaviest: list[str | None] = []
        for vertex in mesh.data.vertices:
            weights = [
                (item.weight, names[item.group]) for item in vertex.groups if item.group in names
            ]
            heaviest.append(max(weights)[1] if weights else None)
        for side, foot in plan.foot_bones.items():
            indices = np.array(
                [i for i, bone in enumerate(heaviest) if bone in foot], dtype=np.int64
            )
            if len(indices):
                out[side].append((mesh, indices))
    for side, found in out.items():
        if not found:
            raise SystemExit(f"no vertex of the VisualRig follows the {side} foot's bones")
    return out


def joint_frame(joint: Any, unit: float) -> tuple[float, ...]:
    """Where the joint's empty is, and how it is turned: Bullet fixes this frame in each of the
    two bodies when the rigid body world starts, on the cache's first frame."""
    matrix = joint.matrix_world
    return (
        *(x * unit for x in matrix.translation),
        *quaternion_from_blender(matrix.to_quaternion()),
    )


def limits(joint: Any, kind: str, unit: float) -> list[tuple[float, float]]:
    """Lower and upper limit per axis of the joint's frame, NaN for an axis Bullet leaves free:
    its limit off, or the lower limit above the upper."""
    constraint = joint.rigid_body_constraint
    out: list[tuple[float, float]] = []
    for axis in "xyz":
        lower = getattr(constraint, f"limit_{kind}_{axis}_lower") * unit
        upper = getattr(constraint, f"limit_{kind}_{axis}_upper") * unit
        used = getattr(constraint, f"use_limit_{kind}_{axis}") and lower <= upper
        out.append((lower, upper) if used else (math.nan, math.nan))
    return out


def lowest_height(evaluated: Any, vertices: Any) -> float:
    count = len(evaluated.data.vertices)
    points = np.empty(count * 3)
    evaluated.data.vertices.foreach_get("co", points)
    points = points.reshape(count, 3)[vertices]
    world = np.array(evaluated.matrix_world)
    return float((points @ world[:3, :3].T + world[:3, 3])[:, 2].min())


if __name__ == "__main__":
    main()
