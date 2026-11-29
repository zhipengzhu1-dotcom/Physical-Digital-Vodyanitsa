"""Render the kinematic replay of a ReferenceMotion on its PhysicsProxy, for review by eye.

Runs inside Blender, headless:

    blender -b --factory-startup -P src/rig2sim/blender/replay.py -- <input.json> <out.mp4>

`verify` writes the input: the Colliders of every Link in its frame, and every Link's pose in
every frame, from core forward kinematics, rotations already scalar first as Blender takes them.
Each Collider becomes a solid primitive on an empty that carries its Link's keys. Links whose
joint the retarget adjusted in a frame are drawn orange in that frame. The camera follows the
torso from the front left.
"""

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import bpy  # pyright: ignore[reportMissingImports]

CAMERA_OFFSET = (2.6, 2.6, 0.5)
RESOLUTION = (960, 540)
STEADY = (0.55, 0.62, 0.72, 1.0)
ADJUSTED = (0.95, 0.55, 0.15, 1.0)


def main() -> None:
    source, out = (Path(arg) for arg in sys.argv[sys.argv.index("--") + 1 :][:2])
    data: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    frames = len(data["poses"])
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.fps = int(data["fps"])
    empties = {name: _link(name, collider) for name, collider in data["colliders"].items()}
    for name, empty in empties.items():
        _key(empty, [frame[name] for frame in data["poses"]])
    _colour_adjusted(empties, data["adjusted"], frames)
    _ground()
    _camera(scene, [frame["torso"][0] for frame in data["poses"]])
    _render_settings(scene, out)
    bpy.ops.render.render(animation=True)


def _material(name: str, colour: tuple[float, float, float, float]) -> Any:
    material = bpy.data.materials.new(name)
    material.diffuse_color = colour
    return material


def _link(name: str, collider: dict[str, Any]) -> Any:
    empty = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(empty)
    empty.rotation_mode = "QUATERNION"
    for part in _shapes(collider):
        part.parent = empty
        part.data.materials.append(_material(f"{name}-{part.name}", STEADY))
    return empty


def _shapes(collider: dict[str, Any]) -> list[Any]:
    kind = collider["shape"]
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=collider["radius"], location=collider["center"])
        return [bpy.context.object]
    if kind == "box":
        bpy.ops.mesh.primitive_cube_add(size=2.0, location=collider["center"])
        box = bpy.context.object
        box.scale = collider["half_extents"]
        return [box]
    start, end, radius = collider["start"], collider["end"], collider["radius"]
    axis = [e - s for s, e in zip(start, end, strict=True)]
    length = math.sqrt(sum(a * a for a in axis))
    parts = []
    for point in (start, end):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=point)
        parts.append(bpy.context.object)
    if length > 1e-9:
        middle = [(s + e) / 2 for s, e in zip(start, end, strict=True)]
        bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=length, location=middle)
        cylinder = bpy.context.object
        cylinder.rotation_mode = "QUATERNION"
        cylinder.rotation_quaternion = _turn_z_onto([a / length for a in axis])
        parts.append(cylinder)
    return parts


def _turn_z_onto(direction: list[float]) -> tuple[float, float, float, float]:
    """Scalar-first quaternion turning +z onto a unit direction."""
    x, y, z = direction
    if z < -1 + 1e-9:
        return (0.0, 1.0, 0.0, 0.0)
    w = 1 + z
    norm = math.sqrt(w * w + y * y + x * x)
    return (w / norm, -y / norm, x / norm, 0.0)


def _key(empty: Any, poses: list[list[list[float]]]) -> None:
    """Key location and rotation in every frame, in bulk."""
    empty.animation_data_create()
    action = bpy.data.actions.new(f"{empty.name}-action")
    empty.animation_data.action = action
    for path, width, index in (("location", 3, 0), ("rotation_quaternion", 4, 1)):
        for channel in range(width):
            curve = _curve(action, empty, path, channel)
            curve.keyframe_points.add(len(poses))
            flat: list[float] = []
            for frame, pose in enumerate(poses):
                flat += [frame + 1, pose[index][channel]]
            curve.keyframe_points.foreach_set("co", flat)
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"
            curve.update()


def _curve(action: Any, owner: Any, path: str, channel: int) -> Any:
    """An F-curve on `action`. Blender 4.4 and later keep them in slots and layers."""
    if hasattr(action, "fcurve_ensure_for_datablock"):
        return action.fcurve_ensure_for_datablock(owner, path, index=channel)
    return action.fcurves.new(path, index=channel)


def _colour_adjusted(empties: dict[str, Any], adjusted: dict[str, list[int]], frames: int) -> None:
    """Key each adjusted Link's colour: orange in the frames its joint was adjusted."""
    for name, marked in adjusted.items():
        marks = set(marked)
        for part in empties[name].children:
            material = part.data.materials[0]
            for frame in range(1, frames + 1):
                material.diffuse_color = ADJUSTED if frame - 1 in marks else STEADY
                material.keyframe_insert("diffuse_color", frame=frame)


def _ground() -> None:
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 0.0, 0.0))
    plane = bpy.context.object
    plane.data.materials.append(_material("ground", (0.32, 0.33, 0.30, 1.0)))
    bpy.ops.object.modifier_add(type="WIREFRAME")
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 0.0, -0.001))
    bpy.context.object.data.materials.append(_material("floor", (0.18, 0.19, 0.18, 1.0)))
    plane.modifiers[0].thickness = 0.004
    plane.data.update()
    bpy.ops.object.select_all(action="DESELECT")
    plane.select_set(True)
    bpy.context.view_layer.objects.active = plane
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=79)
    bpy.ops.object.mode_set(mode="OBJECT")


def _camera(scene: Any, torso: list[list[float]]) -> None:
    target = bpy.data.objects.new("target", None)
    bpy.context.collection.objects.link(target)
    camera_data = bpy.data.cameras.new("camera")
    camera_data.lens = 35
    camera = bpy.data.objects.new("camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera
    track = camera.constraints.new(type="TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    smoothed = _smoothed(torso, 15)
    for frame, (x, y, z) in enumerate(smoothed, start=1):
        target.location = (x, y, max(z - 0.25, 0.6))
        target.keyframe_insert("location", frame=frame)
        camera.location = (x + CAMERA_OFFSET[0], y + CAMERA_OFFSET[1], z + CAMERA_OFFSET[2])
        camera.keyframe_insert("location", frame=frame)


def _smoothed(points: list[list[float]], half: int) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for index in range(len(points)):
        window = points[max(0, index - half) : index + half + 1]
        out.append(tuple(sum(p[i] for p in window) / len(window) for i in range(3)))  # pyright: ignore[reportArgumentType]
    return out


def _render_settings(scene: Any, out: Path) -> None:
    try:
        scene.render.engine = "BLENDER_WORKBENCH"
    except TypeError as error:  # the enum lists fewer engines than Blender has; its error, all
        named = re.findall(r"'(\w+)'", str(error))
        scene.render.engine = next(engine for engine in named if "WORKBENCH" in engine)
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "MATERIAL"
    scene.render.resolution_x, scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    world = bpy.data.worlds.new("world")
    world.color = (0.08, 0.09, 0.11)
    scene.world = world
    image = scene.render.image_settings
    if "media_type" in type(image).bl_rna.properties:  # Blender 5 offers FFMPEG only for video
        image.media_type = "VIDEO"
    image.file_format = "FFMPEG"
    ffmpeg = scene.render.ffmpeg
    ffmpeg.format = "MPEG4"
    ffmpeg.codec = "H264"
    ffmpeg.constant_rate_factor = "HIGH"
    scene.render.filepath = str(out)
    scene.render.use_file_extension = False


if __name__ == "__main__":
    main()
