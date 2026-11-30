"""The `verify fast` check of M3: retarget the stock dance clip to the PhysicsProxy, write the
ReferenceMotion to build/motion/, read the file back, validate it, and render its kinematic
replay with Blender when the motion has changed.

The stock clip is Isaac Lab's, inside the sim dependency group. Without it, or without an intake
on this host, nothing is built and the check says so.
"""

import hashlib
import json
import os
import sysconfig
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from rig2sim.core import geometry as g
from rig2sim.core.config import load_config
from rig2sim.core.motion import (
    CONTROL_RATE_HZ,
    FIELDS,
    Clip,
    ReferenceMotionRecord,
    motion_checks,
)
from rig2sim.core.proxy_spec import Box, PhysicsProxySpec
from rig2sim.core.retarget import retarget
from rig2sim.core.stack import load_stack_pin
from rig2sim.core.units import (
    blender_from_quaternion,
    motion_loader_from_quaternion,
    quaternion_from_motion_loader,
)
from rig2sim.verify.host import blender_executable
from rig2sim.verify.process import run_logged
from rig2sim.verify.proxy import built_spec
from rig2sim.verify.repo import BUILD_DIR, CONFIG, REPO_ROOT, STACK_TOML

STOCK_CLIP_IN_PACKAGES = Path("isaaclab_tasks/contrib/humanoid_amp/motions/humanoid_dance.npz")
MOTION_DIR = BUILD_DIR / "motion"
MOTION_FILE = MOTION_DIR / "dance.npz"
RECORD_FILE = MOTION_DIR / "reference_motion.json"
REPLAY_FILE = MOTION_DIR / "replay.mp4"
REPLAY_KEY = MOTION_DIR / "replay.key"
REPLAY_SCRIPT = REPO_ROOT / "src" / "rig2sim" / "blender" / "replay.py"


def stock_clip() -> Path:
    return Path(sysconfig.get_paths()["purelib"]) / STOCK_CLIP_IN_PACKAGES


def reference_motion_holds() -> bool:
    spec = built_spec()
    if spec is None:
        print("ReferenceMotion: no PhysicsProxySpec on this host, so no motion was built")
        return True
    source = stock_clip()
    if not source.exists():
        print("ReferenceMotion: the sim dependency group is not installed, so the stock clip is")
        print(f"not here ({STOCK_CLIP_IN_PACKAGES.as_posix()}) and no motion was built")
        return True
    stock, _ = read_clip(source)
    proxy = load_config(CONFIG).proxy
    stock_foot = Box(center=proxy.stock.foot_center_m, half_extents=proxy.stock.foot_half_extents_m)
    try:
        result = retarget(stock, spec, stock_foot, proxy.stock.leg_length_m, proxy.rest_clearance_m)
    except ValueError as error:
        print(f"FAIL  Retarget: {error}")
        return False
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    write_clip(MOTION_FILE, result.clip, spec.spec_hash())
    record = ReferenceMotionRecord(
        spec_hash=spec.spec_hash(),
        source=STOCK_CLIP_IN_PACKAGES.as_posix(),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_fps=stock.fps,
        fps=result.clip.fps,
        frames=result.clip.frames,
        dance_frames=result.clip.dance_frames or result.clip.frames,
        adjustments=result.adjustments,
        double_support_frames=result.double_support_frames,
        double_support_kept=result.double_support_kept,
        largest_standing_lift_m=result.largest_standing_lift_m,
        unplanted_foot_frames=result.unplanted_foot_frames,
        horizontal_scale=result.horizontal_scale,
        closest_arm_to_body_m=result.closest_arm_to_body_m,
    )
    RECORD_FILE.write_text(record.model_dump_json(indent=1), encoding="utf-8")
    clip, file_hash = read_clip(MOTION_FILE)
    checks = motion_checks(
        clip, spec, file_hash, stock.every(stock.fps // CONTROL_RATE_HZ), result.adjustments
    )
    for check in checks:
        print(f"{'FAIL' if check.failures else 'PASS'}  {check.name}: {check.measured}")
        for failure in check.failures:
            print(f"      {failure}")
    _print_adjustments(record)
    print(
        f"Motion       {MOTION_FILE.relative_to(REPO_ROOT).as_posix()}, {clip.frames} frames: "
        f"the dance's {record.dance_frames}, then the ending's {clip.frames - record.dance_frames}"
    )
    replayed = replay_holds(spec, clip, record)
    return replayed and not any(check.failures for check in checks)


def _print_adjustments(record: ReferenceMotionRecord) -> None:
    print(
        f"Clearance    closest arm to pelvis, torso or thighs before clearance: "
        f"{record.closest_arm_to_body_m * 1000:.1f} mm"
    )
    for reason in ("joint limit", "clearance", "foot contact"):
        chosen = [a for a in record.adjustments if a.reason == reason]
        frames = sorted({a.frame for a in chosen})
        joints = sorted({a.joint for a in chosen})
        largest = max((a.amount_rad for a in chosen), default=0.0)
        print(
            f"Adjusted     {reason}: {len(frames)} of {record.frames} frames, "
            f"joints {', '.join(joints) or 'none'}, largest {np.degrees(largest):.1f} deg"
        )
    print(
        f"Root         horizontal travel scaled by {record.horizontal_scale:.3f}; her lowest sole "
        f"on the ground in every frame. Both stock feet stand in {record.double_support_frames} "
        f"frames; both hers do in {record.double_support_kept}. Where a stock foot stands, hers "
        f"rises up to {record.largest_standing_lift_m * 1000:.0f} mm; "
        f"{record.unplanted_foot_frames} foot-frames could not be set down"
    )


def read_clip(path: Path) -> tuple[Clip, str | None]:
    """A MotionLoader .npz as a Clip, and the PhysicsProxySpec hash it names, if any."""
    with np.load(path) as data:
        arrays = {name: data[name].astype(np.float64).tolist() for name in FIELDS}
        spec_hash = str(data["spec_hash"]) if "spec_hash" in data.files else None
        fps = int(data["fps"])
        dof_names = tuple(str(name) for name in data["dof_names"])
        body_names = tuple(str(name) for name in data["body_names"])
        dance_frames = int(data["dance_frames"]) if "dance_frames" in data.files else None

    def vectors(rows: list[list[list[float]]]) -> tuple[tuple[g.Vector, ...], ...]:
        return tuple(tuple((v[0], v[1], v[2]) for v in row) for row in rows)

    return Clip(
        fps=fps,
        dof_names=dof_names,
        body_names=body_names,
        dof_positions=tuple(tuple(row) for row in arrays["dof_positions"]),
        dof_velocities=tuple(tuple(row) for row in arrays["dof_velocities"]),
        body_positions=vectors(arrays["body_positions"]),
        body_rotations=tuple(
            tuple(quaternion_from_motion_loader(q) for q in row) for row in arrays["body_rotations"]
        ),
        body_linear_velocities=vectors(arrays["body_linear_velocities"]),
        body_angular_velocities=vectors(arrays["body_angular_velocities"]),
        dance_frames=dance_frames,
    ), spec_hash


def write_clip(path: Path, clip: Clip, spec_hash: str) -> None:
    """In the stock clip's dtypes, with rotations scalar first, and the spec hash beside, and
    the dance's frame count where an ending follows them."""
    payload: dict[str, Any] = {
        name: np.asarray(getattr(clip, name), dtype=np.float32) for name in FIELDS
    }
    payload["body_rotations"] = np.asarray(
        [[motion_loader_from_quaternion(q) for q in row] for row in clip.body_rotations],
        dtype=np.float32,
    )
    payload |= {
        "fps": np.int64(clip.fps),
        "dof_names": np.array(clip.dof_names),
        "body_names": np.array(clip.body_names),
        "spec_hash": np.array(spec_hash),
    }
    if clip.dance_frames is not None:
        payload["dance_frames"] = np.int64(clip.dance_frames)
    with path.open("wb") as file:
        np.savez(file, **payload)


def replay_holds(spec: PhysicsProxySpec, clip: Clip, record: ReferenceMotionRecord) -> bool:
    """Render the replay clip unless the one on disk was rendered from these same inputs."""
    key = hashlib.sha256(
        MOTION_FILE.read_bytes() + spec.model_dump_json().encode() + REPLAY_SCRIPT.read_bytes()
    ).hexdigest()
    if REPLAY_FILE.exists() and REPLAY_KEY.exists() and REPLAY_KEY.read_text() == key:
        print(f"Replay       {REPLAY_FILE.relative_to(REPO_ROOT).as_posix()}, reused")
        return True
    adjusted: dict[str, list[int]] = {}
    for adjustment in record.adjustments:
        for link in _moved_by(spec, adjustment.joint):
            adjusted.setdefault(link, []).append(adjustment.frame)
    if not render_replay(spec, clip, adjusted, REPLAY_FILE):
        print("FAIL  Replay: Blender wrote no replay clip")
        return False
    REPLAY_KEY.write_text(key)
    print(f"Replay       {REPLAY_FILE.relative_to(REPO_ROOT).as_posix()}, rendered")
    return True


def render_replay(
    spec: PhysicsProxySpec, clip: Clip, adjusted: dict[str, list[int]], out: Path
) -> bool:
    """Render `clip` on the PhysicsProxy with blender/replay.py, whose camera follows the torso.
    The Links that `adjusted` names are drawn orange in the frames it lists. The input and the log
    go beside `out`."""
    blender = blender_executable(load_stack_pin(STACK_TOML).blender.version)
    if blender is None:
        print("no Blender on this host to render a replay clip")
        return False
    replay_input = out.with_name(f"{out.stem}_input.json")
    replay_input.write_text(
        json.dumps(
            {
                "fps": clip.fps,
                "colliders": {link.name: link.collider.model_dump() for link in spec.links},
                "poses": [
                    {
                        name: [list(position), list(blender_from_quaternion(rotation))]
                        for name, position, rotation in zip(
                            clip.body_names,
                            clip.body_positions[frame],
                            clip.body_rotations[frame],
                            strict=True,
                        )
                    }
                    for frame in range(clip.frames)
                ],
                "adjusted": adjusted,
            }
        ),
        encoding="utf-8",
    )
    out.unlink(missing_ok=True)
    rendered = run_logged(
        [
            str(blender),
            *("-b", "--factory-startup", "-P", str(REPLAY_SCRIPT)),
            *("--", str(replay_input), str(out)),
        ],
        cwd=REPO_ROOT,
        environment=dict(os.environ),
        log=out.with_suffix(".log"),
    )
    return rendered and out.exists()


JOINT_LINK = {
    "abdomen": "torso",
    "neck": "head",
    "shoulder": "upper_arm",
    "elbow": "lower_arm",
    "hip": "thigh",
    "knee": "shin",
    "ankle": "foot",
}


def _moved_by(spec: PhysicsProxySpec, joint: str) -> Iterator[str]:
    """The Link a stock joint name moves, and every Link beyond it."""
    side, _, base = joint.rpartition("_")
    first = f"{side}_{JOINT_LINK[base]}" if side else JOINT_LINK[base]
    found = [first]
    for name in found:
        found += [link.name for link in spec.links if link.parent == name]
    yield from found
