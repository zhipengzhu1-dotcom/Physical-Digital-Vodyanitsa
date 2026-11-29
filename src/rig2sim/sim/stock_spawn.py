"""The spawner of the stock humanoid variant whose knee and elbow drives PhysX reads (sim/stock.py).
It imports pxr, so only Isaac Lab's spawn, after Kit starts, imports this module."""

from typing import Any

from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils import clone
from pxr import Usd, UsdPhysics

HINGES = ("right_knee", "left_knee", "right_elbow", "left_elbow")
WRITTEN = "X"
READ = "angular"


@clone
def spawn_with_hinge_drives(
    prim_path: str,
    cfg: Any,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Usd.Prim:
    """Isaac Lab's `spawn_from_usd`, then each hinge's `X` drive copied to its `angular` one."""
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    stage = prim.GetStage()
    for name in HINGES:
        joint = stage.GetPrimAtPath(f"{prim.GetPath()}/joints/{name}")
        written = UsdPhysics.DriveAPI.Get(joint, WRITTEN)
        if not written:
            raise ValueError(f"{joint.GetPath()} has no drive under {WRITTEN}")
        drive = UsdPhysics.DriveAPI.Apply(joint, READ)
        for read_attribute, written_attribute in (
            (drive.CreateTypeAttr, written.GetTypeAttr),
            (drive.CreateStiffnessAttr, written.GetStiffnessAttr),
            (drive.CreateDampingAttr, written.GetDampingAttr),
            (drive.CreateMaxForceAttr, written.GetMaxForceAttr),
        ):
            value = written_attribute().Get()
            if value is not None:
                read_attribute(value)
    return prim
