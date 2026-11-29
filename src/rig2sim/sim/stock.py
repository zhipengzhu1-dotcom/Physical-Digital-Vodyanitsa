"""The stock humanoid with the knee and elbow drives that its USD writes but PhysX never reads.

humanoid_28.usd authors the knee and elbow drives under the instance name `X`. PhysX reads a
revolute joint's drive under `angular` only, so the stock task runs those four joints with no
drive at all (check A). Gains set through Isaac Lab's actuator config do not help: they go to a
drive PhysX never created, and the joints stay where they are. This variant authors the `angular`
drive on each of those joints at spawn, with the gains the joint carries under `X`. The registered
task is the stock dance task with this variant in place.
"""

from typing import Any

from isaaclab.assets import ArticulationCfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass, replace
from isaaclab_assets import HUMANOID_28_CFG
from isaaclab_tasks.contrib.humanoid_amp.humanoid_amp_env_cfg import HumanoidAmpDanceEnvCfg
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


def driven(cfg: ArticulationCfg) -> ArticulationCfg:
    """`cfg` spawned with the knee and elbow drives authored where PhysX reads them."""
    return replace(cfg, spawn=replace(cfg.spawn, func=spawn_with_hinge_drives))


DRIVEN_HUMANOID_28_CFG = driven(HUMANOID_28_CFG)


@configclass
class DrivenHingesDanceEnvCfg(HumanoidAmpDanceEnvCfg):
    def __post_init__(self) -> None:
        parent: Any = super()
        if hasattr(parent, "__post_init__"):
            parent.__post_init__()
        self.scene.robot = driven(self.scene.robot)
