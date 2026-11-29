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
from isaaclab.utils import configclass, replace
from isaaclab_assets import HUMANOID_28_CFG
from isaaclab_tasks.contrib.humanoid_amp.humanoid_amp_env_cfg import HumanoidAmpDanceEnvCfg

SPAWN = "rig2sim.sim.stock_spawn:spawn_with_hinge_drives"
"""By name, so the spawner and pxr load at spawn time: Isaac Lab's train command imports this
config before it starts Kit, and pxr loaded before Kit breaks Kit's own USD libraries."""


def driven(cfg: ArticulationCfg) -> ArticulationCfg:
    """`cfg` spawned with the knee and elbow drives authored where PhysX reads them."""
    return replace(cfg, spawn=replace(cfg.spawn, func=SPAWN))


DRIVEN_HUMANOID_28_CFG = driven(HUMANOID_28_CFG)


@configclass
class DrivenHingesDanceEnvCfg(HumanoidAmpDanceEnvCfg):
    def __post_init__(self) -> None:
        parent: Any = super()
        if hasattr(parent, "__post_init__"):
            parent.__post_init__()
        self.scene.robot = driven(self.scene.robot)
