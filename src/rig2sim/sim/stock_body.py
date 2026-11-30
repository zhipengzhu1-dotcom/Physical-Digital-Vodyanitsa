"""The stock body of the task this repo owns: Isaac Lab's stock humanoid with two things set right.

- Drives. humanoid_28.usd authors the knee and elbow drives under the instance name `X`, which
  PhysX does not read for a revolute joint, so the stock task runs those four joints undriven
  (check A). The spawner authors them under `angular` (sim/stock_spawn.py).
- Gains. The USD writes the published per-radian gains of the AMP humanoid into UsdPhysics drive
  gains, which are per degree, so PhysX holds 57.3 times them (build/checks/m35/step1/). The
  actuator here sets the published values, per radian, from config/vodyanitsa.toml.

Effort stays unlimited unless `with_gear_limits` sets each joint's limit to its motor gear.
"""

from collections.abc import Callable
from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import replace
from isaaclab_assets import HUMANOID_28_CFG

from rig2sim.core.config import JointConfig, load_config
from rig2sim.core.proxy import dof_names

CONFIG = Path(__file__).resolve().parents[3] / "config" / "vodyanitsa.toml"
SPAWN = "rig2sim.sim.stock_spawn:spawn_with_hinge_drives"
"""By name, so the spawner and pxr load at spawn time: Isaac Lab's train command imports this
config before it starts Kit, and pxr loaded before Kit breaks Kit's own USD libraries."""
JOINT_VELOCITY_LIMIT_RAD_S = 100.0
"""The stock humanoid's, from Isaac Lab's HUMANOID_28_CFG."""


def _per_dof(value: Callable[[JointConfig], float]) -> dict[str, float]:
    joints = load_config(CONFIG).proxy.joints
    return {
        dof: value(settings)
        for joint, settings in joints.items()
        for dof in dof_names(joint, len(settings.lower_deg))
    }


STOCK_BODY_CFG = replace(
    HUMANOID_28_CFG,
    spawn=replace(HUMANOID_28_CFG.spawn, func=SPAWN),
    actuators={
        "body": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=_per_dof(lambda settings: settings.stiffness),
            damping=_per_dof(lambda settings: settings.damping),
            joint_velocity_limit={".*": JOINT_VELOCITY_LIMIT_RAD_S},
        ),
    },
)


def with_gear_limits(cfg: ArticulationCfg) -> ArticulationCfg:
    """`cfg` with each joint's effort limited to its published motor gear, in N m."""
    body = cfg.actuators["body"]
    return replace(
        cfg,
        actuators={
            "body": replace(body, joint_effort_limit=_per_dof(lambda settings: settings.gear))
        },
    )
