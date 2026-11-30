"""The Isaac Lab articulation config of the PhysicsProxy: the stock humanoid's, with the
PhysicsProxy's USD in place of its own. Self-collision, rigid body settings and the actuator model
stay the stock humanoid's. Solver position iterations and the contact offset come from the
PhysicsProxySpec, which sets them from SmokeTest evidence (config/vodyanitsa.toml).

Building the config imports no pxr, so a task config can build it before Kit starts. Its spawner,
sim/proxy_spawn.py, refuses a USD written from another PhysicsProxySpec (INV-09)."""

import dataclasses
from collections.abc import Callable
from dataclasses import MISSING
from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass, replace
from isaaclab_assets import HUMANOID_28_CFG
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxCollisionCfg

from rig2sim.core.proxy_spec import PhysicsProxySpec, rest_poses


@configclass
class ProxyUsdFileCfg(UsdFileCfg):
    """Isaac Lab's USD spawn config, with the PhysicsProxySpec hash the USD must carry."""

    func: Callable | str = "rig2sim.sim.proxy_spawn:spawn_proxy"
    spec_hash: str = MISSING


def proxy_articulation_cfg(usd: Path, spec: PhysicsProxySpec) -> ArticulationCfg:
    """Spawned in the rest pose: every DOF at its rest value, which Isaac Lab keeps as the
    default joint position, and the articulation root where the rest pose puts it."""
    position, rotation = rest_poses(spec)[spec.articulation_root]
    stock = HUMANOID_28_CFG.spawn
    articulation = [
        replace(props, solver_position_iteration_count=spec.solver_position_iterations)
        if isinstance(props, PhysxArticulationCfg)
        else props
        for props in stock.articulation_props
    ]
    spawn = ProxyUsdFileCfg(
        **{
            field.name: getattr(stock, field.name)
            for field in dataclasses.fields(stock)
            if field.name != "func"
        }
        | {
            "usd_path": str(usd),
            "activate_contact_sensors": True,
            "articulation_props": articulation,
            "collision_props": PhysxCollisionCfg(
                contact_offset=spec.contact_offset_m, rest_offset=0.0
            ),
            "spec_hash": spec.spec_hash(),
        }
    )
    return replace(
        HUMANOID_28_CFG,
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=position,
            rot=rotation,
            joint_pos={
                dof.name: dof.rest for link in spec.links if link.joint for dof in link.joint.dofs
            },
        ),
        actuators={
            "body": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=None,
                damping=None,
                joint_velocity_limit={".*": 100.0},
            )
        },
    )
