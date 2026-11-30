"""The Isaac Lab articulation config of the PhysicsProxy: the stock humanoid's, with the
PhysicsProxy's USD in place of its own. Self-collision, rigid body settings and the actuator model
stay the stock humanoid's. Solver position iterations and the contact offset come from the
PhysicsProxySpec, which sets them from SmokeTest evidence (config/vodyanitsa.toml)."""

from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import replace
from isaaclab_assets import HUMANOID_28_CFG
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxCollisionCfg

from rig2sim.core.proxy_spec import PhysicsProxySpec, rest_poses


def proxy_articulation_cfg(usd: Path, spec: PhysicsProxySpec) -> ArticulationCfg:
    """Spawned in the rest pose: every DOF at its rest value, which Isaac Lab keeps as the
    default joint position, and the articulation root where the rest pose puts it. Refuses a USD
    written from another PhysicsProxySpec (INV-09): verify fast rewrites spec.json, and only
    verify sim rewrites the USD, so the two can fall out of step."""
    written = _written_spec_hash(usd)
    if written != spec.spec_hash():
        raise ValueError(
            f"{usd} was written from PhysicsProxySpec {(written or 'none')[:12]}, not "
            f"{spec.spec_hash()[:12]}; write it again with rig2sim.sim.proxy_usd"
        )
    position, rotation = rest_poses(spec)[spec.articulation_root]
    articulation = [
        replace(props, solver_position_iteration_count=spec.solver_position_iterations)
        if isinstance(props, PhysxArticulationCfg)
        else props
        for props in HUMANOID_28_CFG.spawn.articulation_props
    ]
    return replace(
        HUMANOID_28_CFG,
        spawn=replace(
            HUMANOID_28_CFG.spawn,
            usd_path=str(usd),
            activate_contact_sensors=True,
            articulation_props=articulation,
            collision_props=PhysxCollisionCfg(
                contact_offset=spec.contact_offset_m, rest_offset=0.0
            ),
        ),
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


def _written_spec_hash(usd: Path) -> str | None:
    """The PhysicsProxySpec hash sim/proxy_usd.py stamps on the USD's default prim."""
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(usd))
    prim = layer.GetPrimAtPath(layer.defaultPrim and f"/{layer.defaultPrim}")
    # USD keeps the key "rig2sim:spec_hash" as a dictionary "rig2sim" holding "spec_hash".
    return None if prim is None else prim.customData.get("rig2sim", {}).get("spec_hash")
