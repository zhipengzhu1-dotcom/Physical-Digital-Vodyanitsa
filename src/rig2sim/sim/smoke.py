"""SmokeTest: run one phase of the passive check on a PhysicsProxy and measure it. The phase,
env count, length and starting states are in core/smoke.py, the limits in core/thresholds.py.

Runs inside Isaac Lab, one process per phase, since the phases differ in gravity:

    python -m rig2sim.sim.smoke --usd <proxy.usda> --spec <spec.json> --phase ZeroGHold \
        --seed <seed> --out <result.json>

Penetration comes from PhysX: the most negative separation among the contacts it reports for
the PhysicsProxy's Links, with each other and with the ground.
"""

import argparse
import math
from pathlib import Path

from isaaclab.app import add_launcher_args

from rig2sim.core.proxy_spec import PhysicsProxySpec
from rig2sim.core.smoke import (
    DROP_LIFT_M,
    DROP_MAX_TILT_RAD,
    PHASES,
    SETTLE_WINDOW_STEPS,
    SMOKE_DT_S,
    SMOKE_ENVS,
    SMOKE_STEPS,
    ZERO_G_LIFT_M,
    SmokePhaseResult,
)
from rig2sim.sim.launch import simulation

CONTACTS_PER_LINK = 16
"""Room in PhysX's contact buffer for each Link of each env."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one SmokeTest phase on a PhysicsProxy.")
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    spec = PhysicsProxySpec.model_validate_json(args.spec.read_text(encoding="utf-8"))

    from isaaclab_physx.physics import PhysxCfg

    with simulation(PhysxCfg(), args) as physics:
        result = run_phase(args, physics, spec)
        args.out.write_text(result.model_dump_json(indent=1) + "\n", encoding="utf-8")
        print(f"[smoke] {result.model_dump_json()}")


def run_phase(
    args: argparse.Namespace, physics: object, spec: PhysicsProxySpec
) -> SmokePhaseResult:
    import isaaclab.sim as sim_utils
    import torch
    import warp as wp
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass, instantiate, replace
    from isaaclab_physx.physics import PhysxManager
    from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

    from rig2sim.sim.proxy_asset import proxy_articulation_cfg

    zero_g = args.phase == "ZeroGHold"
    robot_cfg = replace(
        proxy_articulation_cfg(args.usd.resolve(), spec), prim_path="/World/envs/env_.*/Robot"
    )

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        # The stock humanoid task's ground.
        ground = AssetBaseCfg(
            prim_path="/World/ground",
            collision_group=-1,
            spawn=sim_utils.GroundPlaneCfg(
                physics_material=PhysxRigidBodyMaterialCfg(
                    static_friction=1.0, dynamic_friction=1.0, restitution=0.0
                )
            ),
        )
        robot = robot_cfg

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=SMOKE_DT_S,
            device=args.device,
            gravity=(0.0, 0.0, 0.0) if zero_g else (0.0, 0.0, -9.81),
            physics=physics,
        )
    )
    scene = instantiate(SceneCfg(num_envs=SMOKE_ENVS, env_spacing=3.0))
    sim.reset()
    robot = scene["robot"]
    device = robot.data.joint_pos.torch.device
    count = scene.num_envs

    from isaaclab.utils.math import quat_mul

    pose = robot.data.default_root_pose.torch.clone()
    pose[:, :3] += scene.env_origins
    pose[:, 2] += ZERO_G_LIFT_M if zero_g else DROP_LIFT_M
    if not zero_g:
        generator = torch.Generator(device=device).manual_seed(args.seed)
        heading = 2 * math.pi * torch.rand(count, generator=generator, device=device)
        tilt = DROP_MAX_TILT_RAD * torch.rand(count, generator=generator, device=device)
        half = tilt / 2
        # XYZW: a turn by `tilt` about the horizontal axis at `heading`, after the rest pose.
        turn = torch.stack(
            [
                torch.cos(heading) * torch.sin(half),
                torch.sin(heading) * torch.sin(half),
                torch.zeros_like(half),
                torch.cos(half),
            ],
            dim=-1,
        )
        pose[:, 3:7] = quat_mul(turn, pose[:, 3:7])
    rest = robot.data.default_joint_pos.torch.clone()
    robot.write_root_link_pose_to_sim_index(root_pose=pose)
    robot.write_root_com_velocity_to_sim_index(root_velocity=torch.zeros(count, 6, device=device))
    robot.write_joint_position_to_sim_index(position=rest)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(rest))
    robot.actuators.target_command.set_position_index(value=rest)
    scene.write_data_to_sim()

    links = [link.name for link in spec.links]
    capacity = CONTACTS_PER_LINK * len(links) * count
    contact_view = PhysxManager.get_physics_sim_view().create_rigid_contact_view(
        [f"/World/envs/env_*/Robot/{name}" for name in links],
        filter_patterns=[],
        max_contact_data_count=capacity,
    )

    def as_torch(array: object) -> torch.Tensor:
        return wp.to_torch(array) if isinstance(array, wp.array) else torch.as_tensor(array)

    limits = robot.data.joint_pos_limits.torch
    non_finite = False
    max_speed = max_drift = max_overshoot = deepest = 0.0
    contacts = 0
    speeds: list[torch.Tensor] = []
    settled_deepest = 0.0
    busiest = 0
    for step in range(SMOKE_STEPS):
        robot.actuators.target_command.set_position_index(value=rest)
        scene.write_data_to_sim()
        sim.step()
        scene.update(SMOKE_DT_S)
        data = robot.data
        joint_pos = data.joint_pos.torch
        speed = data.body_com_lin_vel_w.torch.norm(dim=-1)
        state = torch.cat(
            [
                data.body_link_pose_w.torch.flatten(1),
                data.body_com_vel_w.torch.flatten(1),
                joint_pos,
                data.joint_vel.torch,
            ],
            dim=1,
        )
        non_finite |= bool((~torch.isfinite(state)).any())
        max_speed = max(max_speed, float(speed.max()))
        max_drift = max(max_drift, float((joint_pos - rest).abs().max()))
        overshoot = torch.maximum(limits[..., 0] - joint_pos, joint_pos - limits[..., 1]).clamp(
            min=0
        )
        max_overshoot = max(max_overshoot, float(overshoot.max()))
        speeds.append(speed.mean(dim=1))
        _, _, _, separations, counts, _, _ = contact_view.get_raw_contact_data(SMOKE_DT_S)
        reported = int(as_torch(counts).sum())
        contacts += reported
        busiest = max(busiest, reported)
        if reported:
            depth = float(-as_torch(separations)[:reported].min())
            deepest = max(deepest, depth)
            if step >= SMOKE_STEPS - SETTLE_WINDOW_STEPS:
                settled_deepest = max(settled_deepest, depth)
    settled = torch.stack(speeds[-SETTLE_WINDOW_STEPS:]).mean(dim=0)
    return SmokePhaseResult(
        phase=args.phase,
        seed=args.seed,
        spec_hash=spec.spec_hash(),
        envs=count,
        steps=SMOKE_STEPS,
        dt_s=SMOKE_DT_S,
        non_finite=non_finite,
        max_link_speed_m_s=max_speed,
        max_joint_drift_rad=max_drift,
        max_limit_overshoot_rad=max_overshoot,
        max_penetration_m=max(deepest, 0.0),
        settled_penetration_m=max(settled_deepest, 0.0),
        settled_link_speed_m_s=float(settled.max()),
        contacts=contacts,
        max_contacts_per_step=busiest,
        contact_capacity=capacity,
    )


if __name__ == "__main__":
    main()
