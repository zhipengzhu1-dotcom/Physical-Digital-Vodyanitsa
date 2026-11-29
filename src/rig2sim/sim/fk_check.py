"""M3 validator: core forward kinematics places the PhysicsProxy's Links where PhysX does.

Every env gets its own random pose, each DOF drawn uniformly over its limits, so 3-DOF joints
turn about several axes at once. PhysX places the Links; core's `link_poses`, anchored at the
articulation root PhysX reports, places them again, and the two are compared Link by Link.

    python -m rig2sim.sim.fk_check --usd <proxy.usda> --spec <spec.json> --out <result.json>
"""

import argparse
import math
from pathlib import Path

from isaaclab.app import add_launcher_args

from rig2sim.core import geometry as g
from rig2sim.core.kinematics_check import FK_CHECK_ENVS, FK_CHECK_SEED, KinematicsResult
from rig2sim.core.proxy_spec import PhysicsProxySpec, link_poses
from rig2sim.sim.launch import simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare core forward kinematics with PhysX.")
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    spec = PhysicsProxySpec.model_validate_json(args.spec.read_text(encoding="utf-8"))

    from isaaclab_physx.physics import PhysxCfg

    with simulation(PhysxCfg(), args) as physics:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.utils import configclass, instantiate, replace
        from isaaclab_physx.physics import PhysxManager

        from rig2sim.sim.proxy_asset import proxy_articulation_cfg

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = replace(
                proxy_articulation_cfg(args.usd.resolve(), spec),
                prim_path="/World/envs/env_.*/Robot",
            )

        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=1 / 60, device=args.device, gravity=(0.0, 0.0, 0.0), physics=physics
            )
        )
        scene = instantiate(SceneCfg(num_envs=FK_CHECK_ENVS, env_spacing=3.0))
        sim.reset()
        robot = scene["robot"]
        data = robot.data
        limits = data.joint_pos_limits.torch[0]
        generator = torch.Generator(device=limits.device).manual_seed(FK_CHECK_SEED)
        draw = torch.rand(FK_CHECK_ENVS, len(limits), generator=generator, device=limits.device)
        positions = limits[:, 0] + (limits[:, 1] - limits[:, 0]) * draw
        robot.write_joint_position_to_sim_index(position=positions)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(positions))
        PhysxManager.update_kinematics()
        links = list(data.body_names)
        place = data.body_link_pos_w.torch.double().cpu().tolist()
        turn = data.body_link_quat_w.torch.double().cpu().tolist()
        joints = list(data.joint_names)
        values = positions.double().cpu().tolist()
        root = links.index(spec.articulation_root)
        worst_angle = worst_distance = 0.0
        largest_turn = 0.0
        for env in range(FK_CHECK_ENVS):
            physx = {
                name: (tuple(place[env][i]), tuple(turn[env][i])) for i, name in enumerate(links)
            }
            computed = link_poses(
                spec,
                dict(zip(joints, values[env], strict=True)),
                (spec.articulation_root, physx[links[root]]),  # pyright: ignore[reportArgumentType]
            )
            for name, (position, rotation) in computed.items():
                found_position, found_rotation = physx[name]
                worst_distance = max(worst_distance, g.norm(g.sub(position, found_position)))  # pyright: ignore[reportArgumentType]
                worst_angle = max(worst_angle, g.rotation_angle(rotation, found_rotation))  # pyright: ignore[reportArgumentType]
            for link in spec.links:
                if link.joint is not None and link.joint.kind == "spherical":
                    vector = [values[env][joints.index(dof.name)] for dof in link.joint.dofs]
                    largest_turn = max(largest_turn, math.sqrt(sum(v * v for v in vector)))
        result = KinematicsResult(
            spec_hash=spec.spec_hash(),
            envs=FK_CHECK_ENVS,
            seed=FK_CHECK_SEED,
            largest_joint_turn_rad=largest_turn,
            max_position_error_m=worst_distance,
            max_angle_error_rad=worst_angle,
        )
        args.out.write_text(result.model_dump_json(indent=1) + "\n", encoding="utf-8")
        print(f"[fk_check] {result.model_dump_json()}")


if __name__ == "__main__":
    main()
