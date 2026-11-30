"""CONTRACT.md M3.5 on the stock body, one check per process:

spawn     The task's envs spawn in the clip's orientation. Env i resets to the stock clip's
          frame i * F / N; the torso the reset wrote is compared with that frame's torso
          rotation, read from the file and converted through core/units.py, not through the
          task's own loader.
response  Every DOF moves when commanded. In zero gravity, env i commands DOF i a quarter of
          its range away from zero, toward its farther limit, and records it for HOLD_S. The
          gains PhysX holds are read back beside the published ones.

python -m rig2sim.sim.stock_body_check spawn --out <result.json>
python -m rig2sim.sim.stock_body_check response --out <result.json>
"""

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import add_launcher_args

from rig2sim.sim.launch import simulation

SPAWN_ENVS = 256
HOLD_S = 1.0
DT_S = 1 / 60
COMMAND_SHARE = 0.25
"""Of a DOF's range, how far from zero it is commanded."""


def spawn(args: argparse.Namespace) -> None:
    import gymnasium as gym

    import rig2sim.sim.tasks  # noqa: F401  (registers this repo's tasks)
    from rig2sim.sim.amp_env_cfg import StockBodyDanceEnvCfg
    from rig2sim.sim.tasks import STOCK_BODY_DANCE

    cfg = StockBodyDanceEnvCfg()
    cfg.scene.num_envs = SPAWN_ENVS
    cfg.seed = 0
    with simulation(cfg, args):
        import numpy as np

        from rig2sim.core import geometry as g
        from rig2sim.core.units import quaternion_from_motion_loader

        env = gym.make(STOCK_BODY_DANCE, cfg=cfg)
        task = env.unwrapped
        motion = task._motion_loader
        frames = np.arange(SPAWN_ENVS) * (motion.num_frames - 1) // (SPAWN_ENVS - 1)
        motion.sample_times = lambda num_samples, duration=None: frames[:num_samples] * motion.dt
        env.reset()
        with np.load(cfg.motion_file) as data:
            torso = list(data["body_names"]).index("torso")
            clip = [quaternion_from_motion_loader(q) for q in data["body_rotations"][frames, torso]]
        robot = task.robot
        spawned = robot.data.root_link_pose_w.torch[:, 3:7].cpu().tolist()
        angles = [
            math.degrees(g.rotation_angle(tuple(q), wanted))  # pyright: ignore[reportArgumentType]
            for q, wanted in zip(spawned, clip, strict=True)
        ]
        worst = max(range(len(angles)), key=lambda i: angles[i])
        result = {
            "envs": SPAWN_ENVS,
            "root_body": robot.data.body_names[0],
            "largest_angle_deg": angles[worst],
            "at_env": worst,
            "at_clip_frame": int(frames[worst]),
            "median_angle_deg": float(np.median(angles)),
        }
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"[stock_body_check] spawn {json.dumps(result)}")
        env.close()


def response(args: argparse.Namespace) -> None:
    from isaaclab_physx.physics import PhysxCfg

    with simulation(PhysxCfg(), args) as physics:
        import isaaclab.sim as sim_utils
        import torch
        import warp as wp
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.utils import configclass, instantiate, replace

        from rig2sim.sim.stock_body import STOCK_BODY_CFG

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = replace(STOCK_BODY_CFG, prim_path="/World/envs/env_.*/Robot")

        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=DT_S, device=args.device, gravity=(0.0, 0.0, 0.0), physics=physics
            )
        )
        scene = instantiate(SceneCfg(num_envs=28, env_spacing=3.0))
        sim.reset()
        robot = scene["robot"]
        joints = list(robot.data.joint_names)
        limits = robot.data.joint_pos_limits.torch[0]
        zero = torch.zeros_like(robot.data.joint_pos.torch)
        robot.write_joint_position_to_sim_index(position=zero)
        robot.write_joint_velocity_to_sim_index(velocity=zero)
        target = zero.clone()
        commanded: list[float] = []
        for dof in range(len(joints)):
            lower, upper = float(limits[dof, 0]), float(limits[dof, 1])
            way = 1.0 if upper >= -lower else -1.0
            commanded.append(way * COMMAND_SHARE * (upper - lower))
            target[dof, dof] = commanded[-1]
        trace: list[list[float]] = []
        for _ in range(round(HOLD_S / DT_S)):
            robot.actuators.target_command.set_position_index(value=target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(DT_S)
            trace.append(robot.data.joint_pos.torch.diagonal().tolist())

        def torch_of(array):
            return wp.to_torch(array) if isinstance(array, wp.array) else torch.as_tensor(array)

        view = robot.root_view
        stiffness = torch_of(view.get_dof_stiffnesses())[0].tolist()
        damping = torch_of(view.get_dof_dampings())[0].tolist()
        max_force = torch_of(view.get_dof_max_forces())[0].tolist()
        reached = {
            joint: {
                "commanded_deg": math.degrees(commanded[dof]),
                "at_0.1_s_deg": math.degrees(trace[round(0.1 / DT_S) - 1][dof]),
                "at_1_s_deg": math.degrees(trace[-1][dof]),
                "physx_stiffness_n_m_per_rad": stiffness[dof],
                "physx_damping_n_m_s_per_rad": damping[dof],
                "physx_max_force_n_m": max_force[dof],
            }
            for dof, joint in enumerate(joints)
        }
        result = {
            "share_of_command_reached_at_1_s": {
                joint: trace[-1][dof] / commanded[dof] for dof, joint in enumerate(joints)
            },
            "dofs": reached,
        }
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        smallest = min(result["share_of_command_reached_at_1_s"].items(), key=lambda kv: kv[1])
        print(f"[stock_body_check] response: smallest share reached {smallest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.5 checks of the stock body.")
    parser.add_argument("check", choices=("spawn", "response"))
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    {"spawn": spawn, "response": response}[args.check](args)


if __name__ == "__main__":
    main()
