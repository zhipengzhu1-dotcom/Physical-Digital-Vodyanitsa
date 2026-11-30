"""Record a Rollout: run a Policy on one env from the start of the task's ReferenceMotion for
ROLLOUT_SECONDS, without pushes, on the nominal body, and write every Link's pose and velocity and
every DOF's position and velocity at each control step as a MotionLoader .npz, the ReferenceMotion's
own form, with the task's PhysicsProxySpec hash (INV-09).

Runs inside Isaac Lab:

    python -m rig2sim.sim.rollout --task <gym id> --algorithm AMP --checkpoint <agent.pt> \
        --out <rollout.npz>
"""

import argparse
from pathlib import Path

from isaaclab.app import add_launcher_args

from rig2sim.core.rollout import ROLLOUT_SECONDS
from rig2sim.core.units import motion_loader_from_quaternion
from rig2sim.sim.launch import simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a Rollout of a Policy.")
    parser.add_argument("--task", required=True, help="Registered Gym task id.")
    parser.add_argument("--algorithm", required=True, help="skrl algorithm, for example AMP.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="skrl agent checkpoint.")
    parser.add_argument("--out", type=Path, required=True, help="The Rollout's .npz.")
    add_launcher_args(parser)
    args = parser.parse_args()

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401  (registers the tasks)
    import numpy as np
    import torch
    from isaaclab_rl.skrl import (
        SkrlVecEnvWrapper,
        import_skrl_runner,
        resolve_skrl_agent_cfg_entry_point,
    )
    from isaaclab_tasks.utils import resolve_task_config

    import rig2sim.sim.tasks  # noqa: F401  (registers this repo's tasks)

    env_cfg, agent_cfg = resolve_task_config(
        args.task,
        resolve_skrl_agent_cfg_entry_point(None, args.algorithm),
        play_mode=True,
        overrides=[],
    )
    if env_cfg.spec_hash is None:
        raise SystemExit(f"{args.task} names no PhysicsProxySpec, so its Rollout could not")
    env_cfg.scene.num_envs = 1
    env_cfg.early_termination = False
    env_cfg.episode_length_s = 2 * ROLLOUT_SECONDS
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

    with simulation(env_cfg, args):
        env = SkrlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
        task = env.unwrapped
        robot = task.robot
        agent = import_skrl_runner("torch")(env, agent_cfg).agent
        agent.load(str(args.checkpoint))
        agent.enable_training_mode(False, apply_to_models=True)
        task._motion_loader.sample_times = lambda num_samples, duration=None: np.zeros(num_samples)

        observations, _ = env.reset()
        states = env.state()
        steps = round(ROLLOUT_SECONDS / task.step_dt)
        frames: dict[str, list[np.ndarray]] = {
            name: []
            for name in (
                "dof_positions",
                "dof_velocities",
                "body_positions",
                "body_rotations",
                "body_linear_velocities",
                "body_angular_velocities",
            )
        }
        origin = task.scene.env_origins[0]
        with torch.no_grad():
            for _ in range(steps):
                output = agent.act(observations, states, timestep=0, timesteps=0)[1]
                observations, _, _, _, _ = env.step(output["mean_actions"])
                states = env.state()
                data = robot.data
                frames["dof_positions"].append(data.joint_pos.torch[0].cpu().numpy())
                frames["dof_velocities"].append(data.joint_vel.torch[0].cpu().numpy())
                frames["body_positions"].append((data.body_pos_w.torch[0] - origin).cpu().numpy())
                frames["body_rotations"].append(
                    np.array(
                        [
                            motion_loader_from_quaternion(q)
                            for q in data.body_quat_w.torch[0].cpu().tolist()
                        ]
                    )
                )
                frames["body_linear_velocities"].append(data.body_lin_vel_w.torch[0].cpu().numpy())
                frames["body_angular_velocities"].append(data.body_ang_vel_w.torch[0].cpu().numpy())
        with args.out.open("wb") as file:
            np.savez(
                file,
                **{name: np.asarray(values, dtype=np.float32) for name, values in frames.items()},
                fps=np.int64(round(1 / task.step_dt)),
                dof_names=np.array(robot.data.joint_names),
                body_names=np.array(robot.data.body_names),
                spec_hash=np.array(env_cfg.spec_hash),
            )
        print(f"[rollout] {steps} frames to {args.out}")
        env.close()


if __name__ == "__main__":
    main()
