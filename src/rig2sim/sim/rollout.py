"""Record a Rollout: run a Policy on ROLLOUT_CANDIDATE_ENVS envs from the start of the task's
ReferenceMotion for ROLLOUT_SECONDS, or `--seconds`, on the nominal body, with or without
pushes, and keep the env that core/rollout.py ENV_CHOICE_RULE chooses. Pushes follow the
evaluator's law and seed (core/evaluation.py). Every Link's pose and velocity and every DOF's
position and velocity at each control step go into a MotionLoader .npz, the ReferenceMotion's
own form, with the task's PhysicsProxySpec hash (INV-09). The .npz also holds the rest frame:
the Link poses PhysX gives for the default joint positions at the default root pose. A
RolloutRecord beside it says how the env was chosen.

Runs inside Isaac Lab:

    python -m rig2sim.sim.rollout --task <gym id> --algorithm AMP --checkpoint <agent.pt> \
        [--pushes] [--seconds <s>] --out <rollout.npz> --record <rollout.json>
"""

import argparse
import math
from pathlib import Path

from isaaclab.app import add_launcher_args

from rig2sim.core.evaluation import EVALUATION_SEED, PUSH_INTERVAL_S, PUSH_SPEED_M_S
from rig2sim.core.rollout import (
    ENV_CHOICE_RULE,
    INITIAL_STATE_RULE,
    ROLLOUT_CANDIDATE_ENVS,
    ROLLOUT_SECONDS,
    Push,
    RolloutRecord,
    choose_env,
)
from rig2sim.core.units import motion_loader_from_quaternion
from rig2sim.sim.launch import simulation

FIELDS = (
    "dof_positions",
    "dof_velocities",
    "body_positions",
    "body_rotations",
    "body_linear_velocities",
    "body_angular_velocities",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a Rollout of a Policy.")
    parser.add_argument("--task", required=True, help="Registered Gym task id.")
    parser.add_argument("--algorithm", required=True, help="skrl algorithm, for example AMP.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="skrl agent checkpoint.")
    parser.add_argument("--pushes", action="store_true", help="Push the root Link at intervals.")
    parser.add_argument(
        "--seconds",
        type=float,
        default=ROLLOUT_SECONDS,
        help="How long to record. The ReferenceMotion's length measures tracking over the clip.",
    )
    parser.add_argument(
        "--or-a-fall",
        action="store_true",
        help="When no candidate env stays upright, keep the one that stayed upright longest, "
        "the lowest index among equals, and write no RolloutRecord: a fall to look at.",
    )
    parser.add_argument(
        "--a-fall",
        action="store_true",
        help="Keep a fall whenever a candidate env falls: of the envs that fell, the one that "
        "stayed upright longest. No RolloutRecord is written for it.",
    )
    parser.add_argument("--out", type=Path, required=True, help="The Rollout's .npz.")
    parser.add_argument("--record", type=Path, required=True, help="The RolloutRecord's .json.")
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
    from rig2sim.sim.pushes import push
    from rig2sim.sim.upright import stands

    def motion_loader(quaternions: torch.Tensor) -> np.ndarray:
        """Envs x Links x 4, scalar first as the MotionLoader stores them."""
        return np.array(
            [
                [motion_loader_from_quaternion(q) for q in links]
                for links in quaternions.cpu().tolist()
            ]
        )

    env_cfg, agent_cfg = resolve_task_config(
        args.task,
        resolve_skrl_agent_cfg_entry_point(None, args.algorithm),
        play_mode=True,
        overrides=[],
    )
    if env_cfg.spec_hash is None:
        raise SystemExit(f"{args.task} names no PhysicsProxySpec, so its Rollout could not")
    env_cfg.scene.num_envs = ROLLOUT_CANDIDATE_ENVS
    env_cfg.seed = EVALUATION_SEED
    env_cfg.early_termination = False
    env_cfg.episode_length_s = 2 * args.seconds
    env_cfg.reset_lift_m = 0.0
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

    with simulation(env_cfg, args):
        from isaaclab_physx.physics import PhysxManager

        env = SkrlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
        task = env.unwrapped
        robot = task.robot
        agent = import_skrl_runner("torch")(env, agent_cfg).agent
        agent.load(str(args.checkpoint))
        agent.enable_training_mode(False, apply_to_models=True)
        task._motion_loader.sample_times = lambda num_samples, duration=None: np.zeros(num_samples)

        generator = torch.Generator(device=task.device).manual_seed(EVALUATION_SEED)

        def uniform(low_high: tuple[float, float], count: int) -> torch.Tensor:
            low, high = low_high
            return low + (high - low) * torch.rand(count, generator=generator, device=task.device)

        observations, _ = env.reset()
        states = env.state()
        steps = round(args.seconds / task.step_dt)
        count = task.num_envs
        origins = task.scene.env_origins
        upright = torch.ones(count, dtype=torch.bool, device=task.device)
        reset = torch.zeros(count, dtype=torch.bool, device=task.device)
        upright_steps = torch.zeros(count, dtype=torch.long, device=task.device)
        next_push = uniform(PUSH_INTERVAL_S, count)
        pushes: list[list[Push]] = [[] for _ in range(count)]
        frames: dict[str, list[np.ndarray]] = {name: [] for name in FIELDS}
        with torch.no_grad():
            for step in range(steps):
                due = (step * task.step_dt >= next_push).nonzero(as_tuple=True)[0]
                if args.pushes and len(due):
                    added = push(robot, due, PUSH_SPEED_M_S, generator)
                    for env_id, (dx, dy) in zip(due.tolist(), added.tolist(), strict=True):
                        pushes[env_id].append(
                            Push(
                                step=step,
                                speed_m_s=math.hypot(dx, dy),
                                direction_rad=math.atan2(dy, dx),
                            )
                        )
                    next_push[due] += uniform(PUSH_INTERVAL_S, len(due))
                output = agent.act(observations, states, timestep=0, timesteps=0)[1]
                observations, _, terminated, truncated, _ = env.step(output["mean_actions"])
                states = env.state()
                reset |= (terminated | truncated).view(-1)
                data = robot.data
                height = data.body_pos_w.torch[:, task.ref_body_index, 2]
                rotation = data.body_quat_w.torch[:, task.ref_body_index]
                upright &= stands(height, rotation, env_cfg.termination_height)
                upright_steps += upright
                frames["dof_positions"].append(data.joint_pos.torch.cpu().numpy())
                frames["dof_velocities"].append(data.joint_vel.torch.cpu().numpy())
                frames["body_positions"].append(
                    (data.body_pos_w.torch - origins[:, None]).cpu().numpy()
                )
                frames["body_rotations"].append(motion_loader(data.body_quat_w.torch))
                frames["body_linear_velocities"].append(data.body_lin_vel_w.torch.cpu().numpy())
                frames["body_angular_velocities"].append(data.body_ang_vel_w.torch.cpu().numpy())

        if reset.any():
            raise SystemExit(f"{int(reset.sum())} envs reset during the Rollout")
        totals = [sum(entry.speed_m_s for entry in env_pushes) for env_pushes in pushes]
        chosen = choose_env(upright.tolist(), totals)
        fell = chosen is None or (args.a_fall and not bool(upright.all()))
        if chosen is None and not (args.or_a_fall or args.a_fall):
            raise SystemExit(f"none of the {count} candidate envs stayed upright")
        if fell:
            chosen = int(upright_steps.masked_fill(upright, -1).argmax())
            print(
                f"[rollout] FELL: {int(upright.sum())} of the {count} candidate envs stayed "
                f"upright; env {chosen} stayed upright longest of those that fell, "
                f"{int(upright_steps[chosen])} of {steps} steps"
            )

        rest_pose = robot.data.default_root_pose.torch.clone()
        rest_pose[:, :3] += origins
        robot.write_root_pose_to_sim_index(root_pose=rest_pose)
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(robot.data.default_joint_pos.torch)
        )
        PhysxManager.update_kinematics()
        rest_positions = (robot.data.body_pos_w.torch[chosen] - origins[chosen]).cpu().numpy()
        rest_rotations = motion_loader(robot.data.body_quat_w.torch)[chosen]

        with args.out.open("wb") as file:
            np.savez(
                file,
                **{
                    name: np.asarray(values, dtype=np.float32)[:, chosen]
                    for name, values in frames.items()
                },
                rest_body_positions=np.asarray(rest_positions, dtype=np.float32),
                rest_body_rotations=np.asarray(rest_rotations, dtype=np.float32),
                fps=np.int64(round(1 / task.step_dt)),
                dof_names=np.array(robot.data.joint_names),
                body_names=np.array(robot.data.body_names),
                spec_hash=np.array(env_cfg.spec_hash),
            )
        if fell:
            env.close()
            return
        record = RolloutRecord(
            task_id=args.task,
            checkpoint=str(args.checkpoint),
            spec_hash=env_cfg.spec_hash,
            pushes_on=args.pushes,
            candidates=count,
            initial_state_rule=INITIAL_STATE_RULE,
            env_choice_rule=ENV_CHOICE_RULE,
            upright=tuple(upright.tolist()),
            push_speed_totals_m_s=tuple(totals),
            chosen_env=chosen,
            pushes=tuple(pushes[chosen]),
        )
        args.record.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(
            f"[rollout] {steps} frames of env {chosen} of {count} "
            f"({int(upright.sum())} upright, {len(pushes[chosen])} pushes) to {args.out}"
        )
        env.close()


if __name__ == "__main__":
    main()
