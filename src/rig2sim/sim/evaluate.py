"""Measure the share of envs a Policy keeps upright, under one condition, with or without
pushes, over one segment of the ReferenceMotion, its dance or its ending. core/evaluation.py
holds the rules: env count, length, initial states, pushes, seed.

Runs inside Isaac Lab, one process per condition and segment:

    python -m rig2sim.sim.evaluate --task <gym id> --algorithm AMP \
        --checkpoint <agent.pt> [--pushes] [--segment dance|ending] --out <evaluation.json>
"""

import argparse
from pathlib import Path

from isaaclab.app import add_launcher_args

from rig2sim.core.evaluation import (
    AT_EFFORT_LIMIT_SHARE,
    AT_POSITION_LIMIT_RAD,
    EVALUATION_ENVS,
    EVALUATION_SECONDS,
    EVALUATION_SEED,
    INITIAL_STATE_RULE,
    LIMIT_RULE,
    PUSH_INTERVAL_S,
    PUSH_SPEED_M_S,
    SEGMENTS,
    TORQUE_RULE,
    UPRIGHT_RULE,
    Evaluation,
)
from rig2sim.sim.launch import simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure how many envs a Policy keeps upright.")
    parser.add_argument("--task", required=True, help="Registered Gym task id.")
    parser.add_argument("--algorithm", required=True, help="skrl algorithm, for example AMP.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="skrl agent checkpoint.")
    parser.add_argument("--pushes", action="store_true", help="Push the root Link at intervals.")
    parser.add_argument(
        "--segment", choices=SEGMENTS, default="dance", help="Where the envs start in the motion."
    )
    parser.add_argument("--out", type=Path, required=True, help="JSON file for the result.")
    add_launcher_args(parser)
    args = parser.parse_args()

    # Isaac Lab scripts import the simulation stack only after the arguments parse.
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

    env_cfg, agent_cfg = resolve_task_config(
        args.task,
        resolve_skrl_agent_cfg_entry_point(None, args.algorithm),
        play_mode=True,
        overrides=[],
    )
    if env_cfg.reset_strategy != "random":
        raise SystemExit(
            f"the initial-state rule needs reset_strategy 'random', not {env_cfg.reset_strategy!r}"
        )
    env_cfg.scene.num_envs = EVALUATION_ENVS
    env_cfg.seed = EVALUATION_SEED
    env_cfg.early_termination = False
    env_cfg.episode_length_s = 2 * EVALUATION_SECONDS
    env_cfg.reset_lift_m = 0.0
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

        # The task's reset draws motion times at random. The rule fixes them instead.
        motion = task._motion_loader
        first, last = (
            (0.0, motion.dance_duration)
            if args.segment == "dance"
            else (motion.dance_duration, motion.start_duration)
        )
        if last <= first:
            raise SystemExit(f"{env_cfg.motion_file} has no ending to measure")
        starts = first + np.arange(EVALUATION_ENVS) * (last - first) / EVALUATION_ENVS
        motion.sample_times = lambda num_samples, duration=None: starts[:num_samples]

        generator = torch.Generator(device=task.device).manual_seed(EVALUATION_SEED)

        def uniform(low_high: tuple[float, float], count: int) -> torch.Tensor:
            low, high = low_high
            return low + (high - low) * torch.rand(count, generator=generator, device=task.device)

        # skrl's wrapper resets the env on its first reset() only, so a process measures once.
        observations, _ = env.reset()
        states = env.state()
        steps = round(EVALUATION_SECONDS / task.step_dt)
        upright = torch.ones(task.num_envs, dtype=torch.bool, device=task.device)
        reset = torch.zeros(task.num_envs, dtype=torch.bool, device=task.device)
        fell_at = torch.full((task.num_envs,), -1, dtype=torch.long, device=task.device)
        next_push = uniform(PUSH_INTERVAL_S, task.num_envs)
        applied = 0
        joints = robot.data.joint_names
        torque_peak = torch.zeros(len(joints), device=task.device)
        torque_squares = torch.zeros(len(joints), device=task.device)
        torque_samples = 0
        limits = robot.data.joint_pos_limits.torch
        effort_limits = robot.data.joint_effort_limits.torch
        at_position_limit = torch.zeros(len(joints), device=task.device)
        at_effort_limit = torch.zeros(len(joints), device=task.device)
        with torch.no_grad():
            for step in range(steps):
                due = (step * task.step_dt >= next_push).nonzero(as_tuple=True)[0]
                if args.pushes and len(due):
                    push(robot, due, PUSH_SPEED_M_S, generator)
                    applied += len(due)
                    next_push[due] += uniform(PUSH_INTERVAL_S, len(due))
                output = agent.act(observations, states, timestep=0, timesteps=0)[1]
                observations, _, terminated, truncated, _ = env.step(output["mean_actions"])
                states = env.state()
                reset |= (terminated | truncated).view(-1)
                height = robot.data.body_pos_w.torch[:, task.ref_body_index, 2]
                rotation = robot.data.body_quat_w.torch[:, task.ref_body_index]
                upright &= stands(height, rotation, env_cfg.termination_height)
                fell_at[(fell_at < 0) & ~upright] = step
                torque = robot.actuators.applied_effort.torch[upright].abs()
                if len(torque):
                    torque_peak = torch.maximum(torque_peak, torque.max(dim=0).values)
                    torque_squares += (torque**2).sum(dim=0)
                    torque_samples += len(torque)
                    position = robot.data.joint_pos.torch[upright]
                    low, high = limits[upright, :, 0], limits[upright, :, 1]
                    at_position_limit += (
                        (position <= low + AT_POSITION_LIMIT_RAD)
                        | (position >= high - AT_POSITION_LIMIT_RAD)
                    ).sum(dim=0)
                    at_effort_limit += (
                        torque >= AT_EFFORT_LIMIT_SHARE * effort_limits[upright]
                    ).sum(dim=0)
        if reset.any():
            raise SystemExit(f"{int(reset.sum())} envs reset during the measurement")
        result = Evaluation(
            task_id=args.task,
            checkpoint=str(args.checkpoint),
            pushes=args.pushes,
            segment=args.segment,
            envs=task.num_envs,
            seconds=steps * task.step_dt,
            control_steps=steps,
            reference_body=env_cfg.reference_body,
            termination_height_m=env_cfg.termination_height,
            upright_envs=int(upright.sum()),
            fell_at_step=tuple(None if step < 0 else step for step in fell_at.tolist()),
            pushes_applied=applied,
            initial_state_rule=INITIAL_STATE_RULE,
            upright_rule=UPRIGHT_RULE,
            torque_peak_n_m=dict(zip(joints, torque_peak.tolist(), strict=True)),
            torque_rms_n_m=dict(
                zip(
                    joints,
                    (torque_squares / max(torque_samples, 1)).sqrt().tolist(),
                    strict=True,
                )
            ),
            torque_rule=TORQUE_RULE,
            at_position_limit_share=dict(
                zip(joints, (at_position_limit / max(torque_samples, 1)).tolist(), strict=True)
            ),
            at_effort_limit_share=dict(
                zip(joints, (at_effort_limit / max(torque_samples, 1)).tolist(), strict=True)
            ),
            limit_rule=LIMIT_RULE,
        )
        args.out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"[evaluate] {result.model_dump_json()}")
        env.close()


if __name__ == "__main__":
    main()
