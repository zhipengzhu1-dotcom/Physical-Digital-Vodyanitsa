"""Move standing envs of the tracking task to another spot on the ground at a reset, and compare
the control step after it with that of partner envs that start from the same state with no
contacts behind them (tests/regressions/test_ground_reset.py).

Every env starts in the ReferenceMotion's pose at clip time `--stand`, its PD targets on that pose.
Half of them stand on the ground for `--steps` control steps; each one's partner waits the same
steps 1 m up. Then the task resets every env (TrackingEnv._reset_idx, which schedules its clearing
step), and both envs of a pair are put in the state the standing one settled in, moved sideways by
one of `--moves` metres in one of `--directions` directions, before one control step. Each foot
lands where it stood, tilted as it stood, on another spot of the ground. PhysX keeps the friction
anchors of such a foot (sim/tracking_env.py): without the clearing step (`--no-clearing`) the env
that stood starts its new episode pulled back toward where it stood, and its partner does not.

Runs inside Isaac Lab:

    python -m rig2sim.sim.ground_reset --out <result.json> [--spec <spec.json> --usd <proxy.usda>]
        [--stand S] [--steps N] [--moves M ...] [--directions D] [--no-clearing]
"""

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from isaaclab.app import add_launcher_args
from pydantic import BaseModel

from rig2sim.sim.blowup_recorder import BodyState
from rig2sim.sim.launch import simulation

TASK = "Rig2sim-Tracking-Dance-Proxy"
WAIT_LIFT_M = 1.0


class GroundResetPair(BaseModel):
    move_m: float
    direction_deg: float
    stood_drop_m: float
    """How far the root of the env that stood sank while it stood."""
    settled_link_m_s: float
    """The fastest Link of the env that stood, at the end of its stand: it stood still if small."""
    stood_fastest_link_m_s: float
    waited_fastest_link_m_s: float
    stood_blowup: bool
    waited_blowup: bool
    root_gap_m: float
    """Between the two roots after the step, each from its env's origin."""
    joint_gap_rad: float


class GroundReset(BaseModel):
    spec_hash: str
    clearing: bool
    stand_s: float
    steps: int
    pairs: list[GroundResetPair]


def control_step(task: Any, actions: torch.Tensor) -> None:
    """DirectRLEnv.step up to its terminations, without its resets."""
    task._pre_physics_step(actions)
    for _ in range(task.cfg.decimation):
        task._apply_action()
        task.scene.write_data_to_sim()
        task.sim.step(render=False)
        task.scene.update(dt=task.physics_dt)
    task.episode_length_buf += 1
    task.common_step_counter += 1
    task._get_dones()


def holding(task: Any) -> torch.Tensor:
    """The actions whose PD targets are the joints' present positions (sim/action_mapping.py)."""
    lower, upper = task.dof_lower_limits, task.dof_upper_limits
    return (task.robot.data.joint_pos.torch - 0.5 * (upper + lower)) / (upper - lower)


def run(task: Any, stand_s: float, steps: int, offsets: torch.Tensor) -> list[Any]:
    """Returns, per env, the fastest Link and the Blowup flag after the step, the root position
    from the env's origin and the joints, and, per pair, how far the standing root sank and how
    fast its fastest Link was at the end of the stand. Envs [0, n/2) stand, [n/2, n) wait; env i
    and i + n/2 share `offsets[i]`."""
    robot = task.robot
    count = task.num_envs
    half = count // 2
    every = torch.arange(count, device=task.device)
    waiting = every[half:]
    origins = task.scene.env_origins

    task.reset()
    task._motion_loader.sample_times = lambda samples, duration=None: np.full(samples, stand_s)
    task._reset_idx(every)
    task._get_observations()
    stand_pose = robot.data.root_link_pose_w.torch.clone()
    raised = stand_pose[waiting].clone()
    raised[:, 2] += WAIT_LIFT_M
    actions = holding(task)
    for _ in range(steps):
        robot.write_root_link_pose_to_sim_index(root_pose=raised, env_ids=waiting)
        robot.write_root_com_velocity_to_sim_index(
            root_velocity=torch.zeros(len(waiting), 6, device=task.device), env_ids=waiting
        )
        task._get_observations()
        control_step(task, actions)
    data = robot.data
    drop = stand_pose[:half, 2] - data.root_link_pose_w.torch[:half, 2]
    settled = data.body_lin_vel_w.torch[:half].norm(dim=-1).max(dim=-1).values
    stood = BodyState(*(value[:half].clone() for value in task.body_state()))

    task._reset_idx(every)
    pose = stood.root_pose.repeat(2, 1)
    pose[:, :3] += origins - origins[:half].repeat(2, 1)
    pose[:, :2] += offsets.repeat(2, 1).to(task.device)
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=every)
    robot.write_root_com_velocity_to_sim_index(
        root_velocity=stood.root_velocity.repeat(2, 1), env_ids=every
    )
    robot.write_joint_position_to_sim_index(
        position=stood.joint_positions.repeat(2, 1), env_ids=every
    )
    robot.write_joint_velocity_to_sim_index(
        velocity=stood.joint_velocities.repeat(2, 1), env_ids=every
    )
    task._get_observations()
    control_step(task, holding(task))
    fastest = data.body_lin_vel_w.torch.norm(dim=-1).max(dim=-1).values
    root = data.root_link_pose_w.torch[:, :3] - origins
    return [fastest, task.blown.clone(), root, data.joint_pos.torch.clone(), drop, settled]


def main() -> None:
    parser = argparse.ArgumentParser(description="Move standing envs with the task's reset.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spec", type=Path, help="The PhysicsProxySpec; build/proxy's if absent.")
    parser.add_argument("--usd", type=Path, help="Its USD, from sim/proxy_usd.py.")
    parser.add_argument("--stand", type=float, default=0.0, help="Clip time of the standing pose.")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--moves", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--no-clearing", action="store_true")
    add_launcher_args(parser)
    args = parser.parse_args()

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401  (registers the tasks)
    from isaaclab.utils import replace
    from isaaclab_rl.skrl import resolve_skrl_agent_cfg_entry_point
    from isaaclab_tasks.utils import resolve_task_config

    import rig2sim.sim.tasks  # noqa: F401  (registers this repo's tasks)
    from rig2sim.core.proxy_spec import PhysicsProxySpec
    from rig2sim.sim.proxy_asset import proxy_articulation_cfg

    env_cfg, _ = resolve_task_config(
        TASK, resolve_skrl_agent_cfg_entry_point(None, "PPO"), play_mode=False, overrides=[]
    )
    if args.spec is not None and args.usd is not None:
        spec = PhysicsProxySpec.model_validate_json(args.spec.read_text(encoding="utf-8"))
        env_cfg.spec_hash = spec.spec_hash()
        env_cfg.scene.robot = replace(
            proxy_articulation_cfg(args.usd, spec), prim_path="{ENV_REGEX_NS}/Robot"
        )
    angles = [2 * math.pi * k / args.directions for k in range(args.directions)]
    pairs = [(move, angle) for move in args.moves for angle in angles]
    offsets = torch.tensor([[m * math.cos(a), m * math.sin(a)] for m, a in pairs])
    env_cfg.scene.num_envs = 2 * len(pairs)
    env_cfg.seed = 0
    env_cfg.events = None
    # The step after the reset is judged here; the task ends nothing and dumps nothing.
    env_cfg.early_termination = False
    env_cfg.clear_ground_contacts = not args.no_clearing
    with simulation(env_cfg, args):
        task = gym.make(TASK, cfg=env_cfg).unwrapped
        fastest, blown, root, joints, drop, settled = run(task, args.stand, args.steps, offsets)
        half = len(pairs)
        result = GroundReset(
            spec_hash=env_cfg.spec_hash or "",
            clearing=env_cfg.clear_ground_contacts,
            stand_s=args.stand,
            steps=args.steps,
            pairs=[
                GroundResetPair(
                    move_m=move,
                    direction_deg=math.degrees(angle),
                    stood_drop_m=float(drop[i]),
                    settled_link_m_s=float(settled[i]),
                    stood_fastest_link_m_s=float(fastest[i]),
                    waited_fastest_link_m_s=float(fastest[half + i]),
                    stood_blowup=bool(blown[i]),
                    waited_blowup=bool(blown[half + i]),
                    root_gap_m=float((root[i] - root[half + i]).norm()),
                    joint_gap_rad=float((joints[i] - joints[half + i]).abs().max()),
                )
                for i, (move, angle) in enumerate(pairs)
            ],
        )
        args.out.write_text(result.model_dump_json(indent=1), encoding="utf-8")
        for pair in result.pairs:
            print(
                f"[ground_reset] {pair.move_m:.2f} m at {pair.direction_deg:3.0f} deg: fastest "
                f"Link {pair.stood_fastest_link_m_s:.3g} m/s stood, "
                f"{pair.waited_fastest_link_m_s:.3g} waited; gaps {pair.root_gap_m:.1e} m, "
                f"{pair.joint_gap_rad:.1e} rad; "
                f"sank {pair.stood_drop_m:.3f} m, settled at {pair.settled_link_m_s:.2g} m/s",
                flush=True,
            )
        stood = sum(pair.stood_blowup for pair in result.pairs)
        waited = sum(pair.waited_blowup for pair in result.pairs)
        clearing = "with" if result.clearing else "without"
        print(
            f"[ground_reset] {len(pairs)} pairs {clearing} the clearing step: Blowups {stood} "
            f"stood, {waited} waited; largest gaps "
            f"{max(p.root_gap_m for p in result.pairs):.2e} m, "
            f"{max(p.joint_gap_rad for p in result.pairs):.2e} rad",
            flush=True,
        )
        task.close()


if __name__ == "__main__":
    main()
