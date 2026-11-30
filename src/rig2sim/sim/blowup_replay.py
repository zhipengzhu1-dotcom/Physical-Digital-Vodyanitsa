"""Replay one env of a Blowup dump (sim/blowup_recorder.py) in a fresh scene of the tracking task:
one env, the dumped Link masses, inertias and friction, no domain randomisation of its own. It
writes the state the dump's entry `--start` leaves the env in, then steps the dumped actions,
resets and pushes in the order DirectRLEnv.step runs them, and writes, per entry, the replayed
state beside the dumped one and whether the replay blew up. A JSON file of every Link's pose at
every physics step goes to `--poses` when asked, for a render.

Runs inside Isaac Lab:

    python -m rig2sim.sim.blowup_replay --dump <stepN-envM.npz> --out <replay.json> \
        [--start <entry>] [--poses <poses.json>]
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from isaaclab.app import add_launcher_args
from pydantic import BaseModel

from rig2sim.sim.blowup_recorder import STATE_FIELDS, BlowupDump, BodyState, read_dump
from rig2sim.sim.launch import simulation

TASK = "Rig2sim-Tracking-Dance-Proxy"


class ReplayedEntry(BaseModel):
    entry: int
    reset: bool
    fastest_link_m_s: float
    dumped_fastest_link_m_s: float
    fastest_link: str
    blowup: bool
    root_position_error_m: float
    joint_position_error_rad: float
    joint_velocity_error_rad_s: float


class Replay(BaseModel):
    dump: str
    start: int
    entries: list[ReplayedEntry]

    @property
    def blew_up(self) -> bool:
        return any(entry.blowup for entry in self.entries)


def start_state(dump: BlowupDump, entry: int) -> BodyState:
    """The state the env is in after `entry`: its state, or what a reset wrote then, with any
    push added to the root velocity."""
    history = dump.history
    reset = bool(history["reset"][entry])
    rows = [history[f"reset_{name}" if reset else name][entry] for name in STATE_FIELDS]
    state = BodyState(*(torch.tensor(row).unsqueeze(0) for row in rows))
    state.root_velocity[0, :2] += torch.tensor(history["push_m_s"][entry])
    return state


def replay(task: Any, dump: BlowupDump, start: int) -> tuple[Replay, list[dict[str, Any]]]:
    """Replay the dump's entries after `start` on env 0 of `task`, a TrackingEnv. Returns the
    comparison and every Link's pose at every physics step, positions relative to the env
    origin of the run."""
    robot = task.robot
    device = task.device
    ids = torch.tensor([0], device=device)
    history = dump.history
    origin = torch.tensor(dump.env_origin, device=device)
    body_names: list[str] = list(robot.data.body_names)
    if body_names != dump.body_names or list(robot.data.joint_names) != dump.joint_names:
        raise SystemExit("the dump's Links or joints are not the task's, in name or order")

    masses = torch.tensor(dump.masses_kg, dtype=torch.float32).unsqueeze(0)
    robot.set_masses_index(masses=masses.to(robot.data.body_mass.torch.device), env_ids=ids)
    inertias = torch.tensor(dump.inertias, dtype=torch.float32).unsqueeze(0)
    robot.set_inertias_index(
        inertias=inertias.to(robot.data.body_inertia.torch.device), env_ids=ids
    )
    import warp as wp

    robot.root_view.set_material_properties(
        wp.from_torch(torch.tensor(dump.materials, dtype=torch.float32).unsqueeze(0)),
        wp.from_torch(torch.tensor([0], dtype=torch.int32)),
    )

    def write(state: BodyState) -> None:
        """The writes of AmpEnv._reset_idx, in its order."""
        on = BodyState(*(value.to(device) for value in state))
        robot.reset(ids)
        task.scene.reset(ids)
        robot.write_root_link_pose_to_sim_index(root_pose=on.root_pose, env_ids=ids)
        robot.write_root_com_velocity_to_sim_index(root_velocity=on.root_velocity, env_ids=ids)
        robot.write_joint_position_to_sim_index(position=on.joint_positions, env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=on.joint_velocities, env_ids=ids)

    def poses() -> dict[str, Any]:
        data = robot.data
        positions = (data.body_pos_w.torch[0] - origin).tolist()
        rotations = data.body_quat_w.torch[0].tolist()
        return {name: [p, q] for name, p, q in zip(body_names, positions, rotations, strict=True)}

    task.reset()
    first = start_state(dump, start)
    write(first)
    task.episode_length_buf[0] = int(history["episode_step"][start]) * (not history["reset"][start])
    task._get_observations()
    frames = [poses()]
    entries: list[ReplayedEntry] = []
    for entry in range(start + 1, len(history["actions"])):
        task._pre_physics_step(torch.tensor(history["actions"][entry], device=device)[None])
        for _ in range(task.cfg.decimation):
            task._apply_action()
            task.scene.write_data_to_sim()
            task.sim.step(render=False)
            task.scene.update(dt=task.physics_dt)
            frames.append(poses())
        task.episode_length_buf += 1
        task._get_dones()
        task._get_rewards()
        data = robot.data
        speeds = data.body_lin_vel_w.torch[0].norm(dim=-1)
        state = task.body_state()
        dumped = {name: torch.tensor(history[name][entry], device=device) for name in STATE_FIELDS}
        entries.append(
            ReplayedEntry(
                entry=entry,
                reset=bool(history["reset"][entry]),
                fastest_link_m_s=float(speeds.max()),
                dumped_fastest_link_m_s=float(history["fastest_link_m_s"][entry]),
                fastest_link=body_names[int(speeds.argmax())],
                blowup=bool(task.blown[0]),
                root_position_error_m=float(
                    (state.root_pose[0, :3] - dumped["root_pose"][:3]).norm()
                ),
                joint_position_error_rad=float(
                    (state.joint_positions[0] - dumped["joint_positions"]).abs().max()
                ),
                joint_velocity_error_rad_s=float(
                    (state.joint_velocities[0] - dumped["joint_velocities"]).abs().max()
                ),
            )
        )
        if history["reset"][entry] or np.any(history["push_m_s"][entry]):
            write(start_state(dump, entry))
            if history["reset"][entry]:
                task.episode_length_buf[0] = 0
                if task.cfg.clear_ground_contacts:
                    task.clear_ground_contacts(ids)
        task._get_observations()
    return Replay(dump=str(dump.step), start=start, entries=entries), frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay one env of a Blowup dump.")
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0, help="The entry the replay starts after.")
    parser.add_argument("--poses", type=Path, help="Every Link's pose at every physics step.")
    parser.add_argument(
        "--no-clearing", action="store_true", help="Put a reset on the ground without clearing it."
    )
    add_launcher_args(parser)
    args = parser.parse_args()

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401  (registers the tasks)
    from isaaclab_rl.skrl import resolve_skrl_agent_cfg_entry_point
    from isaaclab_tasks.utils import resolve_task_config

    import rig2sim.sim.tasks  # noqa: F401  (registers this repo's tasks)

    dump = read_dump(args.dump)
    env_cfg, _ = resolve_task_config(
        TASK, resolve_skrl_agent_cfg_entry_point(None, "PPO"), play_mode=False, overrides=[]
    )
    if env_cfg.spec_hash != dump.spec_hash:
        raise SystemExit(
            f"the dump is of PhysicsProxySpec {dump.spec_hash[:12]}, the task's is "
            f"{env_cfg.spec_hash[:12]}"
        )
    env_cfg.scene.num_envs = 1
    env_cfg.seed = dump.seed
    env_cfg.events = None
    # The replay judges the Blowup itself and resets only where the dump did.
    env_cfg.early_termination = False
    env_cfg.clear_ground_contacts = not args.no_clearing
    with simulation(env_cfg, args):
        task = gym.make(TASK, cfg=env_cfg).unwrapped
        found, frames = replay(task, dump, args.start)
        args.out.write_text(found.model_dump_json(indent=1), encoding="utf-8")
        if args.poses:
            args.poses.write_text(json.dumps({"fps": 60, "poses": frames}), encoding="utf-8")
        for entry in found.entries:
            print(
                f"[replay] entry {entry.entry}{' reset' if entry.reset else ''}: fastest Link "
                f"{entry.fastest_link_m_s:.3g} m/s ({entry.fastest_link}), dumped "
                f"{entry.dumped_fastest_link_m_s:.3g}; root {entry.root_position_error_m:.2e} m, "
                f"joints {entry.joint_position_error_rad:.2e} rad, "
                f"{entry.joint_velocity_error_rad_s:.2e} rad/s from the dump",
                flush=True,
            )
        clearing = "with" if env_cfg.clear_ground_contacts else "without"
        print(f"[replay] Blowup: {found.blew_up}, {clearing} the clearing step", flush=True)
        task.close()


if __name__ == "__main__":
    main()
