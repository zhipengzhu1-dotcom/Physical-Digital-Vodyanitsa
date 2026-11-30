# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The AMP environment of Isaac Lab's humanoid_amp task (isaaclab_tasks/contrib/humanoid_amp/
humanoid_amp_env.py at the pinned commit), copied for the task this repo owns (CONTRACT.md M3.5).

Changed from the stock environment:
- It loads motions through sim/amp_motion.py, which hands back rotations scalar last and refuses a
  motion built for another PhysicsProxySpec. The reset and the AMP observation now read the
  quaternions in the order the Isaac Lab 3.0 API takes them.
- Before each physics step's actuator compute it refreshes the joint state the actuator telemetry
  reads. Isaac Lab's implicit-actuator telemetry reads a joint-state buffer that only a read of
  `data.joint_pos` or `data.joint_vel` refreshes, so on the second physics step of a control step
  it pairs the new target with the state one physics step old (build/checks/m35/step1/).
- The action mapping clips actions and caps each 3-DOF joint's target short of the rotation-vector
  flip (`pd_targets`, user, 2026-11-30).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply

from rig2sim.sim.amp_env_cfg import AmpEnvCfg
from rig2sim.sim.amp_motion import MotionLoader

ACTION_CLIP = 1.0
TARGET_ROTATION_CAP_RAD = math.radians(175.0)


def rotation_vector_triplets(joint_names: Sequence[str]) -> list[list[int]]:
    """The indices of each 3-DOF joint's x, y and z DOFs, which PhysX reads as one rotation
    vector."""
    names = list(joint_names)
    return [
        [names.index(f"{name[:-2]}_{axis}") for axis in "xyz"]
        for name in names
        if name.endswith("_x") and {f"{name[:-2]}_y", f"{name[:-2]}_z"} <= set(names)
    ]


def pd_targets(
    actions: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, triplets: torch.Tensor
) -> torch.Tensor:
    """The task's action mapping. Actions are clipped to [-1, 1]; an action of 0 targets the middle
    of a joint's range, and each unit of action spans the whole range. Then each 3-DOF joint's
    target, a rotation vector (`triplets`, one row of DOF indices per joint), is shortened to at
    most 175 deg. PhysX's rotation vector flips at 180 deg, and the stock shoulder limits reach it:
    a target past the flip turned the PD error around and spun the arm at the joint velocity cap
    (build/checks/m35/random-action/cap_proto.py)."""
    target = 0.5 * (upper + lower) + (upper - lower) * actions.clamp(-ACTION_CLIP, ACTION_CLIP)
    vectors = target[:, triplets]
    length = vectors.norm(dim=-1, keepdim=True)
    target[:, triplets] = vectors * (
        TARGET_ROTATION_CAP_RAD / length.clamp(min=TARGET_ROTATION_CAP_RAD)
    )
    return target


class AmpEnv(DirectRLEnv):
    cfg: AmpEnvCfg

    def __init__(self, cfg: AmpEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.robot = self.scene["robot"]

        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits.torch
        self.dof_lower_limits = soft_joint_pos_limits[0, :, 0]
        self.dof_upper_limits = soft_joint_pos_limits[0, :, 1]
        self.rotation_vector_dofs = torch.tensor(
            rotation_vector_triplets(self.robot.data.joint_names), device=self.device
        )

        # load motion
        self._motion_loader = MotionLoader(
            motion_file=self.cfg.motion_file, device=self.device, spec_hash=self.cfg.spec_hash
        )

        # DOF and key body indexes
        key_body_names = ["right_hand", "left_hand", "right_foot", "left_foot"]
        self.ref_body_index = self.robot.data.body_names.index(self.cfg.reference_body)
        self.key_body_indexes = [self.robot.data.body_names.index(name) for name in key_body_names]
        self.motion_dof_indexes = self._motion_loader.get_dof_index(self.robot.data.joint_names)
        self.motion_ref_body_index = self._motion_loader.get_body_index([self.cfg.reference_body])[
            0
        ]
        self.motion_key_body_indexes = self._motion_loader.get_body_index(key_body_names)

        # reconfigure AMP observation space according to the number of observations and create
        # the buffer
        self.amp_observation_size = self.cfg.num_amp_observations * self.cfg.amp_observation_space
        self.amp_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.amp_observation_size,)
        )
        self.amp_observation_buffer = torch.zeros(
            (self.num_envs, self.cfg.num_amp_observations, self.cfg.amp_observation_space),
            device=self.device,
        )

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = actions.clone()

    def _apply_action(self):
        target = pd_targets(
            self.actions, self.dof_lower_limits, self.dof_upper_limits, self.rotation_vector_dofs
        )
        self.robot.set_joint_position_target_index(target=target)
        # Refresh the joint state the actuator telemetry reads (see the module docstring).
        self.robot.data.joint_pos  # noqa: B018
        self.robot.data.joint_vel  # noqa: B018

    def _get_observations(self) -> dict:
        # build task observation
        obs = compute_obs(
            self.robot.data.joint_pos.torch,
            self.robot.data.joint_vel.torch,
            self.robot.data.body_pos_w.torch[:, self.ref_body_index],
            self.robot.data.body_quat_w.torch[:, self.ref_body_index],
            self.robot.data.body_lin_vel_w.torch[:, self.ref_body_index],
            self.robot.data.body_ang_vel_w.torch[:, self.ref_body_index],
            self.robot.data.body_pos_w.torch[:, self.key_body_indexes],
        )

        # update AMP observation history
        for i in reversed(range(self.cfg.num_amp_observations - 1)):
            self.amp_observation_buffer[:, i + 1] = self.amp_observation_buffer[:, i]
        # build AMP observation
        self.amp_observation_buffer[:, 0] = obs.clone()
        self.extras = {"amp_obs": self.amp_observation_buffer.view(-1, self.amp_observation_size)}

        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        return torch.ones((self.num_envs,), dtype=torch.float32, device=self.sim.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        if self.cfg.early_termination:
            died = (
                self.robot.data.body_pos_w.torch[:, self.ref_body_index, 2]
                < self.cfg.termination_height
            )
        else:
            died = torch.zeros_like(time_out)
        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            # Convert warp array to torch tensor if needed
            env_ids = (
                wp.to_torch(self.robot._ALL_INDICES)
                if isinstance(self.robot._ALL_INDICES, wp.array)
                else self.robot._ALL_INDICES
            )
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)

        if self.cfg.reset_strategy == "default":
            root_state, joint_pos, joint_vel = self._reset_strategy_default(env_ids)
        elif self.cfg.reset_strategy.startswith("random"):
            start = "start" in self.cfg.reset_strategy
            root_state, joint_pos, joint_vel = self._reset_strategy_random(env_ids, start)
        else:
            raise ValueError(f"Unknown reset strategy: {self.cfg.reset_strategy}")

        self.robot.write_root_link_pose_to_sim_index(root_pose=root_state[:, :7], env_ids=env_ids)
        self.robot.write_root_com_velocity_to_sim_index(
            root_velocity=root_state[:, 7:], env_ids=env_ids
        )
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

    # reset strategies

    def _reset_strategy_default(
        self, env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        default_root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        default_root_vel = self.robot.data.default_root_vel.torch[env_ids].clone()
        default_root_pose[:, :3] += self.scene.env_origins[env_ids]
        root_state = torch.cat([default_root_pose, default_root_vel], dim=-1)
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel.torch[env_ids].clone()
        return root_state, joint_pos, joint_vel

    def _reset_strategy_random(
        self, env_ids: torch.Tensor, start: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # sample random motion times (or zeros if start is True)
        num_samples = env_ids.shape[0]
        times = np.zeros(num_samples) if start else self._motion_loader.sample_times(num_samples)
        # sample random motions
        (
            dof_positions,
            dof_velocities,
            body_positions,
            body_rotations,
            body_linear_velocities,
            body_angular_velocities,
        ) = self._motion_loader.sample(num_samples=num_samples, times=times)

        # get root transforms (the humanoid torso)
        motion_torso_index = self._motion_loader.get_body_index(["torso"])[0]
        root_state = torch.cat(
            [
                self.robot.data.default_root_pose.torch[env_ids],
                self.robot.data.default_root_vel.torch[env_ids],
            ],
            dim=-1,
        ).clone()
        root_state[:, 0:3] = body_positions[:, motion_torso_index] + self.scene.env_origins[env_ids]
        root_state[:, 2] += 0.15  # lift the humanoid slightly to avoid collisions with the ground
        root_state[:, 3:7] = body_rotations[:, motion_torso_index]
        root_state[:, 7:10] = body_linear_velocities[:, motion_torso_index]
        root_state[:, 10:13] = body_angular_velocities[:, motion_torso_index]
        # get DOFs state
        dof_pos = dof_positions[:, self.motion_dof_indexes]
        dof_vel = dof_velocities[:, self.motion_dof_indexes]

        # update AMP observation
        amp_observations = self.collect_reference_motions(num_samples, times)
        self.amp_observation_buffer[env_ids] = amp_observations.view(
            num_samples, self.cfg.num_amp_observations, -1
        )

        return root_state, dof_pos, dof_vel

    # env methods

    def collect_reference_motions(
        self, num_samples: int, current_times: np.ndarray | None = None
    ) -> torch.Tensor:
        # sample random motion times (or use the one specified)
        if current_times is None:
            current_times = self._motion_loader.sample_times(num_samples)
        times = (
            np.expand_dims(current_times, axis=-1)
            - self._motion_loader.dt * np.arange(0, self.cfg.num_amp_observations)
        ).flatten()
        # get motions
        (
            dof_positions,
            dof_velocities,
            body_positions,
            body_rotations,
            body_linear_velocities,
            body_angular_velocities,
        ) = self._motion_loader.sample(num_samples=num_samples, times=times)
        # compute AMP observation
        amp_observation = compute_obs(
            dof_positions[:, self.motion_dof_indexes],
            dof_velocities[:, self.motion_dof_indexes],
            body_positions[:, self.motion_ref_body_index],
            body_rotations[:, self.motion_ref_body_index],
            body_linear_velocities[:, self.motion_ref_body_index],
            body_angular_velocities[:, self.motion_ref_body_index],
            body_positions[:, self.motion_key_body_indexes],
        )
        return amp_observation.view(-1, self.amp_observation_size)


@torch.jit.script
def quaternion_to_tangent_and_normal(q: torch.Tensor) -> torch.Tensor:
    ref_tangent = torch.zeros_like(q[..., :3])
    ref_normal = torch.zeros_like(q[..., :3])
    ref_tangent[..., 0] = 1
    ref_normal[..., -1] = 1
    tangent = quat_apply(q, ref_tangent)
    normal = quat_apply(q, ref_normal)
    return torch.cat([tangent, normal], dim=len(tangent.shape) - 1)


@torch.jit.script
def compute_obs(
    dof_positions: torch.Tensor,
    dof_velocities: torch.Tensor,
    root_positions: torch.Tensor,
    root_rotations: torch.Tensor,
    root_linear_velocities: torch.Tensor,
    root_angular_velocities: torch.Tensor,
    key_body_positions: torch.Tensor,
) -> torch.Tensor:
    obs = torch.cat(
        (
            dof_positions,
            dof_velocities,
            root_positions[:, 2:3],  # root body height
            quaternion_to_tangent_and_normal(root_rotations),
            root_linear_velocities,
            root_angular_velocities,
            (key_body_positions - root_positions.unsqueeze(-2)).view(
                key_body_positions.shape[0], -1
            ),
        ),
        dim=-1,
    )
    return obs
