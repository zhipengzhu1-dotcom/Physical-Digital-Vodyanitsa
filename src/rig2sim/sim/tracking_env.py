"""The tracking task (CONTRACT.md D1, the half AMP is not): the AMP task's body and action
mapping, rewarded each control step for agreeing with the ReferenceMotion's frame at that step's
clip time (sim/tracking.py). An env starts at a clip time drawn as the AMP task draws it, in the
ReferenceMotion's state at that time, and its clip time then runs with the episode. It ends when
the reference body falls under the termination height, as the AMP task does, or at a Blowup."""

from __future__ import annotations

import numpy as np
import torch

from rig2sim.sim.amp_env import AmpEnv, compute_obs
from rig2sim.sim.tracking import Agreement, Frame, ReferenceTable, agreement, blown_up
from rig2sim.sim.tracking_env_cfg import ProxyTrackingEnvCfg


class TrackingEnv(AmpEnv):
    cfg: ProxyTrackingEnvCfg

    def __init__(self, cfg: ProxyTrackingEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        motion = self._motion_loader
        root = self.motion_ref_body_index
        self.reference = ReferenceTable(
            Frame(
                dof_positions=motion.dof_positions[:, self.motion_dof_indexes],
                dof_velocities=motion.dof_velocities[:, self.motion_dof_indexes],
                root_position=motion.body_positions[:, root],
                root_rotation=motion.body_rotations[:, root],
                root_linear_velocity=motion.body_linear_velocities[:, root],
                root_angular_velocity=motion.body_angular_velocities[:, root],
                key_positions=motion.body_positions[:, self.motion_key_body_indexes],
            ),
            dt=float(motion.dt),
        )
        self.start_times = torch.zeros(self.num_envs, device=self.device)
        self.agreement: Agreement | None = None
        self.blown = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def clip_times(self, steps_ahead: int = 0) -> torch.Tensor:
        return self.start_times + (self.episode_length_buf + steps_ahead) * self.step_dt

    def body_frame(self) -> Frame:
        data = self.robot.data
        origins = self.scene.env_origins
        root = self.ref_body_index
        positions = data.body_pos_w.torch
        return Frame(
            dof_positions=data.joint_pos.torch,
            dof_velocities=data.joint_vel.torch,
            root_position=positions[:, root] - origins,
            root_rotation=data.body_quat_w.torch[:, root],
            root_linear_velocity=data.body_lin_vel_w.torch[:, root],
            root_angular_velocity=data.body_ang_vel_w.torch[:, root],
            key_positions=positions[:, self.key_body_indexes] - origins.unsqueeze(1),
        )

    def _get_observations(self) -> dict:
        own = super()._get_observations()["policy"]
        ahead = self.reference.at(self.clip_times(steps_ahead=1))
        body = self.body_frame()
        observation = torch.cat(
            (
                own,
                compute_obs(
                    ahead.dof_positions,
                    ahead.dof_velocities,
                    ahead.root_position,
                    ahead.root_rotation,
                    ahead.root_linear_velocity,
                    ahead.root_angular_velocity,
                    ahead.key_positions,
                ),
                ahead.root_position - body.root_position,
                (self.clip_times() / self.reference.duration).clamp(0.0, 1.0).unsqueeze(-1),
            ),
            dim=-1,
        )
        if self.agreement is not None:
            calm = ~self.blown
            self.extras["log"] = {
                "blowups": self.blown.sum().float(),
                "agreement_pose": self.agreement.pose[calm].mean(),
                "agreement_velocity": self.agreement.velocity[calm].mean(),
                "agreement_key": self.agreement.key[calm].mean(),
                "agreement_root": self.agreement.root[calm].mean(),
                "joint_error_deg": torch.rad2deg(self.agreement.joint_error_rad[calm].mean()),
                "root_drift_m": self.agreement.root_drift_m[calm].mean(),
            }
        return {"policy": observation}

    def _get_rewards(self) -> torch.Tensor:
        self.agreement = agreement(self.body_frame(), self.reference.at(self.clip_times()))
        return torch.where(self.blown, 0.0, self.agreement.reward)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        died, time_out = super()._get_dones()
        data = self.robot.data
        self.blown = blown_up(
            data.body_lin_vel_w.torch,
            data.body_pos_w.torch,
            data.joint_pos.torch,
            data.joint_vel.torch,
        )
        if self.cfg.early_termination:
            died = died | self.blown
        return died, time_out | (self.clip_times() >= self.reference.duration + self.cfg.end_hold_s)

    def _reset_strategy_random(
        self, env_ids: torch.Tensor, start: bool = False, times: np.ndarray | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        count = env_ids.shape[0]
        if times is None:
            times = np.zeros(count) if start else self._motion_loader.sample_times(count)
        self.start_times[env_ids] = torch.as_tensor(times, dtype=torch.float32, device=self.device)
        return super()._reset_strategy_random(env_ids, start, times)
