"""The tracking task (CONTRACT.md D1, the half AMP is not): the AMP task's body and action
mapping, rewarded each control step for agreeing with the ReferenceMotion's frame at that step's
clip time (sim/tracking.py). An env starts at a clip time drawn as the AMP task draws it, in the
ReferenceMotion's state at that time, and its clip time then runs with the episode. It ends when
the reference body falls under the termination height, as the AMP task does, or at a Blowup.

Every env's last control steps are kept (sim/blowup_recorder.py). When a Blowup ends an env, its
entries go to a dump with what a replay needs (sim/blowup_replay.py): `blowups/` under the working
directory when that is under build/, as `verify train`'s run directory is, else build/blowups/.

After a reset an env waits out one physics step clear of the ground before it is put back in the
state the reset left it in (ProxyTrackingEnvCfg.clear_ground_contacts). PhysX keeps a friction
patch's anchors from one step to the next while the two shapes stay in contact and checks them
only along the contact normal (`pointsAreClose` in the GPU solver's contact prep), so a foot
moved by a reset from one spot on the ground to another keeps its anchor on the ground where it
stood, and friction drags it back toward that spot. 16 of 16 replayed Blowups did that; a physics
step clear of the ground before the reset ended all 16. With the clearing step none of the 17
dumps blew up in replay, and 600 steps of 25600 envs under run 4's Policy had no Blowup, against
17 without it (measured, build/checks/blowup-recorder/)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import torch
import warp as wp
from isaaclab_physx.physics import PhysxManager

from rig2sim.sim.amp_env import AmpEnv, compute_obs
from rig2sim.sim.amp_env_cfg import BUILD
from rig2sim.sim.blowup_recorder import BlowupDump, BlowupRecorder, BodyState, write_dump
from rig2sim.sim.tracking import Agreement, Frame, ReferenceTable, agreement, blown_up
from rig2sim.sim.tracking_env_cfg import ProxyTrackingEnvCfg

CLEARING_LIFT_M: Final = 1.0
"""How far above the state a reset wrote an env waits out its clearing physics step: far past the
0.05 m contact offset, so PhysX finds no contact with the ground and drops the friction anchors,
and well inside the env's own 10 m of spacing."""


def blowup_dir() -> Path:
    here = Path.cwd().resolve()
    return here / "blowups" if here.is_relative_to(BUILD) else BUILD / "blowups"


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
        self.recorder = BlowupRecorder(self.num_envs, self.robot.num_joints, device=self.device)
        data = self.robot.data
        # As the startup domain randomisation left them.
        self.masses_kg = data.body_mass.torch.cpu().numpy()
        self.inertias = data.body_inertia.torch.cpu().numpy()
        self.materials = wp.to_torch(self.robot.root_view.get_material_properties()).cpu().numpy()
        if cfg.clear_ground_contacts and cfg.decimation < 2:
            raise ValueError("the clearing step needs two physics steps per control step")
        self.clearing = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.clearing_due = False
        self.cleared: tuple[torch.Tensor, BodyState] | None = None
        self.substep = 0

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

    def body_state(self) -> BodyState:
        data = self.robot.data
        return BodyState(
            root_pose=data.root_link_pose_w.torch,
            root_velocity=data.root_com_vel_w.torch,
            joint_positions=data.joint_pos.torch,
            joint_velocities=data.joint_vel.torch,
        )

    def _pre_physics_step(self, actions: torch.Tensor):
        super()._pre_physics_step(actions)
        self.recorder.begin_step(self.actions)
        self.substep = 0

    def clear_ground_contacts(self, env_ids: torch.Tensor) -> None:
        """Hold these envs clear of the ground for the next physics step, then put them back in
        the state they are in when that step starts."""
        if len(env_ids):
            self.clearing[env_ids] = True
            self.clearing_due = True

    def _apply_action(self):
        if self.clearing_due:
            self.clear_or_put_back()
        super()._apply_action()
        self.substep += 1

    def clear_or_put_back(self) -> None:
        """Raise the clearing envs before the first physics step of the control step, and put
        them back before the second. What happened to them in between is dropped."""
        robot = self.robot
        if self.substep == 0:
            ids = self.clearing.nonzero().squeeze(-1)
            state = BodyState(*(value[ids].clone() for value in self.body_state()))
            self.cleared = (ids, state)
            raised = state.root_pose.clone()
            raised[:, 2] += CLEARING_LIFT_M
            robot.write_root_link_pose_to_sim_index(root_pose=raised, env_ids=ids)
        elif self.substep == 1 and self.cleared is not None:
            ids, state = self.cleared
            robot.write_root_link_pose_to_sim_index(root_pose=state.root_pose, env_ids=ids)
            robot.write_root_com_velocity_to_sim_index(
                root_velocity=state.root_velocity, env_ids=ids
            )
            robot.write_joint_position_to_sim_index(position=state.joint_positions, env_ids=ids)
            robot.write_joint_velocity_to_sim_index(velocity=state.joint_velocities, env_ids=ids)
            self.clearing[ids] = False
            self.clearing_due = False
            self.cleared = None
        else:
            return
        # PhysX steps without forward kinematics; the Links must move with the root before it.
        PhysxManager.update_kinematics()

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)
        # Before the first physics step there is nothing on the ground to clear.
        if self.cfg.clear_ground_contacts and self.common_step_counter > 0:
            ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
            self.clear_ground_contacts(ids)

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
        fastest = data.body_lin_vel_w.torch.norm(dim=-1).max(dim=-1).values
        self.recorder.after_physics(
            self.body_state(), self.clip_times(), self.episode_length_buf, fastest
        )
        if self.cfg.early_termination:
            died = died | self.blown
            if self.blown.any():
                self.dump_blowups()
        return died, time_out | (self.clip_times() >= self.reference.duration + self.cfg.end_hold_s)

    def dump_blowups(self) -> None:
        directory = blowup_dir()
        for env in self.blown.nonzero().flatten().tolist():
            path = directory / f"step{self.common_step_counter:07d}-env{env:05d}.npz"
            write_dump(
                path,
                BlowupDump(
                    history=self.recorder.history(env),
                    masses_kg=self.masses_kg[env],
                    inertias=self.inertias[env],
                    materials=self.materials[env],
                    env=env,
                    num_envs=self.num_envs,
                    env_origin=self.scene.env_origins[env].cpu().numpy(),
                    seed=-1 if self.cfg.seed is None else self.cfg.seed,
                    spec_hash=self.cfg.spec_hash or "",
                    step=self.common_step_counter,
                    joint_names=list(self.robot.data.joint_names),
                    body_names=list(self.robot.data.body_names),
                    physics_dt_s=self.physics_dt,
                    decimation=self.cfg.decimation,
                ),
            )
            print(f"[tracking] Blowup in env {env} at step {self.common_step_counter}: {path}")

    def _reset_strategy_random(
        self, env_ids: torch.Tensor, start: bool = False, times: np.ndarray | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        count = env_ids.shape[0]
        if times is None:
            times = np.zeros(count) if start else self._motion_loader.sample_times(count)
        self.start_times[env_ids] = torch.as_tensor(times, dtype=torch.float32, device=self.device)
        root_state, joint_positions, joint_velocities = super()._reset_strategy_random(
            env_ids, start, times
        )
        written = BodyState(root_state[:, :7], root_state[:, 7:], joint_positions, joint_velocities)
        self.recorder.reset_written(env_ids, written)
        return root_state, joint_positions, joint_velocities
