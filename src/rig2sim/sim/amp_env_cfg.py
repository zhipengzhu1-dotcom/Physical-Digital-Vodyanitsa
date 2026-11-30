# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The config of Isaac Lab's humanoid_amp task (isaaclab_tasks/contrib/humanoid_amp/
humanoid_amp_env_cfg.py at the pinned commit), copied for the task this repo owns (M3.5).

Changed from the stock config: a field holds the PhysicsProxySpec hash the motion must carry (None
for the stock humanoid); the stock body is sim/stock_body.py's, its knee and elbow drives authored
where PhysX reads them and the published gains; the ground material takes its Isaac Lab 3.0 name.
"""

from __future__ import annotations

from dataclasses import MISSING
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from isaaclab_tasks.contrib.humanoid_amp import motions

from rig2sim.sim.stock_body import STOCK_BODY_CFG, with_gear_limits

STOCK_DANCE_CLIP = str(Path(motions.__file__).resolve().parent / "humanoid_dance.npz")
"""The stock dance clip. It names no PhysicsProxySpec and drives the stock humanoid only."""


@configclass
class AmpSceneCfg(InteractiveSceneCfg):
    robot = replace(STOCK_BODY_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        collision_group=-1,
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=PhysxRigidBodyMaterialCfg(
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            )
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class AmpEnvCfg(DirectRLEnvCfg):
    """AMP environment config (base class)."""

    # env
    episode_length_s = 10.0
    decimation = 2

    # spaces
    observation_space = 81
    action_space = 28
    state_space = 0
    num_amp_observations = 2
    amp_observation_space = 81

    early_termination = True
    termination_height = 0.5

    motion_file: str = MISSING
    spec_hash: str | None = None
    """INV-09: the PhysicsProxySpec hash of the body, which the motion must carry. None for the
    stock humanoid, whose motion carries none."""
    reference_body = "torso"
    reset_strategy = "random"  # default, random, random-start
    """Strategy to be followed when resetting each environment (humanoid's pose and joint states).

    * default: pose and joint states are set to the initial state of the asset.
    * random: pose and joint states are set by sampling motions at random, uniform times.
    * random-start: pose and joint states are set by sampling motion at the start (time zero).
    """

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 60,
        render_interval=decimation,
        physics=PhysxCfg(
            gpu_found_lost_pairs_capacity=2**23, gpu_total_aggregate_pairs_capacity=2**23
        ),
    )

    # scene
    scene: AmpSceneCfg = AmpSceneCfg(num_envs=4096, env_spacing=10.0, replicate_physics=True)


@configclass
class StockBodyDanceEnvCfg(AmpEnvCfg):
    """The stock dance clip on the stock body, effort unlimited as the stock humanoid's is."""

    motion_file = STOCK_DANCE_CLIP


@configclass
class StockBodyGearLimitsDanceEnvCfg(StockBodyDanceEnvCfg):
    """As StockBodyDanceEnvCfg, with each joint's effort limited to its published motor gear."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot = with_gear_limits(self.scene.robot)
