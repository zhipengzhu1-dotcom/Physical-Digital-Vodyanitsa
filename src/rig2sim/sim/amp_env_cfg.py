# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The config of Isaac Lab's humanoid_amp task (isaaclab_tasks/contrib/humanoid_amp/
humanoid_amp_env_cfg.py at the pinned commit), copied for the task this repo owns (M3.5).

Changed from the stock config: a field holds the PhysicsProxySpec hash the motion must carry (None
for the stock humanoid); the stock body is sim/stock_body.py's, its knee and elbow drives authored
where PhysX reads them, the published gains and gear limits; the ground material takes its Isaac
Lab 3.0 name. ProxyDanceEnvCfg puts the PhysicsProxy and its ReferenceMotion in the stock body's
place, with domain randomisation (CONTRACT.md M4).
"""

from __future__ import annotations

from dataclasses import MISSING
from pathlib import Path

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from isaaclab_tasks.contrib.humanoid_amp import motions

from rig2sim.core.evaluation import PUSH_INTERVAL_S, PUSH_SPEED_M_S
from rig2sim.core.proxy_spec import PhysicsProxySpec
from rig2sim.sim.proxy_asset import proxy_articulation_cfg
from rig2sim.sim.pushes import push_event
from rig2sim.sim.stock_body import STOCK_BODY_CFG

STOCK_DANCE_CLIP = str(Path(motions.__file__).resolve().parent / "humanoid_dance.npz")
"""The stock dance clip. It names no PhysicsProxySpec and drives the stock humanoid only."""
CONTACT_PATCHES = 2**21
"""PhysX's contact patch buffer. The proxy task asks for about 20 patches per env (measured: at
least 327680 at 16384 envs, 655360 at 32768), so PhysX's default of 163840 drops contacts above
8192 envs. This covers about 100000."""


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
    reset_lift_m: float = 0.15
    """How far above the ReferenceMotion's pose a reset places the body. The stock task lifts it
    0.15 m, clear of the ground, and training keeps that. A Rollout sets 0 so that its first frame
    is the ReferenceMotion's, standing on the ground."""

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
            gpu_found_lost_pairs_capacity=2**23,
            gpu_total_aggregate_pairs_capacity=2**23,
            gpu_max_rigid_patch_count=CONTACT_PATCHES,
        ),
    )

    # scene
    scene: AmpSceneCfg = AmpSceneCfg(num_envs=4096, env_spacing=10.0, replicate_physics=True)


@configclass
class StockBodyDanceEnvCfg(AmpEnvCfg):
    """The stock dance clip on the stock body."""

    motion_file = STOCK_DANCE_CLIP


BUILD = Path(__file__).resolve().parents[3] / "build"
PROXY_SPEC = BUILD / "proxy" / "spec.json"
PROXY_USD = BUILD / "proxy" / "proxy.usda"
REFERENCE_MOTION = BUILD / "motion" / "dance.npz"
"""What verify fast and verify sim write: the PhysicsProxySpec, its USD and its ReferenceMotion."""

FRICTION_RANGE = (0.3, 1.2)
"""Static and dynamic friction of every Link's material, drawn once per env. Guessed. PhysX
averages it with the ground's 1.0, so a foot meets the ground at 0.65 to 1.1, about the 0.75 it
meets with the scene's default material of 0.5."""
MASS_SCALE_RANGE = (0.9, 1.1)
"""Each Link's mass is scaled by a draw from this, once per env, inertia with it. Guessed."""


@configclass
class ProxyEventsCfg:
    """Domain randomisation (CONTRACT.md M4): ground friction, Link mass and root pushes."""

    friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": FRICTION_RANGE,
            "dynamic_friction_range": FRICTION_RANGE,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": MASS_SCALE_RANGE,
            "operation": "scale",
        },
    )
    push = EventTerm(
        func=push_event,
        mode="interval",
        interval_range_s=PUSH_INTERVAL_S,
        params={"speed_range_m_s": PUSH_SPEED_M_S},
    )


@configclass
class ProxyDanceEnvCfg(AmpEnvCfg):
    """Her ReferenceMotion on her PhysicsProxy (CONTRACT.md M4, D1: AMP, the user's choice on
    2026-11-30), trained with domain randomisation. Playing, exporting and evaluating run the
    nominal body without it; the evaluator pushes by its own fixed rule (core/evaluation.py)."""

    motion_file = str(REFERENCE_MOTION)
    events: ProxyEventsCfg | None = ProxyEventsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        spec = PhysicsProxySpec.model_validate_json(PROXY_SPEC.read_text(encoding="utf-8"))
        self.spec_hash = spec.spec_hash()
        self.scene.robot = replace(
            proxy_articulation_cfg(PROXY_USD, spec), prim_path="{ENV_REGEX_NS}/Robot"
        )

    def play_mode(self) -> None:
        super().play_mode()
        self.events = None
