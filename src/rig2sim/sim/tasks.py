"""Register this repo's Gym tasks. Every entry point is a string, so importing this module loads
no simulator code; Isaac Lab imports the config when it builds the task.

Import it before anything resolves a task id: `rig2sim.sim.train`, `evaluate`, `export_policy` and
`stock_body_check` do.
"""

import gymnasium as gym

STOCK_BODY_DANCE = "Rig2sim-AMP-Dance-StockBody"
"""The task this repo owns (sim/amp_env.py) with the stock dance clip on the stock body: its knee
and elbow drives authored, the published gains, effort limited to the gears (sim/stock_body.py)."""
PROXY_DANCE = "Rig2sim-AMP-Dance-Proxy"
"""The same task with the PhysicsProxy and its ReferenceMotion in the stock body's place, and
domain randomisation (CONTRACT.md M4)."""

PROXY_TRACKING = "Rig2sim-Tracking-Dance-Proxy"
"""The PhysicsProxy rewarded for agreeing with her ReferenceMotion frame by frame, trained with
PPO (sim/tracking_env.py, CONTRACT.md D1). Body, actuation and domain randomisation as
PROXY_DANCE."""

_STOCK_AMP_AGENT = "isaaclab_tasks.contrib.humanoid_amp.agents:skrl_dance_amp_cfg.yaml"
_AMP = {
    "entry_point": "rig2sim.sim.amp_env:AmpEnv",
    "agents": {
        "skrl_cfg_entry_point": _STOCK_AMP_AGENT,
        "skrl_amp_cfg_entry_point": _STOCK_AMP_AGENT,
    },
}
_TRACKING = {
    "entry_point": "rig2sim.sim.tracking_env:TrackingEnv",
    "agents": {"skrl_cfg_entry_point": "rig2sim.sim.agents:skrl_tracking_ppo_cfg.yaml"},
}

for task_id, config, task in (
    (STOCK_BODY_DANCE, "rig2sim.sim.amp_env_cfg:StockBodyDanceEnvCfg", _AMP),
    (PROXY_DANCE, "rig2sim.sim.amp_env_cfg:ProxyDanceEnvCfg", _AMP),
    (PROXY_TRACKING, "rig2sim.sim.tracking_env_cfg:ProxyTrackingEnvCfg", _TRACKING),
):
    if task_id not in gym.registry:
        gym.register(
            id=task_id,
            entry_point=task["entry_point"],
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": config, "default_agent": "skrl", **task["agents"]},
        )
