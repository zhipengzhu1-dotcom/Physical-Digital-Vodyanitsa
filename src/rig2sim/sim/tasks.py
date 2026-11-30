"""Register this repo's Gym tasks. Every entry point is a string, so importing this module loads
no simulator code; Isaac Lab imports the config when it builds the task.

Import it before anything resolves a task id: `rig2sim.sim.train`, `evaluate`, `export_policy` and
`stock_body_check` do.
"""

import gymnasium as gym

STOCK_BODY_DANCE = "Rig2sim-AMP-Dance-StockBody"
"""The task this repo owns (sim/amp_env.py) with the stock dance clip on the stock body: its knee
and elbow drives authored, the published gains, effort unlimited (sim/stock_body.py)."""
STOCK_BODY_GEAR_LIMITS_DANCE = "Rig2sim-AMP-Dance-StockBody-GearLimits"
"""As STOCK_BODY_DANCE, with each joint's effort limited to its published motor gear."""

_STOCK_AGENTS = "isaaclab_tasks.contrib.humanoid_amp.agents"

for task_id, config in (
    (STOCK_BODY_DANCE, "StockBodyDanceEnvCfg"),
    (STOCK_BODY_GEAR_LIMITS_DANCE, "StockBodyGearLimitsDanceEnvCfg"),
):
    if task_id not in gym.registry:
        gym.register(
            id=task_id,
            entry_point="rig2sim.sim.amp_env:AmpEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"rig2sim.sim.amp_env_cfg:{config}",
                "default_agent": "skrl",
                "skrl_cfg_entry_point": f"{_STOCK_AGENTS}:skrl_dance_amp_cfg.yaml",
                "skrl_amp_cfg_entry_point": f"{_STOCK_AGENTS}:skrl_dance_amp_cfg.yaml",
            },
        )
