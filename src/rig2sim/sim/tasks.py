"""Register this repo's Gym tasks. Every entry point is a string, so importing this module loads
no simulator code; Isaac Lab imports the config when it builds the task.

Import it before anything resolves a task id: `rig2sim.sim.train`, `evaluate` and
`export_policy` do.
"""

import gymnasium as gym

DRIVEN_HINGES_DANCE = "Rig2sim-Humanoid-AMP-Dance-DrivenHinges-Direct"
"""The stock dance task on the stock humanoid with its knee and elbow drives set (sim/stock.py)."""

_STOCK_AGENTS = "isaaclab_tasks.contrib.humanoid_amp.agents"

if DRIVEN_HINGES_DANCE not in gym.registry:
    gym.register(
        id=DRIVEN_HINGES_DANCE,
        entry_point="isaaclab_tasks.contrib.humanoid_amp.humanoid_amp_env:HumanoidAmpEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "rig2sim.sim.stock:DrivenHingesDanceEnvCfg",
            "default_agent": "skrl",
            "skrl_cfg_entry_point": f"{_STOCK_AGENTS}:skrl_dance_amp_cfg.yaml",
            "skrl_amp_cfg_entry_point": f"{_STOCK_AGENTS}:skrl_dance_amp_cfg.yaml",
        },
    )
