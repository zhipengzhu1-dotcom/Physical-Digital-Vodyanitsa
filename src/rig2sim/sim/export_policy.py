"""Export a skrl Policy to an ExportedPolicy and measure how closely it reproduces the Policy.

Runs inside Isaac Lab. It plays the Policy, records the observations and the Policy's mean
actions, traces the same `agent.act` call to ONNX, then runs the ONNX file on the recorded
observations with onnxruntime and writes the largest action difference. It then scales the
Policy's weights and writes the same difference for that mismatched Policy, which has to be
large for the first number to mean anything.

    python -m rig2sim.sim.export_policy --task <gym id> --algorithm AMP \
        --checkpoint <agent.pt> --out <dir>
"""

import argparse
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

from rig2sim.core.export import ExportedPolicySpec
from rig2sim.core.thresholds import EXPORT_MISMATCH_WEIGHT_SCALE

ONNX_NAME = "policy.onnx"
SPEC_NAME = "exported_policy.json"
RECORDING_NAME = "recorded.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a skrl Policy to ONNX and check parity.")
    parser.add_argument("--task", required=True, help="Registered Gym task id.")
    parser.add_argument("--algorithm", required=True, help="skrl algorithm, for example AMP.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="skrl agent checkpoint.")
    parser.add_argument("--out", type=Path, required=True, help="Directory for the export.")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=300, help="Env steps to record.")
    add_launcher_args(parser)
    args = parser.parse_args()

    # Isaac Lab scripts import the simulation stack only after the arguments parse.
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401  (registers the tasks)
    import numpy as np
    import onnxruntime
    import torch
    from isaaclab_rl.skrl import (
        SkrlVecEnvWrapper,
        import_skrl_runner,
        resolve_skrl_agent_cfg_entry_point,
    )
    from isaaclab_tasks.utils import resolve_task_config

    import rig2sim.sim.tasks  # noqa: F401  (registers this repo's tasks)

    env_cfg, agent_cfg = resolve_task_config(
        args.task,
        resolve_skrl_agent_cfg_entry_point(None, args.algorithm),
        play_mode=True,
        overrides=[],
    )
    env_cfg.scene.num_envs = args.num_envs
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

    # launch_simulation ends the process when its block ends, so every file is written inside it.
    with launch_simulation(env_cfg, args):
        env = SkrlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
        agent = import_skrl_runner("torch")(env, agent_cfg).agent
        agent.load(str(args.checkpoint))
        agent.enable_training_mode(False, apply_to_models=True)

        observations, _ = env.reset()
        states = env.state()

        def mean_actions(policy_input: torch.Tensor) -> torch.Tensor:
            return agent.act(policy_input, states, timestep=0, timesteps=0)[1]["mean_actions"]

        recorded_observations: list[np.ndarray] = []
        recorded_actions: list[np.ndarray] = []
        with torch.no_grad():
            for _ in range(args.steps):
                actions = mean_actions(observations)
                recorded_observations.append(observations.cpu().numpy())
                recorded_actions.append(actions.cpu().numpy())
                observations, _, _, _, _ = env.step(actions)
                states = env.state()
        policy_observations = np.concatenate(recorded_observations).astype(np.float32)
        policy_actions = np.concatenate(recorded_actions).astype(np.float32)

        class MeanAction(torch.nn.Module):
            def forward(self, policy_input: torch.Tensor) -> torch.Tensor:
                return mean_actions(policy_input)

        args.out.mkdir(parents=True, exist_ok=True)
        onnx_path = args.out / ONNX_NAME
        # The tracer stores the weights as constants and refuses tensors that require grad.
        agent.policy.requires_grad_(False)
        with torch.no_grad():
            torch.onnx.export(
                MeanAction(),
                (torch.from_numpy(policy_observations[:1]).to(observations.device),),
                str(onnx_path),
                input_names=["observations"],
                output_names=["actions"],
                dynamic_axes={"observations": {0: "batch"}, "actions": {0: "batch"}},
                dynamo=False,
            )

        session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        exported_actions = session.run(["actions"], {"observations": policy_observations})[0]
        np.savez(
            args.out / RECORDING_NAME, observations=policy_observations, actions=policy_actions
        )

        with torch.no_grad():
            for parameter in agent.policy.parameters():
                parameter.mul_(EXPORT_MISMATCH_WEIGHT_SCALE)
            mismatched_actions = np.concatenate(
                [
                    mean_actions(torch.from_numpy(step).to(observations.device)).cpu().numpy()
                    for step in recorded_observations
                ]
            ).astype(np.float32)
        spec = ExportedPolicySpec(
            task_id=args.task,
            checkpoint=str(args.checkpoint),
            observation_size=policy_observations.shape[1],
            action_size=policy_actions.shape[1],
            control_dt_s=float(env.unwrapped.step_dt),
            parity_samples=policy_observations.shape[0],
            max_abs_action_error=float(np.abs(exported_actions - policy_actions).max()),
            mismatched_policy_max_abs_action_error=float(
                np.abs(exported_actions - mismatched_actions).max()
            ),
        )
        (args.out / SPEC_NAME).write_text(spec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"[export_policy] wrote {onnx_path}; {spec.model_dump_json()}")
        env.close()


if __name__ == "__main__":
    main()
