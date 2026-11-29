"""Train through Isaac Lab's own entry point, and log the AMP style reward as well.

skrl's AMP computes the style reward from its discriminator in every update, but logs only the
losses (skrl 2.1.2, agents/torch/amp/amp.py, AMP.update). skrl's runner imports the AMP class
from skrl.agents.torch.amp when it builds the agent, so this module puts a subclass under that
name, one that also logs the mean style reward of each update. It then runs `isaaclab train`
with the arguments it was given:

    python -m rig2sim.sim.train --rl_library skrl --task <gym id> --algorithm AMP ...
"""

import sys

import skrl.agents.torch.amp as skrl_amp
import torch
from isaaclab_rl.entrypoints import run_train_cli
from skrl.agents.torch.amp import AMP

import rig2sim.sim.tasks  # noqa: F401  (registers this repo's tasks)

STYLE_REWARD_TAG = "Reward / Style reward (mean)"


class StyleRewardAMP(AMP):
    def update(self, *, timestep: int, timesteps: int) -> None:
        amp_observations = self.memory.get_tensor_by_name("amp_observations")
        with torch.no_grad():
            logits, _ = self.discriminator.act(
                {"observations": self._amp_observation_preprocessor(amp_observations)},
                role="discriminator",
            )
            # The expression AMP.update turns the same logits into the style reward with.
            style_reward = -torch.log(
                torch.maximum(
                    1 - 1 / (1 + torch.exp(-logits)), torch.tensor(1e-4, device=self.device)
                )
            )
        self.track_data(STYLE_REWARD_TAG, style_reward.mean().item())
        super().update(timestep=timestep, timesteps=timesteps)


def main() -> None:
    skrl_amp.AMP = StyleRewardAMP
    sys.exit(run_train_cli(sys.argv[1:]))


if __name__ == "__main__":
    main()
