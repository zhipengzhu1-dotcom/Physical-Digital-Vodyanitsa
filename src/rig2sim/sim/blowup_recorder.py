"""Keep the last control steps of every env of the tracking task, so that a Blowup can be replayed
(sim/blowup_replay.py). It imports torch and numpy alone, so tests check it without Isaac Sim;
sim/tracking_env.py feeds it.

One entry per control step, in the order DirectRLEnv.step runs them: the action, the state PhysX
reached after the step's physics, what a reset then wrote, and the push added after it. The state
the next step starts from is therefore the entry's state, replaced by the reset's where there was
one, with the push added to the root velocity. Positions are in the world, not relative to the
env's origin, so that a replay rounds them as the run did. Rotations are XYZW.
"""

from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import torch

RECORD_STEPS: Final = 8
"""Entries kept per env. Both Blowups the first probe caught came on the first step after a reset
(build/checks/d1-tracking/blowup-probe-2.log). A replay needs that step, the reset before it and
the steps of the episode the reset ended, so that it can rebuild PhysX's contacts there before
the reset: 8 control steps are 16 physics steps, 0.27 s. Chosen, not measured."""


class BodyState(NamedTuple):
    """The articulation's state in the form PhysX takes it, one row per env."""

    root_pose: torch.Tensor
    """Envs x 7: the root Link's position in the world and its orientation, XYZW."""
    root_velocity: torch.Tensor
    """Envs x 6: the root's centre-of-mass linear and angular velocity."""
    joint_positions: torch.Tensor
    joint_velocities: torch.Tensor


STATE_FIELDS: Final = BodyState._fields
RESET_FIELDS: Final = tuple(f"reset_{name}" for name in STATE_FIELDS)


class BlowupRecorder:
    """A ring buffer of the last `steps` entries of every env."""

    def __init__(
        self, num_envs: int, dofs: int, steps: int = RECORD_STEPS, device: str = "cpu"
    ) -> None:
        def floats(*shape: int) -> torch.Tensor:
            return torch.zeros(steps, num_envs, *shape, device=device)

        self.steps = steps
        self.slot = 0
        self.entries = 0
        widths = {"root_pose": 7, "root_velocity": 6, "joint_positions": dofs}
        widths["joint_velocities"] = dofs
        self.state = {name: floats(widths[name]) for name in STATE_FIELDS}
        self.reset_state = {name: floats(widths[name]) for name in STATE_FIELDS}
        self.actions = floats(dofs)
        self.push_m_s = floats(2)
        self.clip_time_s = floats()
        self.fastest_link_m_s = floats()
        self.episode_step = torch.zeros(steps, num_envs, dtype=torch.int32, device=device)
        self.reset = torch.zeros(steps, num_envs, dtype=torch.bool, device=device)

    def begin_step(self, actions: torch.Tensor) -> None:
        """A control step starts with these actions, one row per env."""
        self.slot = (self.slot + 1) % self.steps
        self.entries = min(self.entries + 1, self.steps)
        self.actions[self.slot] = actions
        self.reset[self.slot] = False
        self.push_m_s[self.slot] = 0.0

    def after_physics(
        self,
        state: BodyState,
        clip_time_s: torch.Tensor,
        episode_step: torch.Tensor,
        fastest_link_m_s: torch.Tensor,
    ) -> None:
        """The state the step's physics reached, before any reset."""
        for name, value in zip(STATE_FIELDS, state, strict=True):
            self.state[name][self.slot] = value
        self.clip_time_s[self.slot] = clip_time_s
        self.episode_step[self.slot] = episode_step.to(torch.int32)
        self.fastest_link_m_s[self.slot] = fastest_link_m_s

    def reset_written(self, env_ids: torch.Tensor, state: BodyState) -> None:
        """What a reset wrote into these envs. A reset before the first step is an entry of its
        own, with no action and no state of its own."""
        if self.entries == 0:
            self.entries = 1
        for name, value in zip(STATE_FIELDS, state, strict=True):
            self.reset_state[name][self.slot, env_ids] = value
        self.reset[self.slot, env_ids] = True

    def pushed(self, env_ids: torch.Tensor, added_m_s: torch.Tensor) -> None:
        """The horizontal velocity a push added to these envs' root after the step."""
        self.push_m_s[self.slot, env_ids] = added_m_s

    def history(self, env: int) -> dict[str, np.ndarray]:
        """One env's entries, oldest first, as arrays with one row per entry."""
        order = [(self.slot - back) % self.steps for back in reversed(range(self.entries))]
        index = torch.tensor(order, device=self.actions.device)

        def rows(values: torch.Tensor) -> np.ndarray:
            return values[index, env].cpu().numpy()

        found = {name: rows(self.state[name]) for name in STATE_FIELDS}
        found |= {
            reset: rows(self.reset_state[name])
            for reset, name in zip(RESET_FIELDS, STATE_FIELDS, strict=True)
        }
        found |= {
            "actions": rows(self.actions),
            "push_m_s": rows(self.push_m_s),
            "clip_time_s": rows(self.clip_time_s),
            "fastest_link_m_s": rows(self.fastest_link_m_s),
            "episode_step": rows(self.episode_step),
            "reset": rows(self.reset),
        }
        return found


class BlowupDump(NamedTuple):
    """What a replay of one env needs: its entries and how its body and scene were set up."""

    history: dict[str, np.ndarray]
    masses_kg: np.ndarray
    """Per Link, as the domain randomisation scaled them."""
    inertias: np.ndarray
    """Links x 9, scaled with the masses."""
    materials: np.ndarray
    """Shapes x 3: static and dynamic friction and restitution, as the randomisation drew them."""
    env: int
    num_envs: int
    env_origin: np.ndarray
    seed: int
    spec_hash: str
    step: int
    """The run's control step the Blowup came on."""
    joint_names: list[str]
    body_names: list[str]
    physics_dt_s: float
    decimation: int


def write_dump(path: Path, dump: BlowupDump) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {name: getattr(dump, name) for name in BlowupDump._fields if name != "history"}
    np.savez(path, **dump.history, **{f"meta_{key}": value for key, value in meta.items()})


def read_dump(path: Path) -> BlowupDump:
    with np.load(path) as stored:
        history = {key: stored[key] for key in stored.files if not key.startswith("meta_")}
        meta = {key[5:]: stored[key] for key in stored.files if key.startswith("meta_")}
    return BlowupDump(
        history=history,
        masses_kg=meta["masses_kg"],
        inertias=meta["inertias"],
        materials=meta["materials"],
        env=int(meta["env"]),
        num_envs=int(meta["num_envs"]),
        env_origin=meta["env_origin"],
        seed=int(meta["seed"]),
        spec_hash=str(meta["spec_hash"]),
        step=int(meta["step"]),
        joint_names=[str(name) for name in meta["joint_names"]],
        body_names=[str(name) for name in meta["body_names"]],
        physics_dt_s=float(meta["physics_dt_s"]),
        decimation=int(meta["decimation"]),
    )
