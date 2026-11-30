"""The Blowup recorder of the tracking task (sim/blowup_recorder.py). Requirement (user,
2026-11-30): keep the last steps of state and actions per env, and dump them when a Blowup ends an
env, with what a deterministic replay of that env needs.

Offline, no Isaac Sim. torch comes with the sim dependency group here, and CI installs CPU torch.
"""

from pathlib import Path

import numpy as np
import torch

from rig2sim.sim.blowup_recorder import (
    RESET_FIELDS,
    STATE_FIELDS,
    BlowupDump,
    BlowupRecorder,
    BodyState,
    read_dump,
    write_dump,
)

ENVS = 3
DOFS = 4


def state(value: float) -> BodyState:
    """Every number of every env equal to `value` plus the env's index / 10."""
    offset = torch.arange(ENVS, dtype=torch.float32).unsqueeze(-1) / 10

    def rows(width: int) -> torch.Tensor:
        return value + offset.expand(ENVS, width)

    return BodyState(rows(7), rows(6), rows(DOFS), rows(DOFS))


def run(recorder: BlowupRecorder, steps: int, reset_at: dict[int, list[int]]) -> None:
    """Steps 1..`steps` as DirectRLEnv.step runs them: actions, physics, resets, a push."""
    recorder.reset_written(torch.arange(ENVS), state(-1.0))
    for step in range(1, steps + 1):
        recorder.begin_step(torch.full((ENVS, DOFS), float(step)))
        recorder.after_physics(
            state(float(step)),
            clip_time_s=torch.full((ENVS,), step / 30),
            episode_step=torch.full((ENVS,), step),
            fastest_link_m_s=torch.full((ENVS,), 2.0 * step),
        )
        if step in reset_at:
            ids = torch.tensor(reset_at[step])
            recorder.reset_written(ids, BodyState(*(value[ids] for value in state(100.0 + step))))
        if step % 2 == 0:
            recorder.pushed(torch.tensor([1]), torch.tensor([[0.3, -0.4]]))


def test_an_env_keeps_its_last_entries_oldest_first() -> None:
    recorder = BlowupRecorder(ENVS, DOFS, steps=4)
    run(recorder, steps=10, reset_at={})

    found = recorder.history(2)

    assert found["actions"][:, 0].tolist() == [7.0, 8.0, 9.0, 10.0]
    assert found["episode_step"].tolist() == [7, 8, 9, 10]
    np.testing.assert_allclose(found["joint_positions"][:, 0], [7.2, 8.2, 9.2, 10.2], rtol=1e-6)
    np.testing.assert_allclose(found["fastest_link_m_s"], [14.0, 16.0, 18.0, 20.0])
    assert set(found) == {*STATE_FIELDS, *RESET_FIELDS} | {
        "actions",
        "push_m_s",
        "clip_time_s",
        "fastest_link_m_s",
        "episode_step",
        "reset",
    }


def test_before_the_ring_fills_only_the_entries_so_far_come_back() -> None:
    recorder = BlowupRecorder(ENVS, DOFS, steps=8)
    run(recorder, steps=2, reset_at={})

    found = recorder.history(0)

    # The reset before the first step, with no action, then the two steps.
    assert found["reset"].tolist() == [True, False, False]
    assert found["actions"][:, 0].tolist() == [0.0, 1.0, 2.0]
    np.testing.assert_allclose(found["reset_joint_positions"][0], [-1.0] * DOFS)


def test_a_reset_and_a_push_land_in_the_step_they_came_after_and_only_in_their_envs() -> None:
    recorder = BlowupRecorder(ENVS, DOFS, steps=4)
    run(recorder, steps=6, reset_at={5: [0, 2]})

    for env in range(ENVS):
        found = recorder.history(env)
        assert found["actions"][:, 0].tolist() == [3.0, 4.0, 5.0, 6.0]
        assert found["reset"].tolist() == [False, False, env != 1, False]
        if env != 1:
            np.testing.assert_allclose(found["reset_root_pose"][2], [105.0 + env / 10] * 7)
            # The state before the reset is kept beside what the reset wrote.
            np.testing.assert_allclose(found["root_pose"][2], [5.0 + env / 10] * 7, rtol=1e-6)
        pushed = [
            [0.3, -0.4] if env == 1 and step % 2 == 0 else [0.0, 0.0] for step in (3, 4, 5, 6)
        ]
        np.testing.assert_allclose(found["push_m_s"], pushed)


def test_a_dump_reads_back_as_written(tmp_path: Path) -> None:
    recorder = BlowupRecorder(ENVS, DOFS, steps=4)
    run(recorder, steps=5, reset_at={4: [1]})
    dump = BlowupDump(
        history=recorder.history(1),
        masses_kg=np.array([1.0, 2.0]),
        inertias=np.ones((2, 9)),
        materials=np.full((2, 3), 0.5),
        env=1,
        num_envs=ENVS,
        env_origin=np.array([10.0, -20.0, 0.0]),
        seed=42,
        spec_hash="ab" * 32,
        step=5,
        joint_names=["a", "b", "c", "d"],
        body_names=["torso", "foot"],
        physics_dt_s=1 / 60,
        decimation=2,
    )
    path = tmp_path / "blowups" / "step0000005-env00001.npz"

    write_dump(path, dump)
    back = read_dump(path)

    assert set(back.history) == set(dump.history)
    for key, values in dump.history.items():
        np.testing.assert_array_equal(back.history[key], values)
    for name in BlowupDump._fields:
        if name != "history":
            np.testing.assert_array_equal(getattr(back, name), getattr(dump, name))
