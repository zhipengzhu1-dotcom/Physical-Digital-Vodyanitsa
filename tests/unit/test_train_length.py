"""verify train --full: the stock task's full run in env-steps, at any env count that divides it."""

import pytest

from rig2sim.verify.train import full_run_iterations


def test_the_full_run_at_4096_envs_is_the_stock_agent_configs_80000_timesteps() -> None:
    assert full_run_iterations(4096) * 16 == 80_000


def test_twice_the_envs_train_half_the_iterations() -> None:
    assert full_run_iterations(8192) == 2500
    assert full_run_iterations(16384) == 1250


def test_an_env_count_that_does_not_divide_the_env_steps_is_refused() -> None:
    with pytest.raises(ValueError, match="3000 envs"):
        full_run_iterations(3000)
