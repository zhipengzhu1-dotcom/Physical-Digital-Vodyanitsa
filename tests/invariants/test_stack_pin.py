"""The NVIDIA driver pin is the driver the last passing `verify train` ran on."""

from rig2sim.core.perf import load_history
from rig2sim.core.stack import load_stack_pin
from rig2sim.verify.repo import PERF_HISTORY, STACK_TOML


def test_driver_pin_is_the_driver_of_the_last_passing_train_run() -> None:
    passing = [record for record in load_history(PERF_HISTORY) if not record.failures]
    assert passing, "perf/history.jsonl holds no passing run"
    # `verify train` refuses to run when the host driver differs from the pin, so the pin a
    # record carries is the driver it ran on.
    assert passing[-1].stack.nvidia_driver == load_stack_pin(STACK_TOML).nvidia_driver
