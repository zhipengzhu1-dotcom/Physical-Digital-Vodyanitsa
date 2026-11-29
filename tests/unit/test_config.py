"""The tracked config loads through its schema."""

from rig2sim.core.config import load_config
from rig2sim.verify.repo import CONFIG


def test_the_tracked_config_loads() -> None:
    assert load_config(CONFIG).intake.metres_per_mmd_unit == 0.08
