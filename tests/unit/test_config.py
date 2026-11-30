"""The tracked config loads through its schema."""

import tomllib

import pytest
from pydantic import ValidationError

from rig2sim.core.config import Config, load_config
from rig2sim.verify.repo import CONFIG


def test_the_tracked_config_loads() -> None:
    assert load_config(CONFIG).intake.metres_per_mmd_unit == 0.08


def test_the_config_names_the_rigid_body_world_of_the_secondary_motion() -> None:
    with CONFIG.open("rb") as file:
        tracked = tomllib.load(file)
    secondary = load_config(CONFIG).secondary
    assert secondary.model_dump() == tracked["secondary"]
    for missing in ("substeps_per_frame", "solver_iterations"):
        left = {key: value for key, value in tracked["secondary"].items() if key != missing}
        with pytest.raises(ValidationError):
            Config.model_validate(tracked | {"secondary": left})
    with pytest.raises(ValidationError):
        Config.model_validate(tracked | {"secondary": tracked["secondary"] | {missing: 0}})
