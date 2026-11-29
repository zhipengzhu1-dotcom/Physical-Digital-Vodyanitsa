"""The file that describes an ExportedPolicy and how closely it reproduces its Policy."""

from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt

from rig2sim.core.stack import Frozen


class ExportedPolicySpec(Frozen):
    """Written next to the ONNX file by the Isaac Lab interpreter and read back by `verify`."""

    task_id: str
    checkpoint: str
    """The Policy this was exported from."""
    observation_size: PositiveInt
    action_size: PositiveInt
    control_dt_s: PositiveFloat
    parity_samples: PositiveInt
    """How many recorded observations the ONNX file was run on."""
    max_abs_action_error: NonNegativeFloat
    """Largest absolute difference between the ONNX output and the Policy's action on them."""
