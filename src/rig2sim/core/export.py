"""The file that describes an ExportedPolicy and how closely it reproduces its Policy."""

from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt

from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import EXPORT_ACTION_TOLERANCE, EXPORT_MISMATCH_WEIGHT_SCALE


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
    mismatched_policy_max_abs_action_error: NonNegativeFloat
    """The same difference against a Policy that is not the exported one: the Policy with every
    weight scaled by EXPORT_MISMATCH_WEIGHT_SCALE. The parity check has to fail on it."""


def judge_export(spec: ExportedPolicySpec) -> list[str]:
    """Why an ExportedPolicy is not accepted as its Policy. Empty when it is.

    Parity only means something if a mismatched Policy fails the same comparison.
    """
    failures: list[str] = []
    if spec.max_abs_action_error > EXPORT_ACTION_TOLERANCE:
        failures.append(
            f"ExportedPolicy differs from the Policy by {spec.max_abs_action_error:.2e}, "
            f"over the {EXPORT_ACTION_TOLERANCE:.0e} limit"
        )
    if spec.mismatched_policy_max_abs_action_error <= EXPORT_ACTION_TOLERANCE:
        failures.append(
            f"the parity check is vacuous: a Policy with weights scaled by "
            f"{EXPORT_MISMATCH_WEIGHT_SCALE} differs from the ExportedPolicy by only "
            f"{spec.mismatched_policy_max_abs_action_error:.2e}, "
            f"within the {EXPORT_ACTION_TOLERANCE:.0e} limit"
        )
    return failures
