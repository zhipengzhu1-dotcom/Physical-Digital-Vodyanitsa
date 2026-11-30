"""The SmokeTest's verdicts (CONTRACT.md M2 and M3.5), apart from the test itself in
core/smoke.py and sim/smoke.py. The SmokeTest process never imports this module (import-linter),
so editing it leaves the SmokeTest code hash, and every baseline keyed on it, as it was.

- Absolute limits: no Blowup, room in the contact buffer, the phase's speed cap, no pass-through,
  and Drop's settled speed. ZeroGHold has its own.
- Regression gate, Drop and RandomAction (user, 2026-11-30, decision 2 and answers 1 and 2): her
  Penetration, as a share of the thinner Collider's thickness, and her largest limit overshoot stay
  under her own baseline's worst plus a tolerance, the larger of SMOKE_BASELINE_SPREAD_FACTOR times
  its spread and the metric's floor. Baselines are kept in perf/smoke-baseline.jsonl, keyed on her
  PhysicsProxySpec hash and the SmokeTest code hash.
- The stock body's results on the same tests, kept in perf/stock-smoke.jsonl, are reported beside
  hers and never judged.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal, NamedTuple, Self

from pydantic import (
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    model_validator,
)

from rig2sim.core.perf import RecordedStack
from rig2sim.core.smoke import MEASURED_PHASES, Phase, SmokePhaseResult
from rig2sim.core.stack import Frozen
from rig2sim.core.thresholds import (
    DROP_MAX_LINK_SPEED_M_S,
    DROP_MAX_SETTLED_LINK_SPEED_M_S,
    RANDOM_ACTION_MAX_LINK_SPEED_M_S,
    SMOKE_BASELINE_OVERSHOOT_FLOOR_RAD,
    SMOKE_BASELINE_PENETRATION_FLOOR,
    SMOKE_BASELINE_SEEDS,
    SMOKE_BASELINE_SPREAD_FACTOR,
    ZERO_G_MAX_JOINT_DRIFT_RAD,
    ZERO_G_MAX_LINK_SPEED_M_S,
)

REGRESSION_PHASES: Final[tuple[Phase, ...]] = ("Drop", "RandomAction")
"""The phases held to the PhysicsProxy's regression baseline."""
BASELINE_COMMAND: Final = "uv run verify sim --baseline REASON"


class SmokeSettings(Frozen):
    """What a SmokeTest phase ran, the seed left out."""

    phase: Phase
    envs: PositiveInt
    steps: PositiveInt
    dt_s: PositiveFloat
    solver_position_iterations: PositiveInt
    contact_offsets_m: tuple[float, float]

    def matches(self, other: "SmokeSettings") -> bool:
        """The same settings. Contact offsets come back from PhysX in float32."""
        return (
            (self.phase, self.envs, self.steps, self.solver_position_iterations)
            == (other.phase, other.envs, other.steps, other.solver_position_iterations)
            and math.isclose(self.dt_s, other.dt_s, rel_tol=1e-9)
            and all(
                math.isclose(x, y, rel_tol=1e-6)
                for x, y in zip(self.contact_offsets_m, other.contact_offsets_m, strict=True)
            )
        )


def settings_of(result: SmokePhaseResult) -> SmokeSettings:
    return SmokeSettings.model_validate(result.model_dump(include=set(SmokeSettings.model_fields)))


def same_test(a: SmokePhaseResult, b: SmokePhaseResult) -> bool:
    """The same seed and settings."""
    return a.seed == b.seed and settings_of(a).matches(settings_of(b))


class BaselineSeed(Frozen):
    """One seed of a phase baseline: the gated values only."""

    seed: int
    max_thickness_share: NonNegativeFloat
    max_limit_overshoot_rad: NonNegativeFloat


@dataclass(frozen=True)
class GatedMetric:
    """A value the regression gate holds to the baseline. Lower is better."""

    name: str
    field: Literal["max_thickness_share", "max_limit_overshoot_rad"]
    """Its field in SmokePhaseResult and BaselineSeed."""
    unit: str
    scale: float
    """From the field's unit to `unit`."""
    floor: float
    """The smallest tolerance, in the field's unit."""

    def of(self, measured: SmokePhaseResult | BaselineSeed) -> float:
        return float(getattr(measured, self.field))

    def show(self, value: float) -> str:
        return f"{value * self.scale:.4g} {self.unit}"


GATED_METRICS: Final = (
    GatedMetric(
        "Penetration",
        "max_thickness_share",
        "of a thickness",
        1.0,
        SMOKE_BASELINE_PENETRATION_FLOOR,
    ),
    GatedMetric(
        "limit overshoot",
        "max_limit_overshoot_rad",
        "deg",
        180 / math.pi,
        SMOKE_BASELINE_OVERSHOOT_FLOOR_RAD,
    ),
)


class MetricLimit(NamedTuple):
    worst: float
    """The largest value over the baseline's seeds."""
    spread: float
    """The largest minus the smallest."""
    tolerance: float
    """The larger of SMOKE_BASELINE_SPREAD_FACTOR * spread and the metric's floor."""
    limit: float
    """worst + tolerance. A run over it fails."""


class PhaseBaseline(Frozen):
    """One regression-gated phase of a baseline: its settings and each seed's gated values. The
    limits are derived on load, never stored."""

    settings: SmokeSettings
    seeds: tuple[BaselineSeed, ...]

    @model_validator(mode="after")
    def _enough_seeds(self) -> Self:
        numbers = [seed.seed for seed in self.seeds]
        if len(set(numbers)) != len(numbers):
            raise ValueError(f"{self.settings.phase} baseline: seeds {numbers} repeat")
        if len(numbers) < SMOKE_BASELINE_SEEDS:
            raise ValueError(
                f"{self.settings.phase} baseline: {len(numbers)} seeds, "
                f"and a regression baseline needs at least {SMOKE_BASELINE_SEEDS}"
            )
        return self

    def limit(self, metric: GatedMetric) -> MetricLimit:
        values = [metric.of(seed) for seed in self.seeds]
        worst, spread = max(values), max(values) - min(values)
        tolerance = max(SMOKE_BASELINE_SPREAD_FACTOR * spread, metric.floor)
        return MetricLimit(worst, spread, tolerance, worst + tolerance)


Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class SmokeBaseline(Frozen):
    """One line of perf/smoke-baseline.jsonl: the PhysicsProxy's own Drop and RandomAction results
    over at least SMOKE_BASELINE_SEEDS seeds, for one PhysicsProxySpec and one SmokeTest code, at
    one StackPin. The file is append-only, and a later baseline supersedes an earlier one.

    It holds seeds and gated values only, no Link names or geometry: perf/ is tracked, and C2
    keeps derived geometry out of git."""

    spec_hash: str
    code_hash: str
    stack: RecordedStack
    reason: Reason
    """Why the baseline was built, as `verify sim --baseline REASON` gave it."""
    phases: tuple[PhaseBaseline, ...]

    @model_validator(mode="after")
    def _every_gated_phase_once(self) -> Self:
        phases = sorted(phase.settings.phase for phase in self.phases)
        if phases != sorted(REGRESSION_PHASES):
            raise ValueError(
                f"a regression baseline holds {', '.join(REGRESSION_PHASES)} once each, "
                f"not {', '.join(phases) or 'nothing'}"
            )
        return self

    @classmethod
    def of(
        cls, results: Sequence[SmokePhaseResult], stack: RecordedStack, reason: str
    ) -> "SmokeBaseline":
        """The baseline the regression-gated results of several seeds make. They must share one
        PhysicsProxySpec hash, one SmokeTest code hash, and per phase one set of settings."""
        gated = [result for result in results if result.phase in REGRESSION_PHASES]
        spec_hashes = {result.spec_hash for result in gated}
        code_hashes = {result.code_hash for result in gated}
        if len(spec_hashes) != 1 or None in spec_hashes:
            raise ValueError(
                f"a regression baseline is built from one PhysicsProxySpec, not {spec_hashes}"
            )
        if len(code_hashes) != 1:
            raise ValueError(
                f"a regression baseline is built from one SmokeTest code, not {code_hashes}"
            )
        phases: list[PhaseBaseline] = []
        for phase in REGRESSION_PHASES:
            of_phase = [result for result in gated if result.phase == phase]
            if not of_phase:
                raise ValueError(f"a regression baseline needs {phase} results")
            settings = settings_of(of_phase[0])
            if not all(settings.matches(settings_of(result)) for result in of_phase):
                raise ValueError(f"the {phase} results did not all run the same settings")
            seeds = tuple(
                BaselineSeed.model_validate(
                    {"seed": result.seed}
                    | {metric.field: metric.of(result) for metric in GATED_METRICS}
                )
                for result in of_phase
            )
            phases.append(PhaseBaseline(settings=settings, seeds=seeds))
        return cls(
            spec_hash=str(gated[0].spec_hash),
            code_hash=gated[0].code_hash,
            stack=stack,
            reason=reason,
            phases=tuple(phases),
        )


def find_baseline(
    baselines: Sequence[SmokeBaseline], stack: RecordedStack, result: SmokePhaseResult
) -> PhaseBaseline | None:
    """The phase baseline `result` is held to: from the last baseline for its PhysicsProxySpec
    hash and SmokeTest code hash, at a StackPin that simulates like `stack`, with a phase that ran
    the same settings. None when there is none."""
    settings = settings_of(result)
    for baseline in reversed(baselines):
        if (baseline.spec_hash, baseline.code_hash) != (result.spec_hash, result.code_hash):
            continue
        if not baseline.stack.trains_like(stack):
            continue
        for phase in baseline.phases:
            if phase.settings.matches(settings):
                return phase
    return None


class StockSmokeRecord(Frozen):
    """The stock body's result on one SmokeTest phase and seed, reported beside the
    PhysicsProxy's and never judged. Kept in perf/stock-smoke.jsonl, keyed on the StackPin, the
    stock spec hash and the SmokeTest code hash its result carries, so a changed stock body or
    SmokeTest is measured again."""

    stack: RecordedStack
    stock_spec_hash: str
    """The stock body as Isaac Lab loads it: `ArticulationDescription.description_hash`."""
    result: SmokePhaseResult


def stock_result(
    records: Sequence[StockSmokeRecord],
    stack: RecordedStack,
    stock_spec_hash: str,
    result: SmokePhaseResult,
) -> SmokePhaseResult | None:
    """The stock body's result on the test `result` ran, by the same SmokeTest code, at a
    StackPin that simulates like `stack`, or None when it has not been measured."""
    for record in reversed(records):
        if (
            record.stack.trains_like(stack)
            and record.stock_spec_hash == stock_spec_hash
            and record.result.code_hash == result.code_hash
            and same_test(record.result, result)
        ):
            return record.result
    return None


def load_stock_records(path: Path) -> list[StockSmokeRecord]:
    return [StockSmokeRecord.model_validate_json(line) for line in _lines(path)]


def load_baselines(path: Path) -> list[SmokeBaseline]:
    return [SmokeBaseline.model_validate_json(line) for line in _lines(path)]


def append_record(path: Path, record: StockSmokeRecord | SmokeBaseline) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(record.model_dump_json() + "\n")


def _lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge(result: SmokePhaseResult, baseline: PhaseBaseline | None = None) -> list[str]:
    """The failures of a judged phase: the absolute limits, then for Drop and RandomAction the
    regression gate against `baseline`, what `find_baseline` gives for it. A measured phase has
    none."""
    failures = absolute_failures(result)
    if result.phase in REGRESSION_PHASES:
        failures += _regression_failures(result, baseline)
    return failures


def absolute_failures(result: SmokePhaseResult) -> list[str]:
    """Every failure but the regression gate's."""
    if result.phase in MEASURED_PHASES:
        return []
    failures: list[str] = []
    if result.non_finite:
        failures.append("Blowup: a non-finite state")
    if result.max_contacts_per_step >= result.contact_capacity:
        failures.append(
            f"{result.max_contacts_per_step} contacts in one step fill the buffer of "
            f"{result.contact_capacity}, so Penetration may go unreported"
        )

    def under(what: str, value: float, limit: float, unit: str, scale: float = 1.0) -> None:
        if not value < limit:
            failures.append(
                f"{what} {value * scale:.3g} {unit} is not under {limit * scale:g} {unit}"
            )

    if result.phase == "ZeroGHold":
        under("Link speed", result.max_link_speed_m_s, ZERO_G_MAX_LINK_SPEED_M_S, "m/s")
        under(
            "joint drift",
            result.max_joint_drift_rad,
            ZERO_G_MAX_JOINT_DRIFT_RAD,
            "deg",
            180 / math.pi,
        )
        return failures
    speed_cap = (
        RANDOM_ACTION_MAX_LINK_SPEED_M_S
        if result.phase == "RandomAction"
        else DROP_MAX_LINK_SPEED_M_S
    )
    under("Link speed", result.max_link_speed_m_s, speed_cap, "m/s")
    if result.max_thickness_share > 1 and result.thickness_contact is not None:
        first, second, depth, step = result.thickness_contact
        failures.append(
            f"pass-through: {first} and {second} {depth * 1000:.1f} mm deep at step {step}, "
            f"{result.max_thickness_share:.2f} times the thinner Collider's full thickness"
        )
    if result.phase == "Drop":
        under(
            "settled Link speed",
            result.settled_link_speed_m_s,
            DROP_MAX_SETTLED_LINK_SPEED_M_S,
            "m/s",
        )
    return failures


def _regression_failures(result: SmokePhaseResult, baseline: PhaseBaseline | None) -> list[str]:
    if baseline is None:
        return [
            f"no regression baseline for PhysicsProxySpec {(result.spec_hash or 'none')[:12]} and "
            f"SmokeTest code {result.code_hash[:12]} on this {result.phase} test: build one with "
            f"`{BASELINE_COMMAND}`"
        ]
    if not baseline.settings.matches(settings_of(result)):
        raise ValueError(f"the {baseline.settings.phase} baseline is for another test")
    seeds = ", ".join(str(seed.seed) for seed in baseline.seeds)
    failures: list[str] = []
    for metric in GATED_METRICS:
        worst, spread, _, limit = baseline.limit(metric)
        value = metric.of(result)
        if value > limit:
            failures.append(
                f"{metric.name} {metric.show(value)} is over the baseline limit "
                f"{metric.show(limit)}: worst {metric.show(worst)} plus the larger of "
                f"{SMOKE_BASELINE_SPREAD_FACTOR:g} times the spread {metric.show(spread)} and the "
                f"floor {metric.show(metric.floor)}, seeds {seeds}"
            )
    return failures
