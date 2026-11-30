"""`verify sim`: the SmokeTest of the PhysicsProxy (INV-06), after its USD round-trip, the sim
regression tests, and the comparison with the stock humanoid. GPU.

Each Isaac Lab step runs in its own process: writing the USD, describing what Isaac Lab loads
for the PhysicsProxy and for the stock body, and one process per SmokeTest phase and seed, since
the phases differ in gravity. core/smoke_gate.py judges the phases: absolute limits, then Drop and
RandomAction against her regression baseline in perf/smoke-baseline.jsonl. The stock body's
results on the same tests come from perf/stock-smoke.jsonl, or are measured now and kept there,
and are shown beside hers, never judged.

`--baseline REASON` runs seeds 1 to SMOKE_BASELINE_SEEDS and appends a baseline built from them
when every seed passes everything but the regression gate. Every seed is then judged as usual.

The regression tests fail the tier when any of them skips, or when a file under tests/regressions
runs no test that passes, so a replay such as the shoulder spin cannot drop out unseen.
"""

import math
import sys
import xml.etree.ElementTree as ElementTree
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from rig2sim.core.comparison import proportions, render_comparison
from rig2sim.core.description import ArticulationDescription, round_trip_differences
from rig2sim.core.kinematics_check import KinematicsResult, judge_kinematics
from rig2sim.core.perf import RecordedStack
from rig2sim.core.smoke import MEASURED_PHASES, PHASES, SmokePhaseResult
from rig2sim.core.smoke_gate import (
    GATED_METRICS,
    REGRESSION_PHASES,
    GatedMetric,
    PhaseBaseline,
    SmokeBaseline,
    StockSmokeRecord,
    absolute_failures,
    append_record,
    find_baseline,
    judge,
    load_baselines,
    load_stock_records,
    same_test,
    stock_result,
)
from rig2sim.core.thresholds import SMOKE_BASELINE_SEEDS, SMOKE_BASELINE_SPREAD_FACTOR
from rig2sim.verify.host import check_stack_pin
from rig2sim.verify.process import run_logged
from rig2sim.verify.proxy import PROXY_DIR, SPEC_FILE, build_spec
from rig2sim.verify.repo import (
    BUILD_DIR,
    REPO_ROOT,
    SMOKE_BASELINE,
    STOCK_SMOKE,
    environment_script,
)
from rig2sim.verify.simulator import sim_environment, sync_sim_group

USD_FILE = PROXY_DIR / "proxy.usda"
BASELINE_SEEDS: Final = tuple(range(1, SMOKE_BASELINE_SEEDS + 1))
REGRESSION_TESTS: Final = "tests/regressions"


def run_sim(*, seed: int, baseline_reason: str | None) -> int:
    seeds = (seed,) if baseline_reason is None else BASELINE_SEEDS
    environment = sim_environment()
    if environment is None or not sync_sim_group():
        return 1
    pin, _, drift = check_stack_pin(gpu_required=True)
    for line in drift:
        print(f"StackPin drift: {line}")
    if drift:
        return 1
    stack = RecordedStack.of(pin)
    spec = build_spec()
    if spec is None:
        return 1
    run_dir = BUILD_DIR / "sim" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True)
    print(f"logs in {run_dir}", flush=True)

    def run(module: str, name: str, *arguments: str) -> bool:
        return run_logged(
            [sys.executable, "-m", module, *arguments],
            cwd=run_dir,
            environment=environment,
            log=run_dir / f"{name}.log",
        )

    files = ("--usd", str(USD_FILE), "--spec", str(SPEC_FILE))
    if not run("rig2sim.sim.proxy_usd", "usd", "--spec", str(SPEC_FILE), "--out", str(USD_FILE)):
        return 1
    descriptions: dict[str, ArticulationDescription] = {}
    for name, arguments in (("proxy", files), ("stock", ("--stock",))):
        out = run_dir / f"{name}.json"
        if not run("rig2sim.sim.describe", f"describe-{name}", *arguments, "--out", str(out)):
            return 1
        descriptions[name] = ArticulationDescription.model_validate_json(_read(out))
    stock_spec_hash = descriptions["stock"].description_hash()
    differences = round_trip_differences(spec, descriptions["proxy"])
    kinematics_file = run_dir / "fk.json"
    if not run("rig2sim.sim.fk_check", "fk", *files, "--out", str(kinematics_file)):
        return 1
    kinematics = KinematicsResult.model_validate_json(_read(kinematics_file))
    kinematics_failures = judge_kinematics(kinematics)
    results: list[SmokePhaseResult] = []
    for each in seeds:
        for phase in PHASES + MEASURED_PHASES:
            out = run_dir / f"{phase}-seed{each}.json"
            arguments = ("--phase", phase, "--seed", str(each), "--out", str(out))
            if not run("rig2sim.sim.smoke", f"{phase}-seed{each}", *files, *arguments):
                return 1
            results.append(SmokePhaseResult.model_validate_json(_read(out)))
    gated = [result for result in results if result.phase in REGRESSION_PHASES]

    stock: dict[tuple[int, str], SmokePhaseResult] = {}
    for result in gated:
        found = stock_result(load_stock_records(STOCK_SMOKE), stack, stock_spec_hash, result)
        if found is None:
            name = f"stock-{result.phase}-seed{result.seed}"
            out = run_dir / f"{name}.json"
            if not run(
                "rig2sim.sim.smoke",
                name,
                *("--stock", "body", "--phase", result.phase, "--seed", str(result.seed)),
                *("--position-iterations", str(spec.solver_position_iterations)),
                *("--contact-offset", str(spec.contact_offset_m)),
                *("--out", str(out)),
            ):
                return 1
            found = SmokePhaseResult.model_validate_json(_read(out))
            if not same_test(found, result) or found.code_hash != result.code_hash:
                print(f"FAIL: the stock body's {result.phase} did not run the same test")
                return 1
            append_record(
                STOCK_SMOKE,
                StockSmokeRecord(stack=stack, stock_spec_hash=stock_spec_hash, result=found),
            )
            print(f"measured the stock body's {name}; kept in {STOCK_SMOKE}")
        stock[(result.seed, result.phase)] = found

    baseline_lines: list[str] = []
    if baseline_reason is not None:
        blocking = [
            *(["the USD round trip"] if differences else []),
            *(["forward kinematics"] if kinematics_failures else []),
            *(
                f"{result.phase}, seed {result.seed}"
                for result in results
                if absolute_failures(result)
            ),
        ]
        if blocking:
            baseline_lines.append(f"- No baseline appended: {', '.join(blocking)} failed.")
        else:
            append_record(SMOKE_BASELINE, SmokeBaseline.of(gated, stack, baseline_reason))
            baseline_lines.append(
                f"- Appended a baseline from seeds {_seeds(seeds)} to "
                f"{SMOKE_BASELINE.relative_to(REPO_ROOT).as_posix()}: {baseline_reason}"
            )
    baselines = load_baselines(SMOKE_BASELINE)
    found_baselines = {
        (result.seed, result.phase): find_baseline(baselines, stack, result) for result in gated
    }
    failures = {
        (result.seed, result.phase): judge(result, found_baselines.get((result.seed, result.phase)))
        for result in results
    }
    junit = run_dir / "regressions.xml"
    regressions_ran = run_logged(
        [str(environment_script("pytest")), REGRESSION_TESTS, f"--junitxml={junit}"],
        cwd=REPO_ROOT,
        environment=environment,
        log=run_dir / "regressions.log",
    )
    regression_gaps = regression_gaps_in(junit, REPO_ROOT / REGRESSION_TESTS)
    regressions_passed = regressions_ran and not regression_gaps

    lines = [
        f"# verify sim, {_title(seeds, baseline_reason)}",
        "",
        f"- PhysicsProxySpec `{spec.spec_hash()}`",
        f"- SmokeTest code `{results[0].code_hash}`",
        f"- Stock body, as Isaac Lab loads it, `{stock_spec_hash}`",
        f"- USD round trip into Isaac Lab: {len(differences)} differences"
        + "".join(f"\n  - {difference}" for difference in differences),
        *baseline_lines,
        "",
        "## Forward kinematics against PhysX",
        "",
        f"- {kinematics.envs} random poses, 3-DOF joints turned up to "
        f"{math.degrees(kinematics.largest_joint_turn_rad):.0f} deg: core places every Link within "
        f"{kinematics.max_position_error_m * 1000:.3f} mm and "
        f"{math.degrees(kinematics.max_angle_error_rad):.3f} deg of PhysX: "
        f"{'; '.join(kinematics_failures) or 'pass'}",
    ]
    for each in seeds:
        lines += [
            "",
            f"## SmokeTest, seed {each}",
            "",
            "| Phase | Blowup | Link speed max | Joint drift max | Limit overshoot max (flips) | "
            "Penetration max, share of the thinner Collider's thickness | "
            "Deepest contact in mm, not judged | Settled Link speed | Result |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- |",
            *(
                f"| {r.phase} | {'yes' if r.non_finite else 'none'} | "
                f"{r.max_link_speed_m_s:.3g} m/s | {math.degrees(r.max_joint_drift_rad):.3g} deg | "
                f"{math.degrees(r.max_limit_overshoot_rad):.3g} deg ({r.rotation_vector_flips}) | "
                f"{_thickness(r)} | {r.max_penetration_m * 1000:.4g} mm: {_deepest(r)} | "
                f"{r.settled_link_speed_m_s:.3g} m/s | "
                f"{_verdict(r.phase, failures[(r.seed, r.phase)])} |"
                for r in results
                if r.seed == each
            ),
        ]
    lines += [
        "",
        "## Regression gate",
        "",
        "Her value against her baseline (perf/smoke-baseline.jsonl): the limit is the worst over "
        f"its seeds plus the larger of {SMOKE_BASELINE_SPREAD_FACTOR:g} times their spread and "
        "the metric's floor. Penetration is a share of the thinner Collider's full thickness. The "
        "stock body on the same test is shown, never judged.",
        "",
        "| Seed | Phase | Metric | PhysicsProxy | Limit: worst + the larger of "
        f"{SMOKE_BASELINE_SPREAD_FACTOR:g} times the spread and the floor | Stock body |",
        "| ---: | :--- | :--- | ---: | :--- | ---: |",
        *(
            f"| {r.seed} | {r.phase} | {metric.name} | {metric.show(metric.of(r))} | "
            f"{_limit(found_baselines[(r.seed, r.phase)], metric)} | "
            f"{metric.show(metric.of(stock[(r.seed, r.phase)]))} |"
            for r in gated
            for metric in GATED_METRICS
        ),
        "",
        "## The stock body on the same tests (perf/stock-smoke.jsonl), never judged",
        "",
        "| Seed | Phase | Blowup | Link speed max | Limit overshoot max (flips) | "
        "Penetration max, share of the thinner Collider's thickness | "
        "Deepest contact in mm, not judged |",
        "| ---: | :--- | :--- | ---: | ---: | :--- | :--- |",
        *(
            f"| {r.seed} | {r.phase} | {'yes' if r.non_finite else 'none'} | "
            f"{r.max_link_speed_m_s:.3g} m/s | "
            f"{math.degrees(r.max_limit_overshoot_rad):.3g} deg ({r.rotation_vector_flips}) | "
            f"{_thickness(r)} | {r.max_penetration_m * 1000:.4g} mm: {_deepest(r)} |"
            for r in stock.values()
        ),
        "",
        "## Regression tests",
        "",
        f"- `pytest {REGRESSION_TESTS}`: {'pass' if regressions_passed else 'FAIL'}, log "
        f"{(run_dir / 'regressions.log').relative_to(REPO_ROOT).as_posix()}",
        *(f"  - {gap}" for gap in regression_gaps),
        "",
        "## Against the stock humanoid, as Isaac Lab loads both, at the zero pose",
        "",
        *render_comparison(proportions(descriptions["proxy"]), proportions(descriptions["stock"])),
    ]
    report = run_dir / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport {report.relative_to(REPO_ROOT).as_posix()}")
    passed = (
        not differences
        and not kinematics_failures
        and not any(failures.values())
        and regressions_passed
    )
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


def regression_gaps_in(junit: Path, tests: Path) -> list[str]:
    """What keeps a regression run that pytest passed from counting: a test that skipped, and a
    test file with no test that passed. Read from pytest's JUnit XML."""
    if not junit.is_file():
        return [f"pytest wrote no results to {junit.name}"]
    gaps: list[str] = []
    passed_modules: set[str] = set()
    for case in ElementTree.parse(junit).iter("testcase"):
        module = next(
            (part for part in case.get("classname", "").split(".") if part.startswith("test_")),
            "",
        )
        skipped = case.find("skipped")
        if skipped is not None:
            gaps.append(f"{module}::{case.get('name')} skipped: {skipped.get('message', '')}")
        elif case.find("failure") is None and case.find("error") is None:
            passed_modules.add(module)
    gaps += [
        f"{path.name} ran no test that passed"
        for path in sorted(tests.glob("test_*.py"))
        if path.stem not in passed_modules
    ]
    return gaps


def _title(seeds: tuple[int, ...], baseline_reason: str | None) -> str:
    if baseline_reason is None:
        return f"seed {seeds[0]}"
    return f"regression baseline from seeds {_seeds(seeds)}"


def _seeds(seeds: tuple[int, ...]) -> str:
    return ", ".join(str(seed) for seed in seeds)


def _limit(baseline: PhaseBaseline | None, metric: GatedMetric) -> str:
    if baseline is None:
        return "no baseline"
    worst, spread, tolerance, limit = baseline.limit(metric)
    rule = (
        f"{SMOKE_BASELINE_SPREAD_FACTOR:g} times {metric.show(spread)}"
        if tolerance > metric.floor
        else f"the floor {metric.show(metric.floor)}"
    )
    seeds = _seeds(tuple(seed.seed for seed in baseline.seeds))
    return f"{metric.show(limit)}: {metric.show(worst)} + {rule} (seeds {seeds})"


def _thickness(result: SmokePhaseResult) -> str:
    if result.thickness_contact is None:
        return "no contact overlapped"
    first, second, depth, step = result.thickness_contact
    share = result.max_thickness_share
    return f"{share:.2f}: {first} and {second}, {depth * 1000:.4g} mm, step {step}"


def _deepest(result: SmokePhaseResult) -> str:
    if result.deepest_contact is None:
        return "no contact overlapped"
    first, second, approach, step = result.deepest_contact
    return f"{first} and {second} at {approach:.3g} m/s, step {step}"


def _verdict(phase: str, failures: list[str]) -> str:
    if phase in MEASURED_PHASES:
        return "measured, not judged"
    return "; ".join(failures) or "pass"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")
