"""`verify sim`: the SmokeTest of the PhysicsProxy (INV-06), after its USD round-trip, and the
comparison with the stock humanoid. GPU.

Each Isaac Lab step runs in its own process: writing the USD, describing what Isaac Lab loads
for the PhysicsProxy and for the stock humanoid, and one process per SmokeTest phase, since the
phases differ in gravity. Drop and RandomAction are judged against the stock body on the same test,
seed and solver settings: a result kept in perf/stock-smoke.jsonl at this StackPin, or one measured
now and kept there.
"""

import math
import sys
from datetime import UTC, datetime
from pathlib import Path

from rig2sim.core.comparison import proportions, render_comparison
from rig2sim.core.description import ArticulationDescription, round_trip_differences
from rig2sim.core.kinematics_check import KinematicsResult, judge_kinematics
from rig2sim.core.perf import RecordedStack
from rig2sim.core.smoke import (
    MEASURED_PHASES,
    PHASES,
    STOCK_RELATIVE_PHASES,
    SmokePhaseResult,
    StockSmokeRecord,
    append_stock_record,
    judge,
    load_stock_records,
    same_test,
    stock_result,
)
from rig2sim.core.thresholds import STOCK_RELATIVE_MARGIN
from rig2sim.verify.host import check_stack_pin
from rig2sim.verify.process import run_logged
from rig2sim.verify.proxy import PROXY_DIR, SPEC_FILE, build_spec
from rig2sim.verify.repo import BUILD_DIR, REPO_ROOT, STOCK_SMOKE
from rig2sim.verify.simulator import sim_environment, sync_sim_group

USD_FILE = PROXY_DIR / "proxy.usda"


def run_sim(*, seed: int) -> int:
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
    differences = round_trip_differences(spec, descriptions["proxy"])
    kinematics_file = run_dir / "fk.json"
    if not run("rig2sim.sim.fk_check", "fk", *files, "--out", str(kinematics_file)):
        return 1
    kinematics = KinematicsResult.model_validate_json(_read(kinematics_file))
    kinematics_failures = judge_kinematics(kinematics)
    results: list[SmokePhaseResult] = []
    for phase in PHASES + MEASURED_PHASES:
        out = run_dir / f"{phase}.json"
        if not run(
            "rig2sim.sim.smoke",
            phase,
            *files,
            "--phase",
            phase,
            "--seed",
            str(seed),
            "--out",
            str(out),
        ):
            return 1
        results.append(SmokePhaseResult.model_validate_json(_read(out)))

    stock: dict[str, SmokePhaseResult] = {}
    for result in results:
        if result.phase not in STOCK_RELATIVE_PHASES:
            continue
        found = stock_result(load_stock_records(STOCK_SMOKE), stack, result)
        if found is None:
            out = run_dir / f"stock-{result.phase}.json"
            if not run(
                "rig2sim.sim.smoke",
                f"stock-{result.phase}",
                *("--stock", "body", "--phase", result.phase, "--seed", str(seed)),
                *("--position-iterations", str(spec.solver_position_iterations)),
                *("--contact-offset", str(spec.contact_offset_m)),
                *("--out", str(out)),
            ):
                return 1
            found = SmokePhaseResult.model_validate_json(_read(out))
            if not same_test(found, result):
                print(f"FAIL: the stock body's {result.phase} did not run the same test")
                return 1
            append_stock_record(STOCK_SMOKE, StockSmokeRecord(stack=stack, result=found))
            print(f"measured the stock body's {result.phase}, seed {seed}; kept in {STOCK_SMOKE}")
        stock[result.phase] = found

    failures = {result.phase: judge(result, stock.get(result.phase)) for result in results}
    lines = [
        f"# verify sim, seed {seed}",
        "",
        f"- PhysicsProxySpec `{spec.spec_hash()}`",
        f"- USD round trip into Isaac Lab: {len(differences)} differences"
        + "".join(f"\n  - {difference}" for difference in differences),
        "",
        "## Forward kinematics against PhysX",
        "",
        f"- {kinematics.envs} random poses, 3-DOF joints turned up to "
        f"{math.degrees(kinematics.largest_joint_turn_rad):.0f} deg: core places every Link within "
        f"{kinematics.max_position_error_m * 1000:.3f} mm and "
        f"{math.degrees(kinematics.max_angle_error_rad):.3f} deg of PhysX: "
        f"{'; '.join(kinematics_failures) or 'pass'}",
        "",
        "## SmokeTest",
        "",
        "| Phase | Blowup | Link speed max | Joint drift max | Limit overshoot max (flips) | "
        "Penetration max: deepest contact | Depth over the thinner Collider's thickness, max | "
        "Settled Link speed | Result |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- |",
        *(
            f"| {r.phase} | {'yes' if r.non_finite else 'none'} | {r.max_link_speed_m_s:.3g} m/s | "
            f"{math.degrees(r.max_joint_drift_rad):.3g} deg | "
            f"{math.degrees(r.max_limit_overshoot_rad):.3g} deg ({r.rotation_vector_flips}) | "
            f"{r.max_penetration_m * 1000:.4g} mm: {_deepest(r)} | {_thickness(r)} | "
            f"{r.settled_link_speed_m_s:.3g} m/s | {_verdict(r.phase, failures[r.phase])} |"
            for r in results
        ),
        "",
        "The stock body on the same tests (perf/stock-smoke.jsonl). The PhysicsProxy's "
        f"Penetration and limit overshoot stay within {STOCK_RELATIVE_MARGIN:g} times its.",
        "",
        "| Phase | Blowup | Link speed max | Limit overshoot max (flips) | "
        "Penetration max: deepest contact | Depth over the thinner Collider's thickness, max |",
        "| :--- | :--- | ---: | ---: | :--- | :--- |",
        *(
            f"| {r.phase} | {'yes' if r.non_finite else 'none'} | {r.max_link_speed_m_s:.3g} m/s | "
            f"{math.degrees(r.max_limit_overshoot_rad):.3g} deg ({r.rotation_vector_flips}) | "
            f"{r.max_penetration_m * 1000:.4g} mm: {_deepest(r)} | {_thickness(r)} |"
            for r in stock.values()
        ),
        "",
        "## Against the stock humanoid, as Isaac Lab loads both, at the zero pose",
        "",
        *render_comparison(proportions(descriptions["proxy"]), proportions(descriptions["stock"])),
    ]
    report = run_dir / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport {report.relative_to(REPO_ROOT).as_posix()}")
    passed = not differences and not kinematics_failures and not any(failures.values())
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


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
