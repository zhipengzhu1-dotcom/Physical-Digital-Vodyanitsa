"""Check the intake cache. It runs TLC on the TLA+ spec and the replays against the real code.

    uv run python .claude/skills/verify-intake-cache/check.py [--paths] [--coverage]

It exits 0 when all three hold:
  - the covered functions are as they were when coverage.toml was last confirmed,
  - every config breaks exactly the invariants coverage.toml expects of it,
  - every replay against the real code ends as coverage.toml expects.

--paths     print the path to every broken invariant, not only to unexpected ones
--coverage  print the current hashes of the covered functions, and stop
"""

import ast
import hashlib
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import replay  # noqa: E402

SPEC = "IntakeCache.tla"
TLC_VERSION = "1.7.4"
TLC_URL = f"https://github.com/tlaplus/tlaplus/releases/download/v{TLC_VERSION}/tla2tools.jar"
TLC_SHA256 = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
TLC_JAR = REPO / "build" / "tools" / f"tla2tools-{TLC_VERSION}.jar"
WORK = REPO / "build" / "formal" / "intake-cache"

Path_ = list[tuple[str, dict[str, str]]]
"""The steps to a broken invariant: each action, and the values after it."""


def function_hashes(covered: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """The sha256 of the source text of every covered function, as it is in the working tree."""
    hashes: dict[str, dict[str, str]] = {}
    for file, functions in covered.items():
        text = (REPO / file).read_text(encoding="utf-8")
        found = {
            node.name: ast.get_source_segment(text, node) or ""
            for node in ast.parse(text).body
            if isinstance(node, ast.FunctionDef)
        }
        hashes[file] = {
            name: hashlib.sha256(found[name].encode()).hexdigest() if name in found else "missing"
            for name in functions
        }
    return hashes


def tlc_problem() -> str | None:
    """Why TLC cannot run here, or None when it can."""
    if shutil.which("java") is None:
        return "java is not on PATH. TLC needs Java 11 or later."
    if not TLC_JAR.exists():
        return (
            f"{TLC_JAR.relative_to(REPO).as_posix()} is missing. CONTRACT.md leaves software "
            f"downloads to the human. Ask the human to fetch\n  {TLC_URL}\n"
            f"to that path. Its sha256 must be {TLC_SHA256}."
        )
    if hashlib.sha256(TLC_JAR.read_bytes()).hexdigest() != TLC_SHA256:
        return f"{TLC_JAR.relative_to(REPO).as_posix()} does not have sha256 {TLC_SHA256}."
    return None


def invariants_of(config: Path) -> list[str]:
    return re.findall(r"^INVARIANT\s+(\w+)", config.read_text(encoding="utf-8"), re.MULTILINE)


def broken_path(config: Path, invariant: str) -> Path_ | None:
    """Check one invariant of one config with TLC. Returns the shortest path that breaks it,
    or None when it holds in every reachable state."""
    work = WORK / f"{config.stem}-{invariant}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    shutil.copy(HERE / SPEC, work / SPEC)
    lines = config.read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if not line.startswith("INVARIANT")]
    (work / "one.cfg").write_text("\n".join([*kept, f"INVARIANT {invariant}"]), encoding="utf-8")
    command = ["java", "-XX:+UseParallelGC", "-cp", str(TLC_JAR), "tlc2.TLC"]
    command += ["-workers", "1", "-config", "one.cfg", SPEC]
    finished = subprocess.run(command, cwd=work, capture_output=True, encoding="utf-8", check=False)
    output = finished.stdout
    (work / "tlc.out").write_text(output, encoding="utf-8")
    if "Model checking completed. No error has been found." in output:
        return None
    if f"Invariant {invariant} is violated" not in output:
        raise SystemExit(f"TLC did not finish on {config.name}, {invariant}:\n{output[-3000:]}")
    return parse_path(output)


def parse_path(output: str) -> Path_:
    """The states TLC printed for a broken invariant, as action names and values."""
    path: Path_ = []
    for block in re.split(r"^State \d+: ", output, flags=re.MULTILINE)[1:]:
        header, _, body = block.partition("\n")
        action = re.match(r"<(\w+)", header)
        values: dict[str, str] = {}
        for assignment in re.split(r"^/\\ ", body.split("\n\n")[0], flags=re.MULTILINE)[1:]:
            name, _, value = assignment.partition(" = ")
            value = " ".join(value.split())
            fields = re.findall(r'"?([\w.]+)"? (?:\|->|:>) "?([\w.]+)"?', value)
            if fields:
                values |= {f"{name}[{key}]": field for key, field in fields}
            else:
                values[name] = value.strip('"')
        path.append((action.group(1) if action else header, values))
    return path


def print_path(path: Path_) -> None:
    """Print one line for each step, with the action and what it changed."""
    before: dict[str, str] = {}
    for number, (action, values) in enumerate(path, start=1):
        if number == 1:
            shown = [f"{name} = {value}" for name, value in values.items() if value != "none"]
            shown = [text for text in shown if not text.endswith(("= idle", "= 0"))]
        else:
            shown = [
                f"{name}: {before[name]} -> {value}"
                for name, value in values.items()
                if before[name] != value
            ]
        print(f"      {number:2d}. {action:<14s} {'; '.join(shown)}")
        before = values


def main() -> int:
    arguments = set(sys.argv[1:])
    coverage = tomllib.loads((HERE / "coverage.toml").read_text(encoding="utf-8"))
    now = function_hashes(coverage["covered"])
    if "--coverage" in arguments:
        for file, functions in now.items():
            print(f'[covered."{file}"]')
            for name, digest in functions.items():
                print(f'{name} = "{digest}"')
            print()
        return 0
    wrong = 0

    print("== covered code ==")
    changed = [
        f"{file}: {name}"
        for file, functions in coverage["covered"].items()
        for name, digest in functions.items()
        if now[file][name] != digest
    ]
    for function in changed:
        print(f"CHANGED  {function}")
    if changed:
        wrong += 1
        print(
            "The results below describe the spec and the replays, not the changed code, "
            "until you update them to match. See SKILL.md, 'When covered code changed'."
        )
    else:
        count = sum(len(functions) for functions in coverage["covered"].values())
        print(f"{count} functions unchanged since they were confirmed at {coverage['sync_commit']}")

    print(f"\n== spec (TLC {TLC_VERSION}) ==")
    problem = tlc_problem()
    if problem is not None:
        wrong += 1
        print(f"NOT RUN  {problem}")
    else:
        for name, expected in coverage["expected"]["spec"].items():
            config = HERE / f"{name}.cfg"
            paths = {
                invariant: broken_path(config, invariant) for invariant in invariants_of(config)
            }
            broken = sorted(invariant for invariant, path in paths.items() if path is not None)
            as_expected = broken == sorted(expected)
            wrong += not as_expected
            holding = next((invariant for invariant, path in paths.items() if path is None), None)
            states = ""
            if holding is not None:
                explored = (WORK / f"{name}-{holding}" / "tlc.out").read_text(encoding="utf-8")
                count = re.findall(r"(\d+) distinct states found", explored)[-1]
                states = f" ({count} states)"
            print(
                f"{'ok ' if as_expected else 'NOT'}  {name}{states}: "
                + (f"breaks {', '.join(broken)}" if broken else "every invariant holds")
                + ("" if as_expected else f"; expected to break {', '.join(expected) or 'nothing'}")
            )
            for invariant, path in paths.items():
                if path is not None and (not as_expected or "--paths" in arguments):
                    print(f"    {invariant} breaks after {len(path) - 1} steps:")
                    print_path(path)

    print("\n== replays against the real code ==")
    for name, expected in coverage["expected"]["replays"].items():
        outcome, steps = replay.play(name)
        as_expected = outcome == expected
        wrong += not as_expected
        print(
            f"{'ok ' if as_expected else 'NOT'}  {name}: {outcome}"
            + ("" if as_expected else f"; expected {expected}")
        )
        if not as_expected or "--paths" in arguments:
            for number, step in enumerate(steps, start=1):
                print(f"      {number}. {step}")

    print(f"\n{'PASS' if not wrong else 'FAIL'}  intake cache check")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
