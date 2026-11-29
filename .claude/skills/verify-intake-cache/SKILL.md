---
name: verify-intake-cache
description: Check that `verify fast` never reuses a stale build/intake/. Use when a change touches intake_holds, _build_intake or _intake_inputs in src/rig2sim/verify/intake.py, or the file writes in main of src/rig2sim/blender/intake.py.
---

# Verify the intake cache

**The promise.** `verify fast` reuses `build/intake/` only when every file in it was built from the inputs it has just hashed.

**The harm when it breaks.** A stale `skeleton.json` passes as current, and every later stage builds on a `VisualRig` that is not the one in the `SourceAsset`.

This file uses three terms. A build is **stale** when a file in it was built from other inputs than the ones `_intake_inputs` hashes now, and **fresh** otherwise. The **record** is `build/intake/inputs.sha256`.

## Run

```sh
uv run python .claude/skills/verify-intake-cache/check.py
```

The check takes about 10 s. It exits 0 only when its three sections all match `coverage.toml`:

1. **Covered code.** The covered functions still hash to what `coverage.toml` records. A `CHANGED` line means the two sections below describe the old code.
2. **Spec.** TLC explores `IntakeCache.tla`, a TLA+ spec of the reuse-or-rebuild steps, under each config. It tries every order of steps, and a run can stop at any step.
3. **Replays.** `replay.py` runs the real `intake_holds` in a temporary folder, with a stand-in for Blender, through each scenario in `SCENARIOS`.

| Config | What it describes | Expected |
| :--- | :--- | :--- |
| `quiet.cfg` | The code as it is. Nobody changes an input while a run is in progress. | Every invariant holds. |
| `no_unlink.cfg` | The code without `INTAKE_INPUTS.unlink` in `_build_intake`. | Both invariants break. This config shows that the check can fail. |
| `edits.cfg` | The code as it is. An input may change at any moment. | Both invariants break. This is finding F1, below. |

`ReusedFilesAreCurrent` states the promise. `RecordDescribesFiles` states how the code keeps the promise. The record never names inputs that some file in `build/intake/` was not built from.

A `NOT RUN` line is a failure, not a skip. It means Java or the TLC jar is missing. `check.py` never downloads the jar, because fetching software is the human's decision in this repo. Pass the human the message it prints.

## When covered code changed

1. **Update the spec to match the code.** Each action in `IntakeCache.tla` has a comment that names the code it describes. For every changed function, re-read its actions against the new code. Each action must be one indivisible step of the code, and the actions must follow the code's order. Edit the spec until that is true. When `main` changes which files it writes or in what order, make the same change to `Sandbox.blender` in `replay.py`. This step is done when every changed line is either described by an action or touches nothing the spec has a variable for, and you can say which.
2. **Run the check with `--paths`.** It prints the shortest path to each broken invariant, with one action on each line.
3. **Read each result that differs from `coverage.toml` with the pstack `/statechart` skill.** Give it `IntakeCache.tla`, the config that differs, and `view.mjs`, which holds this repo's words for the states and steps. `/statechart` tells the path in plain words. `chart.cfg` is the config small enough for it to draw whole. The TLC jar that `check.py` verifies is `build/tools/tla2tools-1.7.4.jar`.
4. **Replay the path against the real code.** Add a scenario to `SCENARIOS` in `replay.py` with the same steps, written with `box.run(...)` and `box.edit(...)`. Then run `replay.py`.
   - If it ends **stale**, the change has a real bug. Report the path in the code's words. Leave the spec and `coverage.toml` as they are, so the check keeps failing until the code is fixed or the human accepts the behaviour.
   - If it ends **fresh**, the spec describes a path the code cannot take. Go back to step 1.
5. **Record the confirmation.** Once the code and spec change is committed, paste the output of `check.py --coverage` into `coverage.toml` and set `sync_commit` to that commit. Change an expected result there only for behaviour the human intended. This step is done when `check.py` prints `PASS`.

## What a PASS covers

- The spec has two runs at once and two contents of the inputs, which is enough for a change and a change back. `quiet.cfg` assumes nobody changes an input while a run is in progress.
- One content represents everything `_intake_inputs` hashes: the `StackPin`, `assets/MANIFEST.sha256`, `blender/intake.py` and `core/*.py`. The `SourceAsset` itself is not hashed. The manifest stands for it, because INV-01 fails when the two differ. The promise does not cover what `_intake_inputs` does not hash, such as the packages in `build/blender-site/`.
- The spec treats hashing the inputs as one step, and Blender's reads as one step.
- The spec assumes a half-written file does no harm. A half-written output fails to parse, and a half-written record equals no hash. The check tests neither.
- TLC checks the spec, not the code. The replays confirm on three scenarios that the code behaves as the spec says, and their Blender is a stand-in.

## Finding F1, open

An input changes after `intake_holds` hashed the inputs and before Blender reads them. Blender builds from the changed inputs, and the record names the earlier ones. A run that hashes the earlier inputs then reuses a stale build. That happens after the input changes back, or at once when a second run hashed before the change.

The product code is unchanged because the human has not asked for a fix. When the code is fixed, `edits.cfg` must hold and the replay `edit_during_build_then_revert` must end fresh. Set both expectations in `coverage.toml` then.
