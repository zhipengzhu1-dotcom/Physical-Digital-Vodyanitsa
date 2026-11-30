# AGENTS.md

This repo turns the Vodyanitsa `SourceAsset` into a simulated `PhysicsProxy`, trains a `Policy` for it in Isaac Lab on one RTX 5090, and `Bake`s a `Rollout` back onto the `VisualRig` for rendering.
Terms in code font are defined in GLOSSARY.md. Scope and milestones are in CONTRACT.md.

## 1. Hard Rules Beat Soft Rules (约束优先级)
Enforce every rule at the highest level that works. This file is the last resort.

Architecture > Types > Lint > Tests > Verification scripts > AGENTS.md

When a rule below gains a mechanical check, delete the prose and leave a pointer to the check.

## 2. Corrections as Code (纠错即代码)
- A repeated mistake, or a fixed `Blowup` / `Penetration` bug, is not closed until something mechanical fails on it: a stricter type, a lint rule, or a regression test in `tests/regressions/` that replays the offending spec and seed.
- Adding a paragraph to this file does not count.

## 3. Evidence Before Confidence (证据优先)
- Read the real code and call chain before diagnosing. Run the check after changing. Paste the actual output.
- Label every number as measured, inferred, or guessed. Sim speed and VRAM figures are measured or they are not reported.
- Look up Isaac Lab and Blender APIs before using them (docs MCP server `isaaclab-docs`, the pinned Isaac Lab checkout, Blender's Python API docs). Do not write them from memory. See section 7.

## 4. Contract Before Coding (开工契约)
Before non-trivial work, restate Goal, Constraints and Done-when in GLOSSARY terms. CONTRACT.md holds the standing version. Work one milestone at a time and stop at its Done-when.

## 5. Verification Loop (交付前自检)
Run the cheapest tier that covers the change. Run every tier before calling a milestone done.

| Command | Covers | GPU | Budget |
| :--- | :--- | :--- | :--- |
| `uv run verify fast` | ruff, pyright, import-linter, unit + property + invariant tests, `StackPin` check, `SourceAsset` manifest, intake of the `VisualRig` built and validated, static `PhysicsProxySpec` validation (from M2), the `ReferenceMotion` retargeted and validated with its replay clip rendered (from M3) | no | under 60 s |
| `uv run verify sim` | the `PhysicsProxy` USD round trip into Isaac Lab, forward kinematics in `core` against PhysX, `SmokeTest` against its regression baseline, `tests/regressions/`, comparison with the stock humanoid | yes | minutes |
| `uv run verify train` | fixed-seed short training run, peak VRAM and speed recorded against the baseline | yes | about 10 min |
| `uv run verify all` | `verify fast`, `verify sim`, `verify train --task proxy`, then `verify bake` | yes | about 15 min |

`uv run verify evaluate --task <task> --checkpoint <agent.pt>` measures the share of 256 envs a `Policy` keeps upright for 10 s, without and with pushes, upright meaning the torso at or above the termination height and within 60 deg of vertical at every step (`sim/upright.py`), with per-joint torque and time at a limit (M4, `core/evaluation.py`). On the `PhysicsProxy` it also records a 10 s `Rollout`, measures how much of the `ReferenceMotion` it covers (`core/rollout.py`) and renders it beside the `ReferenceMotion`'s replay. It fails when under 80% stay upright with pushes, M4's bar.

`uv run verify bake` records a 10 s `Rollout` with pushes on from the final checkpoint, the last checkpoint of the newest training run that reached the stock task's full run (`verify train --full`). It runs 16 candidate envs and keeps the one the rule in `core/rollout.py` chooses. It bakes that `Rollout` onto the `VisualRig` from `Link` world orientations, with the leg IK muted, then builds the `SourceAsset`'s own rigid bodies with MMD Tools and bakes them over it as `SecondaryMotion` (`core/bake.py`, `blender/bake.py`). Lead-in frames blend from the rest pose to the first pose so the chains settle first. It renders 300 frames at 30 fps with a follow camera, does the same for the `ReferenceMotion`'s replay, and writes `build/report/`. M5's checks gate both `Bake`s. The foot check judges every contact frame by the foot's vertices carried rigidly with its `Link`, and the frames where the sole stands flat against the ground as well (`core/bake.py: feet_near_ground`). The `SecondaryMotion` chains are reported only (`core/secondary.py`), simulated with the rigid body world settings in `config/vodyanitsa.toml`. `VisualClipping` is left to the eye.

`uv run verify sim --baseline REASON` runs seeds 1 to 5 and, when every seed passes everything but the regression gate, appends a `SmokeTest` regression baseline for the `PhysicsProxySpec` hash and the `SmokeTest` code hash to `perf/smoke-baseline.jsonl` (`core/smoke_gate.py`).

Smallest change that works. No dead code, no undiscussed workarounds, no skipped or loosened checks to get to green.

## 6. Architecture boundaries
Three interpreters that talk only through validated files under `build/`.

- `src/rig2sim/core/` is plain Python: Pydantic schemas, validators, math, unit and quaternion types, thresholds. It imports neither `bpy` nor `isaaclab`. pyright strict applies here.
- `src/rig2sim/blender/` runs inside Blender (`blender -b -P ...`). Intake, `Retarget`, `Bake`, render. It imports `bpy` and `core`.
- `src/rig2sim/sim/` runs inside Isaac Lab. Tasks, `SmokeTest`, training, `Rollout`. It imports `isaaclab` and `core`.

`blender` and `sim` never import each other. import-linter contracts enforce this.

Paths:
- `assets/source/` holds `SourceAsset`s: gitignored, pinned by `assets/MANIFEST.sha256` (`verify fast` compares them), and edits there are denied in `.claude/settings.json`.
- `build/` holds everything generated. Gitignored, reproducible from `SourceAsset`s plus this repo, never hand-edited.
- `tests/invariants/` and `tests/regressions/`.
- `perf/history.jsonl` gets one record per `verify train` run.

## 7. Stack and platform
- Windows 11, native shell. Isaac Sim does not run under WSL2. There is no `make`; use `uv run`.
- `StackPin` lives in `stack.toml`: Isaac Lab 3.0 (`release/3.0.0`, pinned commit), the Isaac Sim version that commit declares, Python 3.12, the NVIDIA driver the last passing `verify train` ran on, one Blender version, and the MMD Tools version intake loads the PMX with. `verify fast` fails when a pin drifts, and rebuilds `build/intake/` when the StackPin, `assets/MANIFEST.sha256` or the intake code changes. If rendering or startup breaks on that driver, fall back to 595.97.
- Use the Isaac Lab 3.0 API only. Most public examples are 2.x and wrong here:
  - Quaternions are XYZW. Identity is `(0, 0, 0, 1)`.
  - `.data.*` returns a `ProxyArray`. Take `.torch` or `.warp` explicitly.
  - 2.x `write_*_to_sim` methods and 2.x config class names: see `tests/invariants/test_isaaclab_api.py` and the ruff `banned-api` table in `pyproject.toml`.
- Inside `core`: metres, kilograms, seconds, radians, Z-up, XYZW. Conversion happens only in `core/units.py`: see its types and `tests/invariants/test_units_boundary.py`.
- UsdPhysics angles and angular drive gains are per degree: `core/units.py` converts them.
- The Isaac Lab MotionLoader `.npz` holds rotations WXYZ in 3.0 as well: `core/units.py: quaternion_from_motion_loader`.
