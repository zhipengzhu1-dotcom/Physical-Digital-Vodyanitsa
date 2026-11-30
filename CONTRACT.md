# CONTRACT.md

Standing contract for this repo. Terms follow GLOSSARY.md.
Work one milestone at a time. A milestone is done when its command exits 0 on a clean checkout and the output is pasted in the report.

## Goal
From the Vodyanitsa `SourceAsset`, on one RTX 5090, one command produces a validated `PhysicsProxy`, a `Policy` that keeps it balanced under pushes while following a `ReferenceMotion`, and a 10 s render of the `VisualRig` driven by a `Rollout` of that `Policy`.

## Why two rigs
The `VisualRig` is a skinned mesh. Isaac Lab simulates articulated rigid bodies. A Blender USD export carries skinning data and no physics joints. So the `PhysicsProxy` is what gets simulated and trained, and `Bake` maps its motion back onto the `VisualRig` for rendering.

## Non-goals
- Simulating the skinned mesh, cloth or hair inside training.
- USDZ output, or convex decomposition of the visual mesh. `Collider`s are primitives.
- Mixed-precision training. PhysX runs in float32 and the policy is a small MLP.
- Sim-to-real, several characters, game-engine integration.
- The mermaid form of Vodyanitsa, `沃雅妮莎_人鱼.pmx`. The `VisualRig` is the legged form, `沃雅妮莎.pmx`.

## Hard constraints
| # | Constraint | Enforced by |
| :--- | :--- | :--- |
| C1 | `SourceAsset`s are never modified. | Agent permission rule that denies edits under `assets/source/` (confirm the rule syntax in the current Claude Code docs), plus INV-01. |
| C2 | No third-party asset data in git: meshes, textures, motions, derived geometry. `skeleton.json` and every `PhysicsProxySpec` built from the `VisualRig` stay under `build/`. | `.gitignore`, plus a test that fails on tracked asset extensions or large binaries. |
| C3 | One stack, Isaac Lab 3.0 API only. | `stack.toml` check, plus a ruff banned-API list for 2.x names. |
| C4 | Interpreter boundaries hold. | import-linter (INV-03). |
| C5 | A `PhysicsProxy` exists only as output of a validated `PhysicsProxySpec`. | Types and INV-04. |
| C6 | `SmokeTest` passes after every proxy change, and every fixed bug leaves a regression test. | `verify sim`, INV-06, INV-07. |
| C7 | Peak VRAM under 28 GB. Time per 1000 training steps is logged and compared with the baseline. | `verify train`, INV-08. |
| C8 | Motions, policies and rollouts are tied to the proxy they were built for. | INV-09. |

## Milestones

### M0. Stack proof (no Vodyanitsa files involved)
- Scaffold the uv project, `stack.toml`, lint and type config, import-linter contracts, the `verify` entry point and CI for `verify fast`.
- Check the `release/3.0.0` branch for a GA tag and pin the newest commit on it.
- Train the stock humanoid AMP dance task (`Isaac-Humanoid-AMP-Dance-Direct-v0` in 2.x; confirm the 3.0 id) for a short fixed-seed run at 4096 envs. Record env-steps per second and peak VRAM through NVML. Export the policy. Record a 10 s clip.
- Sweep 1024, 2048, 4096 and 8192 envs once and keep the result.
- **Done-when**: `uv run verify fast` and `uv run verify train --task stock` exit 0, `perf/history.jsonl` holds the first baseline, and the report lists GPU, driver and every pinned version.
- **Stop and report** if Isaac Lab 3.0 will not run on this machine. Propose the Isaac Lab 2.3.2 on Isaac Sim 5.1 fallback instead of patching around it.

### M1. Intake
- A Blender script loads the `SourceAsset`, whatever its format, and writes `build/intake/skeleton.json` (bones, parents, rest pose, converted to metres and Z-up), mesh statistics and a proposed `BoneMap`.
- Validators: every required `CanonicalJoint` mapped, left and right sides symmetric within tolerance, standing height plausible, feet on the ground plane, and every deform bone classified as `CanonicalJoint`, `SecondaryMotion` or ignored. Nothing is dropped silently.
- **Done-when**: `uv run verify fast` validates `build/intake/` and the intake report lists the classification of every bone.
- **Stop and report** if required leg or arm joints are missing, for example on a body with a tail in place of legs. That changes the task and needs a human decision.

### M2. PhysicsProxy
- Generate a `PhysicsProxySpec` from the skeleton, the `BoneMap` and a config of segment mass fractions, `Collider` sizes, joint limits and PD gains. Emit it in a form Isaac Lab imports (see D2) and convert to USD.
- Static checks run in `verify fast` (INV-04), with property tests on the generator.
- `SmokeTest` runs in `verify sim`, 64 envs, 500 physics steps per phase:
  - `ZeroGHold`: gravity off, PD at rest pose. No `Blowup`, `Link` speed under 0.05 m/s, joint drift under 0.5 degrees. This catches overlapping `Collider`s and bad joint frames.
  - `Drop`: gravity on, random initial tilt. No `Blowup`, `Link` speed under 20 m/s, no pass-through (no `Collider` deeper into another, or into the ground, than its own full thickness), mean `Link` speed over the last 50 steps under 0.1 m/s. The deepest `Penetration` and the largest joint-limit overshoot stay within the limit of her regression baseline on the same test.
  - `RandomAction`: as `Drop` without the settling, with drives on and targets from the task's actions every control step, and a `Link` speed cap of its own.
  - `LimpDrop`: `Drop` with the drives off. Measured and reported, never judged.
  Changed on 2026-11-29 by the user's decisions 1 and 2: one `Penetration` rule replaces the two-tier limit, and `RandomAction` is a gate where a drives-off phase is not.
  Changed in M3.5: `RandomAction` takes its actions from an untrained `Policy` through the task's action mapping, and the full-range version, `RandomActionFullRange`, is measured and never judged.
  Changed on 2026-11-30 by the user's decision 3: `Drop` and `RandomAction` share one form, absolute (no `Blowup`, the speed cap, no pass-through) and relative to the stock body (1.25 ×). The stock body's numbers are measured once per `StackPin` and kept in `perf/stock-smoke.jsonl`. The speed-scaled `Penetration` rule and the absolute 3 degree overshoot limit are retired.
  Changed on 2026-11-30 by the user's decision 2: the relative 1.25 × limit is retired, since it was narrower than the stock body's own seed-to-seed spread. In its place a regression baseline of her own: her deepest `Penetration` and largest overshoot per phase over at least five seeds, and a run fails when it is over the worst plus twice the spread. A baseline is keyed on the `PhysicsProxySpec` hash and the `SmokeTest` code hash, built by `verify sim --baseline REASON` and kept in `perf/smoke-baseline.jsonl`. The absolute limits are unchanged. The stock body's numbers are report only, kept in `perf/stock-smoke.jsonl` per stock spec hash and `SmokeTest` code hash.
  Changed on 2026-11-30 by the user's answers 1 and 2: the regression gate and the reports hold `Penetration` as a share of the thinner `Collider`'s full thickness, and the tolerance is the larger of twice the spread and a floor per metric, 0.05 of a thickness and 0.5 degrees (`core/thresholds.py`). The five-seed baseline stands, rebuilt in thickness share from the same seeds.
- These limits are starting values. Change them only with evidence, in `core/thresholds.py`, with the reason in the commit.
- **Done-when**: `uv run verify sim` exits 0 on three runs with different seeds.

### M3. ReferenceMotion
- One clip to start. Either retarget the dance clip bundled with Isaac Lab to the `PhysicsProxy`, or bring an MMD motion through Blender. MikuMotionTools is a candidate starting point for the MMD route; evaluate it before adopting it.
- Validators: MotionLoader fields and shapes, clip frame rate equal to the control rate, joint limits respected, feet no deeper than 1 cm below ground, stored velocities consistent with finite differences, proxy hash present.
- Write a kinematic replay clip of the `PhysicsProxy` for review by eye.
- **Done-when**: `uv run verify fast` validates the clip and the replay clip exists.
- Changed on 2026-11-29 by the user: foot contact wins over leg directions. Where the leg IK set a foot down, the leg's segments stay within a stated tolerance of the stock's, set from the measured maximum with margin. The root moves no further in one frame than the stock root's largest step plus a margin.
- Changed on 2026-11-30 by the user: a `ReferenceMotion` ends with a 1 s blend from its last frame to a two-foot stand, held for the evaluator's 10 s window. The direction check compares the dance with the stock clip's frames. The ending has its own check, and the step, root step, limit, ground and `Penetration` checks cover every frame.

### M3.5. A task we own
- Copy the stock AMP env into `src/rig2sim/sim/`, keeping its BSD-3 header.
- Fixes: quaternion order converted once, at the loader, through `core/units.py`; revolute drives authored on the `angular` instance; the loader refuses a `ReferenceMotion` whose `PhysicsProxySpec` hash does not match (INV-09).
- Gains: the published per-radian values of the AMP humanoid MJCF (isaac-sim/IsaacGymEnvs, `assets/mjcf/amp_humanoid.xml`) for the stock body. For the `PhysicsProxy`, each arm, trunk and neck joint's published gains scaled by the inertia that joint moves, not by one global factor. Changed on 2026-11-30 by the user: her hip, knee and ankle gains scale by her weight moment, mass × g × centre-of-mass height, over the stock's, since scaled by moved inertia her stiffness over that weight moment fell below the stock's by 31 to 41% on every leg DOF but ankle x, which was 19% below, under the 20% trigger; all leg DOFs were switched together. Ankle x keeps the weight-moment gains: one rule for every leg DOF (user, 2026-11-30, decision 3).
- Effort limits (user, 2026-11-30): the published motor gears on the stock body. The `PhysicsProxy`'s are the gears × (her mass × leg length) / (the stock's), the same ratio on every joint.
- Action mapping (user, 2026-11-30): actions are clipped to [-1, 1], and each 3-DOF joint's target rotation vector is shortened to at most 175 degrees, short of the 180 degree flip PhysX's rotation vector makes (`sim/action_mapping.py: pd_targets`).
- `RandomAction`: actions drawn from the `Policy`'s initial distribution through the task's action mapping. Overshoot measured without the rotation-vector flip, approach speed along the contact normal, judged by the form in M2. The full-range version stays as a measurement only.
- Then re-measure the solver settings on the `PhysicsProxy`: the cheapest position-iteration count and contact offset that pass.
- **Done-when**: `uv run verify sim` passes three seeds on the `PhysicsProxy`. On the stock body, envs spawn within 1 degree of the clip's orientation and all 28 DOFs respond to commands. One AMP run at the stock length on the stock body, with evaluator results and per-joint peak and RMS torque. Training runs do not need a quiet GPU.
- After it, one more AMP run on the stock body with effort limits set to the published motor gears, reported beside the first. Whether to adopt limits is the user's decision. Adopted on 2026-11-30.

### M4. Training
- The task is the stock task with the `PhysicsProxy` and `ReferenceMotion` swapped in (see D1). Default 4096 envs unless M0 measured a better setting.
- Domain randomisation: ground friction, `Link` mass, and root pushes as velocity perturbations of up to 0.5 m/s every 2 to 4 s.
- **Done-when**: `uv run verify train` exits 0 under the VRAM and speed limits. The full run keeps at least 80% of 256 evaluation envs upright for 10 s under pushes. The `ExportedPolicy` reproduces the checkpoint's actions to within 1e-4 on recorded observations.
- Changed on 2026-11-30 by the user: the evaluator judges the dance and the ending separately. The dance's 256 envs start at times spread over the dance, the ending's over its blend into the stand, and each segment is held to the 80% under pushes.

### M5. Bake and render
- 10 s `Rollout` with pushes on, then `Bake`, then `SecondaryMotion` (see D3), then 300 frames at 30 fps.
- Checks: frame count, every `CanonicalJoint` baked, no per-frame rotation jump above the limit, feet within tolerance of the ground on contact frames, no `Penetration` logged during the `Rollout`.
- Changed on 2026-11-30 by the user: a `Rollout`'s `Penetration` fails only past the configured tolerance, 0.05 of the thinner `Collider`'s thickness, the `SmokeTest`'s floor. The foot check judges every contact frame by the foot's vertices carried rigidly with its `Link`. `SecondaryMotion` judges each joint against its own limits from the `SourceAsset`, with a margin, in place of chain stretch.
- `VisualClipping` is reviewed by eye and reported. Do not claim it is tested.
- **Done-when**: `uv run verify all` exits 0 and writes `build/report/` with the asset report, training curves, the perf record and the clip.

## Decisions to settle by prototype, not by asking
- **D1. AMP or motion tracking.** AMP learns a style from clips and does not hold phase with one specific choreography. Per-frame tracking reproduces one clip. Try both on the stock humanoid with the stock dance clip before M4 and choose on the evidence.
  Recorded on 2026-11-30 by the user: AMP, for now. Only its half was run (M4). Tracking is deferred until the user has seen M5's render.
  Settled on 2026-11-30 by the user: tracking, after the three-way clip of the ReferenceMotion, the AMP Policy and the tracking Policy (progress render 13). Under the same pushes the tracking Policy (`Rig2sim-Tracking-Dance-Proxy`, run 4) kept 256 of 256 envs upright for 10 s, with 2.0 deg joint error and 8.4 cm root drift on average over the clip; the AMP Policy kept 250 of 256, about 9 deg and 1.1 m from the reference's path. (Errors frame-aligned since commit 4846859, which moved run 4's from 2.3 deg and 8.8 cm. The upright counts hold under the 60 deg tilt rule of commit 4d23f23.) `verify all` still trains and bakes the AMP task, the Policy M5 was accepted with.
- **D2. Proxy format.** MJCF, URDF, or authoring UsdPhysics directly. Choose by which one round-trips joint limits, inertia and `Collider`s into Isaac Lab 3.0 without hand edits.
  Settled on 2026-11-29: UsdPhysics authored directly (`sim/proxy_usd.py`), which round-trips with no differences, and `verify sim` checks that on every run. Through Isaac Lab 3.0's MJCF converter, each three-hinge joint became three revolute joints between the same two bodies, PhysX kept one of them, gains came out 57.3 times too high, and armature and self-collision were lost. URDF has no spherical joint and no capsule.
- **D3. SecondaryMotion.** Start in Blender, on top of the baked animation. Promote a chain to passive spring-damper joints in the `PhysicsProxy` only if the Blender result looks wrong, and only if `SmokeTest` still passes with it.
- **D4. Env count.** Choose by env-steps per second and wall-clock time to a fixed return, not by VRAM headroom.

## Always pause for the human
- Anything that would write under `assets/source/`.
- Installing or changing software outside the project environment: drivers, Blender, add-ons.
- A change to `.gitignore`, or to anything tracked under `assets/`. Other pushes go without asking, because the pre-push hook in `.githooks/` runs `verify fast` and stops a push that fails it.
- Choosing or downloading a motion or any other asset from the internet. Assets that Isaac Lab itself fetches to run one of its stock tasks are exempt.
- A milestone's Stop condition.
