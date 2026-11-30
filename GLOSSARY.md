# GLOSSARY.md

> Ubiquitous language for this repo (统一领域术语). One concept, one name.
> Paths follow the layout in AGENTS.md section 6. A path that does not exist yet is created by the milestone that introduces the concept.

## Core Domain Terms (核心术语)
| Canonical Term (规范名) | Meaning (精确含义) | Code / Source of Truth (权威定义位置) | Avoid / Legacy Aliases (禁用旧称) |
| :--- | :--- | :--- | :--- |
| `SourceAsset` | A Vodyanitsa file exactly as obtained: mesh, textures, motions. Read-only input. | `assets/source/`, `assets/MANIFEST.sha256` | raw model, original, the pmx |
| `VisualRig` | The skinned mesh plus armature of `沃雅妮莎.pmx`, the legged form, as loaded in Blender. Rendered, never simulated. | `core/skeleton.py: VisualSkeleton`, `build/intake/skeleton.json` | the model, character, avatar |
| `CanonicalJoint` | Closed enum of the humanoid joints this repo understands. | `core/bone_map.py` | free-form joint name strings |
| `BoneMap` | Mapping from `VisualRig` bone names to `CanonicalJoint` members. Bone names stay as the `SourceAsset` gives them. | `core/bone_map.py` | bone dict, name table |
| `PhysicsProxy` | The rigid-body articulation Isaac Lab simulates in place of the `VisualRig`: `Link`s, joints, `Collider`s, actuators. | `core/proxy_spec.py: PhysicsProxySpec`, generated files in `build/proxy/` | robot, ragdoll, skeleton, the URDF, the USD |
| `Link` | One rigid body of the `PhysicsProxy`, with mass and inertia. | `PhysicsProxySpec.links` | bone, body part |
| `Collider` | A primitive collision shape (capsule, box, sphere) on a `Link`. | `PhysicsProxySpec.links[].colliders` | hitbox, collision mesh, convex hull |
| `ReferenceMotion` | A motion clip already retargeted to one `PhysicsProxy`, in Isaac Lab MotionLoader `.npz` form, with the `PhysicsProxySpec` hash in it. | `core/motion.py: Clip, ReferenceMotionRecord`, `build/motion/dance.npz` | mocap, animation, VMD, dance file |
| `Retarget` | Source motion to `ReferenceMotion`. That direction only. | `core/retarget.py` for the stock dance clip, which needs no Blender | convert, transfer |
| `SmokeTest` | The check of a `PhysicsProxy` in three judged phases, `ZeroGHold`, `Drop` and `RandomAction`, and two that are measured and never judged, `LimpDrop` and `RandomActionFullRange`. | `core/smoke.py`, `sim/smoke.py` (the `SmokeTest` code hash covers these two), judged in `core/smoke_gate.py`, limits in `core/thresholds.py` | sanity check, zero-force test, 空跑 |
| `Blowup` | Any non-finite state, or a `Link` speed above the configured limit. | `core/thresholds.py` | 爆物理, explosion, instability |
| `Penetration` | Overlap between two `Collider`s, or a `Collider` and the ground. Measured on the `PhysicsProxy`. The `SmokeTest`'s `Drop` and `RandomAction` fail a pass-through, a contact deeper than the thinner `Collider`'s full thickness, and a `Penetration`, as a share of the thinner `Collider`'s thickness, over the limit of her regression baseline: the worst over at least five of her own seeds plus the larger of twice their spread and a floor. | `core/smoke.py`, `core/smoke_gate.py`, `core/thresholds.py` | 穿模, clipping |
| `VisualClipping` | Mesh-through-mesh artefacts on the rendered `VisualRig`. `SmokeTest` does not check it. | the clips in `build/report/`, reviewed by eye | 穿模, penetration |
| `Policy` | A trained checkpoint for one task and one `PhysicsProxySpec` hash. | `build/train/` | model, agent, network |
| `ExportedPolicy` | The ONNX or TorchScript form of a `Policy`, with its observation and action spec. | `build/export/` | deployed model |
| `Rollout` | Recorded `Link` poses over time from running a `Policy`. | `core/rollout.py: Rollout` | trajectory, playback, animation |
| `Bake` | `Rollout` to keyframes on the `VisualRig`, from `Link` world orientations. That direction only. | `core/bake.py: plan_bake, bake_checks`, `blender/bake.py` | retarget, apply |
| `SecondaryMotion` | Hair, skirt, sleeve or tail motion computed at render time from the baked animation. Outside the `PhysicsProxy` unless CONTRACT.md promotes it. Built from the `SourceAsset`'s own rigid bodies by MMD Tools. | `blender/bake.py`, judged in `core/secondary.py` | soft body, jiggle physics |
| `StackPin` | Exact versions of Isaac Lab, Isaac Sim, Python, NVIDIA driver, Blender and MMD Tools, the Blender extension intake loads the PMX with. | `stack.toml`, checked by `verify fast` | "latest" |
| `Invariant` | Something that holds in every state, with a test that fails when it does not. | `tests/invariants/` | 尽量保证, "should" |
| `Hard Constraint` | A rule blocked by architecture, types, lint or tests. | `pyproject.toml` (ruff, pyright, import-linter), `tests/` | a rule that exists only in a prompt |

## Ambiguous words (never use these bare)
- **model**: say `VisualRig`, `PhysicsProxy` or `Policy`.
- **skeleton**: say `VisualRig` armature or `PhysicsProxy`.
- **穿模 / clipping**: say `Penetration` (proxy, tested) or `VisualClipping` (render, reviewed by eye).
- **retarget**: say `Retarget` (motion into the proxy) or `Bake` (rollout onto the rig).
- **joint**: a Blender bone is a bone. Only the `PhysicsProxy` has joints.

## System Invariants (核心不变量清单)
- **INV-01**: Every `SourceAsset` matches its hash in `assets/MANIFEST.sha256`.
- **INV-02**: Nothing under `build/` is tracked by git, and all of it can be rebuilt from `SourceAsset`s plus the repo.
- **INV-03**: `core` imports neither `bpy` nor `isaaclab`. `blender` and `sim` do not import each other.
- **INV-04**: Every `PhysicsProxy` file is generated from a validated `PhysicsProxySpec`: positive masses, symmetric positive-definite inertia that satisfies the triangle inequality, lower limit below upper limit, one root, tree topology, non-adjacent `Collider`s disjoint at rest pose.
- **INV-05**: Units, axes and quaternion order cross a boundary only through the typed helpers in `core/units.py`.
- **INV-06**: A `PhysicsProxySpec` change is not done until `SmokeTest` passes.
- **INV-07**: Every fixed `Blowup` or `Penetration` bug has a regression test that replays its spec and seed. A sim regression names the `PhysicsProxySpec` by hash and rebuilds it locally, since C2 keeps it out of git. A static-validation regression uses a synthetic spec.
- **INV-08**: `verify train` stays under 28 GB peak VRAM (sampled through NVML) and within the speed tolerance of the baseline in `perf/history.jsonl`.
- **INV-09**: A `ReferenceMotion`, `Policy` and `Rollout` each carry the hash of the `PhysicsProxySpec` they were built for. A mismatch is a load error.

## Agent Usage Rule
- Use the Canonical Term in code, comments, commits, PRs and task breakdowns.
- When a new core concept appears or two names collide, update this table and its enforcing type or lint first, then continue.
