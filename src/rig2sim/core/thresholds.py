"""Limits the verify tiers gate on. Change one only with evidence, and say why in the commit."""

import math
from typing import Final

MAX_PEAK_VRAM_MIB: Final = 28 * 1024
"""INV-08: `verify train` stays under 28 GB. Compared with whole-device usage, which is what
NVML reports under Windows WDDM, so other programs on the GPU count against it."""

BASELINE_RUNS: Final = 5
"""INV-08: a speed baseline is the median of this many runs of one measurement at one StackPin.
One run is not enough: the first of five stock runs was 3.3% faster than their median."""

SPEED_TOLERANCE: Final = 0.10
"""INV-08: a run may take at most this fraction longer per 1000 training steps than its baseline.

Well above the measured spread: five 4096-env stock runs on 2026-11-29 took 37.89 to 40.55 s
per 1000 steps, median 39.99, the slowest 1.4% above the median (perf/history.jsonl)."""

QUIET_MAX_GPU_UTILISATION: Final = 30.0
"""Percent. `verify train` reads the mean GPU utilisation over the seconds before launch. Above
this the machine is not quiet: the PerfRecord is marked noisy and its speed is not judged.

The five runs behind the first baseline started at 13 to 19%, and ten three-second windows on
the same desktop read 16 to 21%. The speed tolerance is only known to hold in that state."""

QUIET_MAX_VRAM_IN_USE_MIB: Final = 8 * 1024
"""Whole-device memory other programs may hold before launch for the machine to count as quiet.
The runs behind the first baseline started with 5,469 to 5,762 MiB in use."""

MIN_UPRIGHT_UNDER_PUSHES: Final = 0.8
"""CONTRACT.md M4 Done-when: share of the evaluation envs a Policy keeps upright for 10 s under
pushes (core/evaluation.py)."""

EXPORT_ACTION_TOLERANCE: Final = 1e-4
"""Largest absolute action difference allowed between an ExportedPolicy and its Policy."""

EXPORT_MISMATCH_WEIGHT_SCALE: Final = 1.01
"""The mismatched Policy that the parity check must refuse: every weight scaled by this.
Measured on the stock Policy: it differs from the ExportedPolicy by 2.8e-2, the Policy itself
by 3.6e-7."""

CLIP_SUBJECT_MIN_CHANGE: Final = 16
"""Out of 255. A pixel belongs to the moving subject of a clip when it differs from the still
background by more than this."""

CLIP_SUBJECT_MIN_FRAME_FRACTION: Final = 0.001
CLIP_SUBJECT_MAX_FRAME_FRACTION: Final = 0.25
"""A frame shows a subject when the moving pixels are between these shares of the frame.
Measured on two 1280x720 stock clips: with the humanoid in view they are 0.20% of the frame at
the least and 0.34% in the median frame, with it almost out of view 0.05% in the median frame,
and a blank first frame differs in 99%."""

CLIP_BORDER_FRACTION: Final = 0.05
CLIP_MAX_SUBJECT_SHARE_IN_BORDER: Final = 0.25
"""A subject is clear of the frame border when at most this share of its pixels lies in the
outer band, which is CLIP_BORDER_FRACTION of the frame on each side. Measured on the same two
clips: under 1% with the humanoid in mid-frame, 63% in the median frame with it cut off."""

CLIP_MIN_FRAMED_FRACTION: Final = 0.9
"""Share of the frames looked at that must show the subject clear of the border."""

STANDING_HEIGHT_RANGE_M: Final = (1.2, 2.2)
"""Intake: how tall a standing VisualRig may be, from the ground plane to the top of its mesh.
A guess at how tall a humanoid can be, there to catch a wrong unit or up axis:
a PMX left in MMD units stands near 20, and one left Y-up measures its depth instead."""

SYMMETRY_TOLERANCE_M: Final = 0.001
"""Intake: how far a CanonicalJoint may sit from the mirror image of the one on the other side,
and a centre-line joint from the centre plane."""

GROUND_TOLERANCE_M: Final = 0.01
"""Intake: how far the lowest vertex of each foot may be from the ground plane at rest. The
same 1 cm that CONTRACT.md allows a foot or a Collider to sink."""

INERTIA_TOLERANCE: Final = 1e-6
"""INV-04: how far (I1 + I2 - I3) / I3 may fall below zero from rounding before the triangle
inequality counts as broken. A thin rod or a flat plate sits on the bound."""

ONE_SIDED_RANGE_TOLERANCE_RAD: Final = math.radians(5)
"""Static validation: the near end of a knee or elbow range lies within this of zero. The stock
humanoid's are exactly zero: knees 0 to 160 deg, elbows -160 to 0 deg."""

DIRECTION_CHECK_ANGLE_RAD: Final = math.radians(30)
"""Static validation: how far the direction checks flex a knee or an elbow."""

ZERO_G_MAX_LINK_SPEED_M_S: Final = 0.05
ZERO_G_MAX_JOINT_DRIFT_RAD: Final = math.radians(0.5)
"""SmokeTest, ZeroGHold: gravity off, PD at the rest pose. CONTRACT.md starting values."""

DROP_MAX_LINK_SPEED_M_S: Final = 20.0
DROP_MAX_SETTLED_LINK_SPEED_M_S: Final = 0.1
"""SmokeTest, Drop: gravity on, random initial tilt. The settled speed is the mean Link speed
over the last steps of the phase. CONTRACT.md starting values."""

RANDOM_ACTION_MAX_LINK_SPEED_M_S: Final = 12.2
"""SmokeTest, RandomAction: the speed cap, from the stock body (sim/stock_body.py) under the same
test at 4096 envs, times 1.25, before the action clip, the 3-DOF target cap and the gear limits:
seeds 2, 4, 5 and 6 reached 9.4 to 9.8 m/s, a hand. Seeds 1 and 3 were left out, since an untrained
Policy built with them spun a shoulder through the rotation-vector flip, which the target cap now
stops. Kept as an absolute limit by the user's decision of 2026-11-30.
Evidence: build/checks/m35/random-action/stock-ra-4096-s*.json."""

SMOKE_BASELINE_SEEDS: Final = 5
"""SmokeTest, Drop and RandomAction (user, 2026-11-30, decision 2): a regression baseline holds
the PhysicsProxy's own results on at least this many seeds. `verify sim --baseline` runs seeds 1
to this."""

SMOKE_BASELINE_SPREAD_FACTOR: Final = 2.0
"""SmokeTest, Drop and RandomAction (user, 2026-11-30, decision 2): a run fails when its
Penetration, as a share of the thinner Collider's thickness, or its largest limit overshoot, is
over its regression baseline's worst plus a tolerance: the larger of this times the baseline's
spread, the largest minus the smallest over the baseline's seeds, and the metric's floor below
(user, 2026-11-30, answers 1 and 2). About twice the measured spread, as the speed tolerance sits
above the spread of the speed baseline.

It replaces 1.25 times the stock body's value on the same test and seed, which was narrower than
the stock body's own spread: its Drop overshoot read 2.37, 0.44 and 0.35 deg on seeds 1 to 3, its
RandomAction Penetration 21.0, 30.8 and 16.8 mm (perf/stock-smoke.jsonl at 5796da6). Absolute
limits come first: no Blowup, the phase's speed cap, and no Collider deeper into another, or into
the ground, than its own full thickness."""

SMOKE_BASELINE_PENETRATION_FLOOR: Final = 0.05
SMOKE_BASELINE_OVERSHOOT_FLOOR_RAD: Final = math.radians(0.5)
"""The smallest regression tolerance (user, 2026-11-30, answer 1), so a metric whose baseline
seeds happen to agree does not fail on any change at all. Guessed. The Penetration floor is 5% of
the thinner Collider's thickness, 2.4 mm on her shins and 7.9 mm on her torso. The overshoot floor
is the angle ZeroGHold allows a joint to drift. Neither binds on her first baseline: twice its
spread is 0.170 and 0.670 of a thickness and 2.26 and 2.65 deg on Drop and RandomAction
(build/sim/20261130T063831Z)."""

ROLLOUT_PENETRATION_TOLERANCE: Final = SMOKE_BASELINE_PENETRATION_FLOOR
"""M5, a Rollout's Penetration (user, 2026-11-30): replayed from the Rollout's Link poses, two
non-adjacent Colliders fail only when they overlap deeper than this share of the thinner one's full
thickness, the configured Penetration tolerance of the SmokeTest. PhysX lets touching Colliders
overlap by a hair: run 4's Bake Rollout put the two feet into each other at frame 141 by less
than the 0.1 mm its log rounds to, and the check failed it with no tolerance at all
(build/checks/d1-tracking/verify-bake-tracking.log). The ReferenceMotion, built kinematically,
keeps no tolerance."""

UPRIGHT_MAX_TILT_RAD: Final = math.radians(60)
"""M4 and M5: how far the reference body's up axis may tip from the world's while an env counts as
upright, besides keeping it at or above the task's termination height. A torso upside down keeps
its origin at 0.50 to 0.55 m, above the 0.5 m termination height, so height alone took a body
lying on its head for upright: of run 5's envs upright by height, 5, 31, 30 and 81 tipped past
90 deg over the dance and the ending, without and with pushes (build/checks/closing/tilt/). The
others tipped no further than 48.5 deg, but for 3 of 1012 between 60 and 90, and the
ReferenceMotion's torso tips at most 33.7 deg. 60 deg lies in that gap."""

FK_MAX_POSITION_ERROR_M: Final = 1e-4
FK_MAX_ANGLE_ERROR_RAD: Final = math.radians(0.01)
"""M3: how far core forward kinematics may place a Link from where PhysX does, on random poses.
Measured on the PhysicsProxy, 256 poses with 3-DOF joints turned up to 261 deg: 3.9e-6 m and
1.6e-6 rad, the float32 PhysX holds poses in. These limits leave about 25 and 100 times that."""

MOTION_LIMIT_TOLERANCE_RAD: Final = 1e-6
"""M3: a ReferenceMotion value may pass a joint limit by this much, the float32 rounding of a
value clamped to the limit."""
MOTION_VELOCITY_TOLERANCE: Final = 1e-3
"""M3: rad/s or m/s a stored velocity may differ from the finite differences of the stored
positions. The file holds float32; a velocity in degrees, or one frame off, differs by more than
0.1 here."""
MOTION_STEP_EXCESS_RAD: Final = math.radians(5)
"""M3: how much further a joint of the ReferenceMotion may turn between two frames than the
same joint of the stock clip at its largest. Guessed. A knee that the foot-contact correction
switched on in one frame jumped 32 deg where the stock's largest step is 11.4 deg."""
MOTION_DIRECTION_TOLERANCE_RAD: Final = math.radians(0.5)
"""M3: how far a limb segment of the ReferenceMotion may point from the stock clip's segment in
the same frame. The two share DOF values and zero pose, so they agree to the stock clip's own
consistency: its body rotations match its DOF values within 0.05 deg."""
MOTION_FOOT_CONTACT_DIRECTION_TOLERANCE_RAD: Final = math.radians(20)
"""M3: in a frame where the leg IK turned a hip, knee or ankle to set a foot down, how far that
leg's thigh and shin may point from the stock clip's. Foot contact wins over direction (user,
2026-11-29). Measured on the ReferenceMotion of the stock dance clip, 734 such segment-frames:
median 2.5, p90 8.6, p99 12.8, largest 15.8 deg (right shin, frame 214); times 1.25, rounded up.
Evidence: build/checks/m35/housekeeping/measure.py."""
MOTION_ROOT_STEP_MARGIN_M: Final = 0.005
"""M3: how much further the ReferenceMotion's root may move between two frames than the stock
clip's root at its largest. Guessed. Her largest step is 38.9 mm against the stock's 39.8 mm; a
root height that jumped with foot contact would add centimetres in one frame."""

BAKE_REST_POSITION_TOLERANCE_M: Final = 1e-4
BAKE_REST_ANGLE_TOLERANCE_RAD: Final = math.radians(0.01)
"""M5 (user, 2026-11-30): baking the PhysX rest frame, the default joint positions at the default
root pose, must put every bone of the VisualRig within this of its rest pose. The same limits as
forward kinematics, FK_MAX_POSITION_ERROR_M and FK_MAX_ANGLE_ERROR_RAD: PhysX holds the rest frame
in float32, within 6.8e-7 m and 4.5e-5 deg of the spec's rest poses (build/checks/m5/rollout).
The same limits judge a key read back from Blender, and a bone that copies another (a D bone)
against the bone it copies."""
BAKE_DIRECTION_TOLERANCE_RAD: Final = MOTION_DIRECTION_TOLERANCE_RAD
"""M5 (user, 2026-11-30): how far a limb segment of the VisualRig may point from the same segment
of the Rollout in any frame. M3's limit for a ReferenceMotion's segments against the stock
clip's."""
CONTACT_SOLE_HEIGHT_M: Final = 0.002
"""M5: a frame is a contact frame for a foot when its sole on the PhysicsProxy is at most this far
above the ground. Guessed: in the M4 Rollout a foot that stands sits within 0.2 mm of the ground
(the 5th to 75th percentiles of 600 sole heights, -0.2 to 0.0 mm), so one 2 mm up is lifting."""
SECONDARY_LIMIT_MARGIN_M: Final = 0.01
"""M5 (user, 2026-11-30): a SecondaryMotion chain explodes when a joint of its rigid bodies holds
them this much further apart than its own linear limits allow (core/secondary.py). Guessed before
measuring: half the 2 cm pass-through depth, about a hair body's radius."""
SECONDARY_LIMIT_MARGIN_RAD: Final = math.radians(10)
"""M5 (user, 2026-11-30): or turns them this much further than its own angular limits allow.
Guessed before measuring, a round angle."""
SECONDARY_MAX_SPEED_M_S: Final = 20.0
"""M5: or when one of its rigid bodies moves faster than this. Guessed, the Drop phase's Link speed
cap, DROP_MAX_LINK_SPEED_M_S."""
SECONDARY_PASS_THROUGH_M: Final = 0.02
"""M5: a chain passes through the body when the centre of one of its rigid bodies goes this much
deeper into a PhysicsProxy Collider than it sat at rest. Guessed, about a hair body's radius.
Reported, not failed: the Colliders only approximate the body."""
