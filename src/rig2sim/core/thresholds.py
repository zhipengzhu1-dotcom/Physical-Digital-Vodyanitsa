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
DROP_MAX_LIMIT_OVERSHOOT_RAD: Final = math.radians(3)
DROP_MAX_SETTLED_LINK_SPEED_M_S: Final = 0.1
"""SmokeTest, Drop: gravity on, random initial tilt. The settled speed is the mean Link speed
over the last steps of the phase. CONTRACT.md starting values."""

RANDOM_ACTION_MAX_LINK_SPEED_M_S: Final = 12.2
RANDOM_ACTION_MAX_LIMIT_OVERSHOOT_RAD: Final[dict[str, float]] = {
    f"{side}_{dof}": math.radians(degrees)
    for side in ("right", "left")
    for dof, degrees in (
        ("hip_x", 3.1),
        ("ankle_x", 10.9),
        ("ankle_y", 20.5),
        ("ankle_z", 8.8),
    )
}
"""SmokeTest, RandomAction (M3.5): from the stock body (sim/stock_body.py) under the same test at
4096 envs, times 1.25; a DOF not listed may overshoot as much as the Drop allows. Seeds 2, 4, 5
and 6: Link speed 9.4 to 9.8 m/s (a hand), overshoot at most 16.4 deg (an ankle y), 2.4 deg at a
hip x, under 1.5 deg elsewhere. Each pair takes the larger side's, since the body is symmetric.
Seeds 1 and 3 are left out: an untrained Policy built with them targets a shoulder near 180 deg,
where its rotation vector flips, and the arm spins at the 100 rad/s joint velocity cap (3,979 and
73,546 flipped joint-steps, 35 and 44 m/s, shoulders 130 to 287 deg past their limits). Capping
the 3-DOF targets at 175 deg stops it on the PhysicsProxy (build/checks/m35/random-action/
cap_proto.py), so the spin is the task's action mapping meeting the stock's 180 deg limits.
Evidence: build/checks/m35/random-action/stock-ra-4096-s*.json."""
RANDOM_ACTION_PENETRATION_SHARE_OF_SMALLEST_RADIUS: Final = 1.0
"""SmokeTest, RandomAction (M3.5, user): Penetration stays below the smallest Collider radius,
so no Collider passes through another or the ground. The stock body breaks it too: 67 to 91 mm
against its 27.5 mm hand radius, from hands that reach the ground at 4.8 to 6.9 m/s along the
normal, 8 to 12 cm a physics step."""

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

PENETRATION_BASE_M: Final = 0.01
PENETRATION_SPEED_FACTOR: Final = 0.26
"""Penetration rule of the SmokeTest Drop, user decision 1: a contact's depth is at most
PENETRATION_BASE_M, CONTRACT.md's 1 cm, plus this times its approach speed times the physics
step. A body that closes at v sinks up to v dt in one step before PhysX sees the contact.

Fitted to the PhysicsProxy's Drop contacts, 64 envs, seeds 1 to 3, with a 1.25 margin: the
binding contact sinks 30.0 mm at 5.88 m/s, which needs 0.204. The stock humanoid with its knee and
elbow drives authored needs 0.95 (51.3 mm at 2.62 m/s) and breaks this rule on 442 contacts.
Evidence: build/checks/d1/fit.json and penetration-vs-approach.png.

That fit predates M3.5: it took the approach speed as the relative speed, not its part along
the contact normal, and the PhysicsProxy's drives at 57.3 times the published gains. With the
published gains her Drop comes to rest with a hand 23 to 27 mm into the ground, near its 24 mm
radius, at 0.06 to 0.8 m/s, at 4, 8 and 16 position iterations
(build/checks/m35/solver/Drop-*.json), which no speed term describes. Not refitted: a fit to
those contacts would pass them by construction. RandomAction has a depth limit of its own."""
