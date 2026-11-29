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
