"""Limits the verify tiers gate on. Change one only with evidence, and say why in the commit."""

from typing import Final

MAX_PEAK_VRAM_MIB: Final = 28 * 1024
"""INV-08: `verify train` stays under 28 GB. Compared with whole-device usage, which is what
NVML reports under Windows WDDM, so other programs on the GPU count against it."""

SPEED_TOLERANCE: Final = 0.10
"""INV-08: a run may take at most this fraction longer per 1000 training steps than its baseline.

About twice the measured run-to-run spread: five 4096-env stock runs on 2026-11-29 took 37.89
to 40.55 s per 1000 steps, the slowest 4.8% slower than the first (perf/history.jsonl)."""

EXPORT_ACTION_TOLERANCE: Final = 1e-4
"""Largest absolute action difference allowed between an ExportedPolicy and its Policy."""
