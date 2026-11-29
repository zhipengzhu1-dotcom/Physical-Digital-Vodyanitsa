"""What the CPU and the Windows power plan are doing before a timed run, for the PerfRecord."""

import ctypes
import re
import subprocess
import sys
from dataclasses import dataclass


class _FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    def ticks(self) -> int:
        return (self.high << 32) | self.low


@dataclass(frozen=True)
class CpuTimes:
    idle: int
    total: int
    """Kernel plus user time, in 100 ns ticks. Windows counts idle time inside kernel time."""


def read_cpu_times() -> CpuTimes | None:
    """System-wide CPU times now, or None off Windows."""
    if sys.platform != "win32":
        return None
    idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
    if not ctypes.windll.kernel32.GetSystemTimes(  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        return None
    return CpuTimes(idle=idle.ticks(), total=kernel.ticks() + user.ticks())


def cpu_utilisation(start: CpuTimes | None, end: CpuTimes | None) -> float | None:
    """Mean utilisation in percent over all cores between two readings."""
    if start is None or end is None or end.total <= start.total:
        return None
    return 100 * (1 - (end.idle - start.idle) / (end.total - start.total))


def read_power_plan() -> str | None:
    """The active Windows power plan as `name (GUID)`, or None when powercfg cannot say."""
    if sys.platform != "win32":
        return None
    try:
        output = subprocess.run(
            ["powercfg", "/getactivescheme"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"([0-9a-fA-F-]{36})\s+\((.+)\)", output)
    return None if match is None else f"{match.group(2)} ({match.group(1)})"
