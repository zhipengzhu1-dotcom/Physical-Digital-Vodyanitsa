"""GPU facts and VRAM sampling through NVML. The one module that touches the untyped pynvml."""

# pynvml ships no type information, so its values are converted to plain types on the way out.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import threading
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import pynvml

_MIB = 1024 * 1024


@dataclass(frozen=True)
class Gpu:
    name: str
    driver: str
    total_mib: int


def read_gpu() -> Gpu | None:
    """GPU 0 and its driver, or None when this host has no working NVIDIA driver."""
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return Gpu(
            name=str(pynvml.nvmlDeviceGetName(handle)),
            driver=str(pynvml.nvmlSystemGetDriverVersion()),
            total_mib=int(pynvml.nvmlDeviceGetMemoryInfo(handle).total) // _MIB,
        )
    finally:
        pynvml.nvmlShutdown()


class VramSampler:
    """Samples whole-device memory use of GPU 0 while a block runs.

    Under Windows WDDM, NVML reports no per-process memory, so the reading includes every
    program on the GPU. `pre_launch_mib` records what was already in use.
    """

    def __init__(self, interval_s: float = 0.2) -> None:
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample_until_stopped, daemon=True)
        self._error: pynvml.NVMLError | None = None
        self.pre_launch_mib = 0
        self.peak_mib = 0
        self.samples = 0

    def __enter__(self) -> Self:
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.pre_launch_mib = self._used_mib()
        self.peak_mib = self.pre_launch_mib
        self.samples = 1
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()
        pynvml.nvmlShutdown()
        if self._error is not None and exc is None:
            raise self._error

    def _used_mib(self) -> int:
        return int(pynvml.nvmlDeviceGetMemoryInfo(self._handle).used) // _MIB

    def _sample_until_stopped(self) -> None:
        while not self._stop.wait(self._interval_s):
            try:
                used = self._used_mib()
            except pynvml.NVMLError as error:
                self._error = error
                return
            self.peak_mib = max(self.peak_mib, used)
            self.samples += 1
