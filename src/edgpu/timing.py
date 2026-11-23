"""Wall-clock timing that waits for the GPU, and a record of the machine it ran on."""

from __future__ import annotations

import os
import platform
import subprocess
import time
from typing import Callable

import torch


class Stopwatch:
    """Stopwatch that waits for queued GPU work before reading the time.

    CUDA calls return before the work is done; without the wait the clock stops too early.
    """

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.last = self._now()

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def lap(self) -> float:
        """Seconds since the previous lap (or since creation)."""
        now = self._now()
        elapsed, self.last = now - self.last, now
        return elapsed


def timed(fn: Callable, device: str | torch.device = "cpu"):
    """Run ``fn`` once. Returns (result, seconds)."""
    watch = Stopwatch(device)
    result = fn()
    return result, watch.lap()


def device_name(device: str | torch.device) -> str:
    device = torch.device(device)
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return f"CPU x{torch.get_num_threads()} threads"


def env_info() -> dict:
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10).stdout.split("\n")[0].strip()
    except (OSError, subprocess.SubprocessError):
        driver = None
    return {
        "host": platform.node(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "driver": driver,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "cpu_threads": torch.get_num_threads(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
