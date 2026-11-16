"""Wall-clock timing that waits for the GPU, and a record of the machine it ran on."""

from __future__ import annotations

import os
import platform
import statistics
import subprocess
import time
from typing import Callable

import torch


def _sync(device: torch.device) -> None:
    # CUDA calls return before the work is done; without this the clock stops too early.
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn: Callable, device: str | torch.device = "cpu"):
    """Run ``fn`` once. Returns (result, seconds)."""
    device = torch.device(device)
    _sync(device)
    start = time.perf_counter()
    result = fn()
    _sync(device)
    return result, time.perf_counter() - start


def median_time(fn: Callable, device: str | torch.device = "cpu", repeats: int = 5, warmup: int = 1) -> dict:
    """Median of ``repeats`` timed runs after ``warmup`` untimed ones, plus peak GPU memory."""
    device = torch.device(device)
    for _ in range(warmup):
        timed(fn, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = [timed(fn, device)[1] for _ in range(repeats)]
    out = {"median_s": statistics.median(times), "min_s": min(times), "max_s": max(times), "repeats": repeats}
    if device.type == "cuda":
        out["peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
    return out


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
