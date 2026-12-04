"""Sizing and failure classification for vLLM servers on shared lab GPUs.

vLLM v0.30.0 requests `gpu_memory_utilization x total` bytes and refuses
to start when less is free (`vllm/v1/worker/utils.py::request_memory`).
Its CUDA context is created before that check, outside the budget.
"""

from __future__ import annotations

import math

CONTEXT_MARGIN_GIB = 1.0

# Log lines of startup failures caused by other processes or a port race,
# not by this job's config: retried by labkit (exit 75).
TRANSIENT_STARTUP_MARKERS = (
    "is less than desired GPU memory utilization",
    "Error in memory profiling",
    "Address already in use",
)


def gpu_memory_utilization(
    gpu_mem_gib: float,
    total_mib: int,
    margin_gib: float = CONTEXT_MARGIN_GIB,
) -> float:
    """Return `--gpu-memory-utilization` that keeps vLLM within a budget.

    Args:
        gpu_mem_gib: Per-GPU budget of the whole server process (the
            run-set's `gpu_mem_gb`, GiB as labkit counts it).
        total_mib: Total memory of the GPU in MiB (nvidia-smi).
        margin_gib: Budget held back for the CUDA context.

    Returns:
        Fraction in (0, 1), rounded down to 4 decimals.
    """
    if total_mib <= 0:
        raise ValueError(f"total_mib must be > 0, got {total_mib}")
    if gpu_mem_gib <= margin_gib:
        raise ValueError(
            f"gpu_mem_gb={gpu_mem_gib} must exceed the {margin_gib} GiB "
            "CUDA-context margin"
        )
    if gpu_mem_gib * 1024 > total_mib:
        raise ValueError(
            f"gpu_mem_gb={gpu_mem_gib} exceeds the GPU's {total_mib} MiB"
        )
    budget_mib = (gpu_mem_gib - margin_gib) * 1024
    return math.floor(budget_mib / total_mib * 1e4) / 1e4


def is_transient_startup_failure(log_text: str) -> bool:
    """True if a failed server start should be retried, not fixed."""
    return any(m in log_text for m in TRANSIENT_STARTUP_MARKERS)
