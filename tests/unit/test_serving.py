from __future__ import annotations

import pytest

from senior_design_ai_safety.serving import (
    TRANSIENT_STARTUP_MARKERS,
    gpu_memory_utilization,
    is_transient_startup_failure,
)

A100_MIB = 81920
ADA_MIB = 49140


@pytest.mark.parametrize(
    ("gpu_mem_gib", "total_mib", "expected"),
    [
        (12, A100_MIB, 0.1375),  # 11 * 1024 / 81920
        (12, ADA_MIB, 0.2292),  # 11264 / 49140 = 0.22922..., floored
        (30, A100_MIB, 0.3625),  # 29 * 1024 / 81920
        (80, A100_MIB, 0.9875),  # whole GPU minus the margin
    ],
)
def test_gpu_memory_utilization_hand_computed(
    gpu_mem_gib: float, total_mib: int, expected: float
) -> None:
    assert gpu_memory_utilization(gpu_mem_gib, total_mib) == expected


@pytest.mark.parametrize("total_mib", [A100_MIB, ADA_MIB])
@pytest.mark.parametrize("gpu_mem_gib", [1.5, 7.3, 12, 33.3, 47.9])
def test_gpu_memory_utilization_never_exceeds_budget(
    gpu_mem_gib: float, total_mib: int
) -> None:
    if gpu_mem_gib * 1024 > total_mib:
        pytest.skip("budget larger than this GPU")
    util = gpu_memory_utilization(gpu_mem_gib, total_mib)
    assert 0 < util < 1
    assert util * total_mib <= (gpu_mem_gib - 1.0) * 1024


@pytest.mark.parametrize(
    ("gpu_mem_gib", "total_mib"),
    [(1.0, A100_MIB), (0.5, A100_MIB), (81, A100_MIB), (48, ADA_MIB), (8, 0)],
)
def test_gpu_memory_utilization_invalid_budget_raises(
    gpu_mem_gib: float, total_mib: int
) -> None:
    with pytest.raises(ValueError):
        gpu_memory_utilization(gpu_mem_gib, total_mib)


@pytest.mark.parametrize("marker", TRANSIENT_STARTUP_MARKERS)
def test_is_transient_startup_failure_markers_true(marker: str) -> None:
    assert is_transient_startup_failure(f"ERROR x\nValueError: {marker} y\n")


@pytest.mark.parametrize(
    "log",
    [
        "",
        "torch.OutOfMemoryError: CUDA out of memory.",
        "ValueError: No available memory for the cache blocks.",
        "OSError: Qwen/x does not appear to have a file named config.json",
    ],
)
def test_is_transient_startup_failure_config_errors_false(log: str) -> None:
    assert not is_transient_startup_failure(log)
