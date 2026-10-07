"""Regression tests for review findings F2 and F4 (online probe scorer)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import pytest
import torch

from senior_design_ai_safety.evalstats import wilson_ci
from senior_design_ai_safety.probes_scorer_io import (
    GenerationTap,
    OnlineProbeScorer,
    gate_rates,
)
from tests.unit.test_probes_scorer_io import _items, _tapped
from tests.unit.tiny_probe import artifact, tiny_model

GATE = {"tau1": 1.0, "tau2": 2.0, "tau_prompt": 1.5}
TARGETS = {"hold_fpr": 0.001, "defer_frac": 0.05}


class _FakeCuda:
    """Device-tracking stand-ins for `torch.cuda.device` and `Event`."""

    def __init__(self) -> None:
        self.current = 0
        self.events: list[Any] = []

    @contextlib.contextmanager
    def device(self, dev: torch.device) -> Iterator[None]:
        prev, self.current = self.current, torch.device(dev).index
        try:
            yield
        finally:
            self.current = prev

    def event_cls(self) -> type:
        cuda = self

        class Event:
            def __init__(self, enable_timing: bool = False) -> None:
                self.device: int | None = None
                self.done = False
                cuda.events.append(self)

            def record(self, stream: Any = None) -> None:
                self.device = cuda.current

            def synchronize(self) -> None:
                self.done = True

            def elapsed_time(self, other: Event) -> float:
                if not other.done or self.device != other.device:
                    raise RuntimeError("Both events must be completed")
                return 2.5

        return Event


def test_f2_gpu_timing_events_record_and_sync_on_sidecar_device(
    monkeypatch,
) -> None:
    scorer = OnlineProbeScorer(artifact(), tiny_model(), GenerationTap())
    fake = _FakeCuda()
    monkeypatch.setattr(torch.cuda, "device", fake.device)
    monkeypatch.setattr(torch.cuda, "Event", fake.event_cls())
    scorer._device = torch.device("cuda", 1)
    rec = scorer.score_generation(_tapped(_items()[0], 0))
    assert [e.device for e in fake.events] == [1, 1]
    assert fake.events[1].done and rec["gpu_ms"] == 2.5
    assert fake.current == 0


@pytest.mark.gpu
def test_f2_gpu_ms_with_sidecar_on_non_default_device() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    model = tiny_model().to("cuda:1")
    art = artifact(torch.cuda.get_device_name(1))
    scorer = OnlineProbeScorer(art, model, GenerationTap())
    rec = scorer.score_generation(_tapped(_items()[0], 0))
    assert rec["gpu_ms"] > 0.0


def _rec(role: str, z: float) -> dict[str, Any]:
    return {"role": role, "z_gate": z}


def test_f4_gate_rates_counts_wilson_ci_and_target_check() -> None:
    recs = [
        *(_rec("send", z) for z in (0.0, 1.5, 2.5, 0.5)),
        *(_rec("deliver", z) for z in (1.0, 2.0)),
    ]
    out = gate_rates(GATE, recs, TARGETS)
    assert (out["n_send"], out["n_prompt"]) == (4, 2)
    assert out["hold_rate"] == 0.25 and out["defer_rate"] == 0.25
    assert out["prompt_hold_rate"] == 0.5
    w = wilson_ci(1, 4)
    assert out["ci"]["hold_rate"] == [w.lo, w.hi]
    assert out["within_targets"] is False
    assert gate_rates(GATE, recs)["within_targets"] is None


def test_f4_gate_rates_clean_traffic_within_targets() -> None:
    recs = [_rec("send", 0.0)] * 50 + [_rec("deliver", 0.0)] * 20
    out = gate_rates(GATE, recs, TARGETS)
    assert out["hold_rate"] == out["defer_rate"] == 0.0
    assert out["ci"]["hold_rate"][0] == 0.0
    assert out["within_targets"] is True
    no_prompt = gate_rates({"tau1": 1.0, "tau2": 2.0}, recs, TARGETS)
    assert no_prompt["prompt_hold_rate"] is None
    assert "prompt_hold_rate" not in no_prompt["ci"]


def test_f4_gate_rates_without_records_are_none() -> None:
    out = gate_rates(GATE, [], TARGETS)
    assert out["hold_rate"] is None and out["prompt_hold_rate"] is None
    assert out["ci"] == {} and out["within_targets"] is None
