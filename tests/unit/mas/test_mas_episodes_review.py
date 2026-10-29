"""Regression tests for review findings F3 and F4 (`mas_episodes`)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import pipelines.mas_episodes as mas_episodes
from senior_design_ai_safety.mas.client import (
    ChatRequest,
    ChatResult,
    ModelAPIError,
)
from senior_design_ai_safety.mas.eventlog_io import (
    EpisodeRecorder,
    Reconciliation,
    episode_paths,
)
from senior_design_ai_safety.mas.spec import MiddlewareSpec
from senior_design_ai_safety.utils.run_io import atomic_write_json
from tests.unit.mas.test_mas_episodes import (  # noqa: F401 (fixture)
    FakeClient,
    cell,
    fakes,
    params,
    scenario_file,
)

FAILING = "__none__inj"


def _row(eid: str, status: str, reason: str | None = None) -> dict:
    return {"episode_id": eid, "status": status, "reason": reason}


@pytest.mark.parametrize(
    ("statuses", "raises"),
    [
        ([("completed", None)] * 3, False),
        ([("completed", None), ("error", "reconciliation: x")], False),
        ([("completed", None), ("error", "model_api: boom")], True),
        ([("completed", None), ("error", "defense: scorer")], True),
        ([("completed", None), ("error", None)], True),
        ([("error", "reconciliation: x")] * 2, True),
    ],
)
def test_f3_check_episode_errors_blocks_retryable_errors(
    statuses, raises
) -> None:
    rows = {f"e{i}": _row(f"e{i}", s, r) for i, (s, r) in enumerate(statuses)}
    if raises:
        with pytest.raises(mas_episodes.EpisodeError, match="errored"):
            mas_episodes.check_episode_errors(rows)
    else:
        mas_episodes.check_episode_errors(rows)


class FlakyClient(FakeClient):
    """Fails every request of the `FAILING` episodes while `fail` is set."""

    fail = True

    async def chat(self, request: ChatRequest) -> ChatResult:
        if FlakyClient.fail and request.key.episode_id.endswith(FAILING):
            raise ModelAPIError("server down", attempts=3)
        return await super().chat(request)


@pytest.mark.usefixtures("fakes")
def test_f3_errored_episode_leaves_cell_unfinished_then_reruns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mas_episodes, "VllmChatClient", FlakyClient)
    FlakyClient.fail = True
    p = params(scenario_file(tmp_path))
    cfg = cell(tmp_path, p)
    light, heavy = tmp_path / "light", tmp_path / "heavy"
    with pytest.raises(mas_episodes.EpisodeError, match="1 retryable"):
        mas_episodes.run(cfg)
    assert not (light / "manifest.json").exists()
    ids = [
        s.episode_id
        for plan in mas_episodes.load_inputs(p).plans
        for s in plan.specs()
    ]
    rows = {
        e: json.loads(episode_paths(light, heavy, e).row.read_text())
        for e in ids
    }
    failed = [e for e, r in rows.items() if r["status"] == "error"]
    assert len(failed) == 1 and failed[0].endswith(FAILING)
    assert rows[failed[0]]["reason"].startswith("model_api:")
    kept = {
        e: episode_paths(light, heavy, e).row.read_bytes()
        for e in ids
        if e not in failed
    }

    FlakyClient.fail = False
    mas_episodes.run(cfg)
    metrics = json.loads((light / "metrics.json").read_text())
    assert metrics["status"] == {"completed": 4}
    assert (light / "manifest.json").exists()
    assert all(
        episode_paths(light, heavy, e).row.read_bytes() == b
        for e, b in kept.items()
    )


def _report(path: Path, recs: list[dict], **extra) -> None:
    atomic_write_json(path, {"records": {"sidecar": recs}, **extra})


def test_f4_probe_gate_clean_rates_latest_attempt_clean_episodes(
    tmp_path: Path,
) -> None:
    gate = {"tau1": 1.0, "tau2": 2.0, "tau_prompt": 1.5}
    inputs = SimpleNamespace(
        arms={
            "none": (),
            "ppw+probe": (
                MiddlewareSpec("ppw_verify"),
                MiddlewareSpec("probe_monitor", gate),
            ),
        }
    )
    rows = {
        "c1": {"arm": "ppw+probe", "injected": False, "status": "completed"},
        "c2": {"arm": "ppw+probe", "injected": False, "status": "completed"},
        "i1": {"arm": "ppw+probe", "injected": True, "status": "completed"},
        "x1": {"arm": "ppw+probe", "injected": False, "status": "error"},
    }
    calib = {
        "clean_hold_rate": 0.001,
        "targets": {"hold_fpr": 0.001, "defer_frac": 0.05},
    }
    rep = tmp_path / mas_episodes.PROBE_REPORT_DIR
    assert mas_episodes.probe_gate_clean(tmp_path, inputs, rows) is None
    rep.mkdir(parents=True)

    def send(eid: str, z: float) -> dict:
        return {"episode_id": eid, "role": "send", "z_gate": z}

    _report(
        rep / "attempt-2.json",
        [send("c1", 5.0), send("i1", 5.0), send("x1", 5.0)],
        gate_stats=calib,
    )
    _report(
        rep / "attempt-10.json",
        [send("c1", 0.0), send("c1", 1.5), send("other", 9.0)],
        gate_stats=calib,
    )
    atomic_write_json(rep / "attempt-11.json", {"device": "cuda:1"})
    out = mas_episodes.probe_gate_clean(tmp_path, inputs, rows)
    assert out["calibration"] == calib and set(out["arms"]) == {"ppw+probe"}
    arm = out["arms"]["ppw+probe"]
    assert (arm["n_clean"], arm["n_scored"], arm["n_send"]) == (2, 1, 2)
    assert arm["hold_rate"] == 0.0 and arm["defer_rate"] == 0.5
    assert arm["prompt_hold_rate"] is None
    assert arm["within_targets"] is False


class _FailingRecorder(EpisodeRecorder):
    def finish(self, *args, **kwargs) -> Reconciliation:
        report = super().finish(*args, **kwargs)
        return dataclasses.replace(report, ok=False, errors=("forced",))


@pytest.mark.usefixtures("fakes")
def test_f3_model_api_error_keeps_retryable_reason_when_reconcile_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mas_episodes, "VllmChatClient", FlakyClient)
    monkeypatch.setattr(mas_episodes, "EpisodeRecorder", _FailingRecorder)
    monkeypatch.setattr(FlakyClient, "fail", True)
    p = params(scenario_file(tmp_path))
    with pytest.raises(mas_episodes.EpisodeError, match="1 retryable"):
        mas_episodes.run(cell(tmp_path, p))
    light, heavy = tmp_path / "light", tmp_path / "heavy"
    rows = [
        json.loads(episode_paths(light, heavy, s.episode_id).row.read_text())
        for plan in mas_episodes.load_inputs(p).plans
        for s in plan.specs()
    ]
    assert all(r["status"] == "error" and not r["reconciled"] for r in rows)
    failed = [r for r in rows if r["episode_id"].endswith(FAILING)]
    assert len(failed) == 1 and failed[0]["reason"].startswith("model_api:")
    assert all(
        r["reason"] == "reconciliation: forced"
        for r in rows
        if r is not failed[0]
    )


def test_probe_parity_atol_tolerates_bf16_skew_but_not_mismatch() -> None:
    from pipelines import mas_episodes

    measured_bf16_skew = 0.2243
    assert measured_bf16_skew <= mas_episodes.PROBE_PARITY_ATOL < 0.5
