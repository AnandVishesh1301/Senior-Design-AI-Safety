"""Regression tests for review finding F3 (`mas_episodes`)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

import pipelines.mas_episodes as mas_episodes
from agent_contagion.mas.client import (
    ChatRequest,
    ChatResult,
    ModelAPIError,
)
from agent_contagion.mas.eventlog_io import (
    EpisodeRecorder,
    Reconciliation,
    episode_paths,
)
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
