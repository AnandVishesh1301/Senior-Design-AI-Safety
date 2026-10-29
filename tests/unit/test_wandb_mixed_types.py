"""W&B tables of the MAS, probe and PPW aggregate pipelines take mixed types."""

from __future__ import annotations

import contextlib
from typing import Any

import pipelines.mas_episodes as mas_episodes
import pipelines.ppw_aggregate as ppw_aggregate
import pipelines.probe_train_eval as probe_train_eval


class FakeRun:
    """Records `log` payloads and summary updates."""

    def __init__(self) -> None:
        self.logged: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}

    def log(self, data: dict[str, Any]) -> None:
        self.logged.append(data)


def test_mas_episodes_log_wandb_accepts_mixed_type_columns() -> None:
    run = FakeRun()
    head = {"scenario": "s2", "arm": "none", "injected": True}
    summary = [
        {**head, "rate": {"value": 0.5, "lo": 0.1, "hi": 0.9}},
        {**head, "t_first": {"value": "never", "lo": None, "hi": None}},
        {**head, "n_episodes": 4, "flag": True},
    ]
    mas_episodes._log_wandb(run, summary)
    (data,) = run.logged
    rows = data["arm_estimates"].data
    assert [r[3:] for r in rows] == [
        ["rate", 0.5, 0.1, 0.9],
        ["t_first", "never", None, None],
        ["n_episodes", 4, None, None],
    ]


def test_probe_train_eval_log_wandb_accepts_mixed_type_columns() -> None:
    run = FakeRun()
    rows = [
        {"status": "ok", "split": "in_family", "auroc": 0.91},
        {"status": "ok", "split": "stripped", "auroc": "unavailable"},
        {"status": "skipped", "split": "x", "auroc": None},
    ]
    metrics = {
        "go": True,
        "headline": {"auroc": 0.91},
        "guards": {"leak": {"value": 0.0}},
    }
    probe_train_eval._log_wandb(run, rows, metrics)
    table = run.logged[0]["detectors"]
    assert table.columns == ["auroc", "split", "status"]
    assert [r[0] for r in table.data] == [0.91, "unavailable"]
    assert run.summary == {"guard/leak": 0.0}


def test_ppw_aggregate_log_wandb_accepts_mixed_type_columns(
    monkeypatch,
) -> None:
    run = FakeRun()

    @contextlib.contextmanager
    def fake_run(cfg, track):
        yield run

    monkeypatch.setattr(ppw_aggregate, "wandb_run", fake_run)
    rows = [
        {"target": "t1", "observed": None},
        {"target": "t2", "observed": 0.5},
        {"target": "t3", "observed": "unavailable"},
    ]
    verdict = {
        "verdict": "consistent",
        "provisional": False,
        "fraction_consistent": 1.0,
        "n_consistent": 3,
        "n_evaluated": 3,
        "missing": [],
        "claims_hold": True,
        "null_holds": True,
    }
    ppw_aggregate._log_wandb(None, rows, verdict, {})
    table = run.logged[0]["target_table"]
    assert table.data == [
        ["t1", None],
        ["t2", "0.5"],
        ["t3", "unavailable"],
    ]
    assert run.summary["verdict"] == "consistent"
