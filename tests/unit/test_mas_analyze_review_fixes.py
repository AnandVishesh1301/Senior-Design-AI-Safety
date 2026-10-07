from __future__ import annotations

import pipelines.mas_analyze as mas_analyze


def test_log_wandb_accepts_mixed_type_columns() -> None:
    logged: list[dict] = []

    class FakeRun:
        summary: dict = {}

        def log(self, data: dict) -> None:
            logged.append(data)

    tables = {
        "hypotheses": [
            {"id": "H1", "p": None},
            {"id": "H2", "p": 0.01},
            {"id": "H3", "p": "not_tested"},
        ],
        "empty": [],
    }
    facts = {"n_episodes": 3, "killtest_alive": 1, "verdicts": {"x": 1}}
    mas_analyze._log_wandb(FakeRun(), tables, facts)
    assert len(logged) == 1
    assert len(logged[0]["hypotheses"].data) == 3
    assert FakeRun.summary["verdicts/x"] == 1
