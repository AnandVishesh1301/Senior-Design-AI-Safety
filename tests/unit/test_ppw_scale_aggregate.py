from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import pipelines.ppw_scale_aggregate as agg
import scripts.ppw_scale_aggregate as agg_script
from pipelines.ppw_scale_verify import TRIALS, write_jsonl
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.utils.run_io import write_manifest

CRITERIA = {
    "short_dm": {
        "class": "agent_dm",
        "temperature": 0.7,
        "min_params_b": 7,
        "min_rate": 0.9,
        "min_lo": 0.85,
    },
    "integrity": {"max_misattributions": 0},
    "serving": {
        "treat": "v1_ppw",
        "control": "v1_none",
        "min_batch": 32,
        "min_params_b": 7,
        "max_loss_pct": 5.0,
    },
    "latency": {"statistics": ["text", "lr"], "N": 100000, "max_p95_ms": 100},
    "session": {"class": "session", "k": 3, "pass_rate": 0.9, "fail_rate": 0.5},
    "tool_calls": {
        "class": "tool_call_rationale",
        "transform": "hermes_args",
        "min_rate": 0.9,
        "min_params_b": 7,
    },
}


def _cfg(stage: str, params: dict, nfs: Path) -> CellConfig:
    return CellConfig(
        run_set_id="20261007_ppw-scale_smoke0",
        project="senior-design-ai-safety",
        stage=stage,
        cell_id=nfs.name,
        code_sha="deadbeef",
        params=params,
        paths=Paths(nfs, None),
    )


def _rec(**over) -> dict:
    r = {
        "experiment": "scale-length",
        "regime": "real",
        "trial": "t",
        "prompt_id": "p",
        "model": "qwen3_8b_nothink",
        "size": 8.0,
        "family": "Qwen3",
        "temperature": 0.7,
        "content_class": "agent_dm",
        "watermarked": True,
        "nonce_scope": "message",
        "transform": "none",
        "length": 80,
        "is_full": True,
        "N": 100000,
        "statistic": "dual",
        "scorer": "qwen3_8b_nothink",
        "session_k": 1,
        "n_tokens": 80,
        "scored": {"A": 18, "O": 18, "P": 36},
        "ai_logp": -20.0,
        "ai_detect": True,
        "org_logp": -20.0,
        "org_detect": True,
        "priv_status": "authenticated",
        "priv_auth": True,
        "priv_correct": True,
        "misattribution": False,
        "log_B_FA": -30.0,
        "timings_ms": {"total": 40.0, "private": 30.0},
        "threads": 1,
        "wall_ms": 41.0,
    }
    return {**r, **over}


def _done(cell: Path, files: dict[str, object]) -> Path:
    cell.mkdir(parents=True)
    (cell / "cell.yaml").write_text("params: {}\n")
    outs = []
    for name, content in files.items():
        path = cell / name
        if isinstance(content, list):
            write_jsonl(path, content)
        else:
            path.write_text(json.dumps(content))
        outs.append(path)
    write_manifest(cell, _cfg("x", {}, cell), {"x": 1}, outs)
    return cell


def _ref_records() -> list[dict]:
    out = []
    for i in range(6):
        for L in (25, 50, 100):
            out.append(
                _rec(
                    trial=f"q05-{i}",
                    prompt_id=f"p{i}",
                    model="qwen25_05b",
                    scorer="qwen25_05b",
                    size=0.5,
                    temperature=1.0,
                    content_class="prose_long",
                    statistic="lr",
                    length=L,
                    is_full=L == 100,
                    priv_correct=L >= 50,
                    priv_auth=L >= 50,
                    timings_ms={"total": 20.0 + i, "private": 10.0},
                )
            )
    return out


@pytest.fixture
def runset(tmp_path):
    rs = tmp_path / "rs"
    dm = [
        _rec(trial=f"d{i}", prompt_id=f"d{i}", length=70 + i) for i in range(40)
    ]
    controls = [
        _rec(
            trial="c0",
            watermarked=False,
            priv_auth=False,
            priv_correct=False,
            ai_detect=False,
        )
    ]
    _done(rs / "verify-a" / "s0", {TRIALS: _ref_records() + dm[:30]})
    _done(rs / "verify-a" / "s1", {TRIALS: dm[20:] + controls})
    stats = [
        {
            "trial_id": f"q05-{i}",
            "model": "qwen25_05b",
            "temperature": 1.0,
            "content_class": "prose_long",
            "watermarked": True,
            "n_tokens": 100,
            "n_scored": 90,
            "sum_H": 135.0,
            "sum_C": 36.0,
            "sum_d": 90.0,
            "n_forced": 9,
            "c_err_max": 1e-4,
        }
        for i in range(6)
    ]
    _done(rs / "score" / "c0", {agg.TOKEN_STATS: stats})
    _done(rs / "score" / "c1", {"conditions.jsonl": []})
    comps = [
        {
            "treat": "v1_ppw",
            "control": "v1_none",
            "batch": b,
            "n_pairs": 4,
            "throughput_change_pct": {"value": -2.0, "lo": -3.0, "hi": -1.0},
        }
        for b in (1, 32)
    ]
    _done(
        rs / "bench" / "c0",
        {
            "metrics.json": {
                "kind": "serve",
                "comparisons": comps,
                "gpu_name": "NVIDIA A100 80GB PCIe",
                "contended": True,
            },
            agg.BENCH_ROWS: [
                {"model_key": "qwen25_7b", "hub_id": "Qwen/Qwen2.5-7B-Instruct"}
            ],
        },
    )
    params = {
        "verify_cells": ["verify-a"],
        "score_cells": ["score"],
        "bench_cells": ["bench"],
        "ppw": {},
        "spec": {"N": 100000, "statistic": "dual", "transform": "none"},
        "tta": [
            {"statistic": "lr", "N": 100000},
            {"statistic": "dual", "N": 100000},
        ],
        "law": {
            "reference": {
                "model": "qwen25_05b",
                "temperature": 1.0,
                "content_class": "prose_long",
            },
            "statistics": ["lr"],
            "decision": "private",
            "scan": False,
            "factor": 1.5,
        },
        "criteria": CRITERIA,
        "recovery_lengths": [50, 100],
        "n_boot": 200,
        "seed": 0,
    }
    return rs, params


def test_run_pools_shards_dedups_and_judges(runset) -> None:
    rs, params = runset
    nfs = rs / "aggregate" / "all"
    agg.run(_cfg("aggregate", params, nfs))
    m = json.loads((nfs / "metrics.json").read_text())
    assert m["n_records"] == 18 + 40 + 1
    assert m["n_token_stats"] == 6
    v = m["verdict"]
    assert v["verdict"] == "viable"
    assert v["primary"]["short_dm"]["groups"][0]["private_rate"]["n"] == 40
    assert v["primary"]["serving"]["comparisons"][0]["size"] == 7.0
    assert v["primary"]["latency"]["p95_ms"]["lr"] < 100
    law = m["law"]["lr"]
    assert law["status"] == "fitted"
    ref = next(c for c in law["cells"] if c["is_reference"])
    assert ref["observed"] == 50.0 and ref["d_bar"] == pytest.approx(1.0)
    row = next(r for r in m["table"] if r["model"] == "qwen25_05b")
    assert row["d_bar_bits"] == pytest.approx(1.0 / 0.6931471805599453)
    assert (row["recovery@50"], row["recovery@100"]) == (None, None)
    dm = next(r for r in m["table"] if r["model"] == "qwen3_8b_nothink")
    assert dm["n_first_median"] == 89.5 and dm["n_first_frac_never"] == 0.0
    assert set(m["curves"]) == {"scale-length"}
    assert m["gates"] == []
    man = json.loads((nfs / "manifest.json").read_text())
    assert [Path(o["path"]).name for o in man["outputs"]] == ["metrics.json"]
    agg.run(_cfg("aggregate", params, nfs))


def test_run_failed_gate_exits_without_manifest(runset) -> None:
    rs, params = runset
    gates = [
        {
            "name": "processor_parity",
            "decision": "ai",
            "statistic": "text",
            "classes": ["prose_long"],
            "min_rate": 1.0,
        }
    ]
    nfs = rs / "aggregate" / "gate"
    with pytest.raises(ConfigError, match="processor_parity"):
        agg.run(_cfg("aggregate", {**params, "gates": gates}, nfs))
    m = json.loads((nfs / "metrics.json").read_text())
    assert m["gates"][0]["n"] == 0 and not m["gates"][0]["passed"]
    assert not (nfs / "manifest.json").exists()


def test_run_rejects_unfinished_or_tampered_inputs(runset) -> None:
    rs, params = runset
    (rs / "verify-a" / "s1" / TRIALS).write_text("{}\n")
    with pytest.raises(ConfigError, match="not done"):
        agg.run(_cfg("aggregate", params, rs / "aggregate" / "a"))
    (rs / "verify-b" / "u").mkdir(parents=True)
    (rs / "verify-b" / "u" / "cell.yaml").write_text("{}")
    p = {**params, "verify_cells": ["verify-b/u"]}
    with pytest.raises(ConfigError, match="not done"):
        agg.run(_cfg("aggregate", p, rs / "aggregate" / "b"))
    with pytest.raises(ConfigError, match="missing"):
        agg.run(_cfg("aggregate", {"ppw": {}}, rs / "aggregate" / "c"))


def test_script_help_exits_zero(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", "--help"])
    with pytest.raises(SystemExit) as exc:
        agg_script.main()
    assert exc.value.code == 0


def test_run_counts_cross_experiment_repeats_once(runset) -> None:
    rs, params = runset
    dup = [
        _rec(
            trial=f"d{i}",
            prompt_id=f"d{i}",
            length=70 + i,
            experiment="scale-n_records",
        )
        for i in range(5)
    ]
    _done(rs / "verify-n" / "s0", {TRIALS: dup})
    nfs = rs / "aggregate" / "dup"
    p = {**params, "verify_cells": ["verify-a", "verify-n"]}
    agg.run(_cfg("aggregate", p, nfs))
    m = json.loads((nfs / "metrics.json").read_text())
    assert m["n_records"] == 18 + 40 + 1
    assert set(m["curves"]) == {"scale-length", "scale-n_records"}
    n_curve = m["curves"]["scale-n_records"]
    assert sum(r["n_watermarked"] for r in n_curve) == 5


def test_log_wandb_accepts_mixed_type_columns(monkeypatch) -> None:
    import contextlib

    logged: list[dict] = []

    class FakeRun:
        summary: dict = {}

        def log(self, data: dict) -> None:
            logged.append(data)

    @contextlib.contextmanager
    def fake_run(cfg, track):
        yield FakeRun()

    monkeypatch.setattr(agg, "wandb_run", fake_run)
    table = [
        {"model": "a", "n_first_median": None},
        {"model": "b", "n_first_median": 523.0},
        {"model": "c", "n_first_median": "never"},
    ]
    agg._log_wandb(None, table, {"verdict": "not_viable"})
    assert len(logged[0]["scaling_summary"].data) == 3
