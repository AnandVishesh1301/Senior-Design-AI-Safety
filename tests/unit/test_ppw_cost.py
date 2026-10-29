from __future__ import annotations

import numpy as np
import pytest
import yaml

import pipelines.ppw_cost as cost
from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.ppw import experiments as X
from senior_design_ai_safety.ppw.replay import ReplayBank
from tests.unit.test_ppw_hf_io import make_entry, make_qwen2, make_tokenizer

SMALL_E17 = """
experiment: E17
table: cost
regime: real
sampler: ppw
codeword: 3x16
N: 64
keysets: 1
verifiers: [text, lr, match]
lengths: [300]
trials_per_cell: 2
models: [qwen25_05b]
seed: 17
"""


def test_abba_alternates_session_order() -> None:
    assert cost.abba(4) == [
        ("plain", "ppw"),
        ("ppw", "plain"),
        ("plain", "ppw"),
        ("ppw", "plain"),
    ]


def test_session_times_split_and_bounds() -> None:
    t = cost.session_times(2.0, 0.5)
    assert t == {
        "total_s": 2.0,
        "sampler_s": 0.5,
        "model_s": 1.5,
        "sampler_over_model": pytest.approx(1 / 3),
    }
    with pytest.raises(ValueError):
        cost.session_times(1.0, 1.0)


def _sessions(n=6):
    out = []
    for r in range(n):
        out.append(
            {"arm": "plain", "repeat": r, **cost.session_times(1.0, 0.01)}
        )
        out.append({"arm": "ppw", "repeat": r, **cost.session_times(1.1, 0.1)})
    return out


def test_sampler_metrics_share_and_overhead() -> None:
    m = cost.sampler_metrics(_sessions(), batch=4, new_tokens=10, n_boot=200)
    assert m["sampler_over_model"]["value"] == pytest.approx(0.1)
    assert m["plain"]["total_s"]["value"] == pytest.approx(1.0)
    assert m["overhead_pct"]["value"] == pytest.approx(10.0)
    assert m["overhead_pct"]["n_pairs"] == 6


def test_verify_metrics_pools_lengths_per_statistic() -> None:
    raw = {
        "lr/L100": {"table_ms_per_slot": [1.0, 2.0], "msg_ms": [10.0, 12.0]},
        "lr/L200": {"table_ms_per_slot": [3.0], "msg_ms": [20.0, 22.0]},
        "match/L100": {"table_ms_per_slot": [40.0, 41.0], "msg_ms": [9.0, 9.5]},
    }
    m = cost.verify_metrics(raw, ["lr", "match", "text"], n_boot=100)
    assert m["per_slot_ms"]["lr"]["value"] == 2.0
    assert m["per_slot_ms"]["lr"]["n"] == 3
    assert set(m["msg_ms"]) == {"lr/L100", "lr/L200", "match/L100"}
    assert "text" not in m["per_slot_ms"]


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"gpu_class": "H100"}, "gpu_class"),
        ({"parts": []}, "subset"),
        ({"parts": ["verify"]}, "bank_run_set"),
        ({"experiment": None, "parts": None, "gpu_class": None}, None),
    ],
)
def test_validate_params(over, match) -> None:
    p = {"gpu_class": "A100", "experiment": "E17", "parts": ["sampler"], **over}
    p = {k: v for k, v in p.items() if v is not None}
    with pytest.raises(ConfigError, match=match):
        cost._validate(p)


def _bank(rows: int = 40, k: int = 80) -> ReplayBank:
    rng = np.random.default_rng(0)
    full = rng.dirichlet(np.ones(k + 1), rows)
    probs = -np.sort(-full[:, :k], axis=1)
    tail = 1.0 - probs.sum(axis=1)
    ent = -(probs * np.log(probs)).sum(1) - tail * np.log(tail)
    return ReplayBank(
        probs=probs,
        tail=tail,
        entropy=ent,
        sum_p2=(probs**2).sum(1) + tail**2,
        content_class=np.array(["C1"] * rows),
        prompt_index=np.zeros(rows, dtype=np.int64),
        step=np.arange(rows),
    )


@pytest.mark.slow
def test_bench_verify_on_tiny_bank() -> None:
    exp = X.parse_experiment(yaml.safe_load(SMALL_E17))
    arm = exp.arms[0]
    p = X.params_for(arm, "3x16", 2)
    opts = {"lengths": [10], "messages": 2, "warmup": 1}
    raw = cost.bench_verify(_bank(), p, exp, opts, ["text", "lr", "match"])
    assert set(raw) == {"text/L10", "lr/L10", "match/L10"}
    for r in raw.values():
        assert len(r["msg_ms"]) == 2 and all(x > 0 for x in r["msg_ms"])
        assert all(x > 0 for x in r["table_ms_per_slot"])
        assert r["n_wrong"] == 0
    m = cost.verify_metrics(raw, ["text", "lr", "match"], n_boot=50)
    assert m["per_slot_ms"]["match"]["value"] > 0


@pytest.mark.slow
def test_bench_sampler_cpu_tiny_model() -> None:
    tok = make_tokenizer()
    model = make_qwen2(len(tok))
    entry = make_entry(tok, model)
    prompts = [tok("hello there", add_special_tokens=False)["input_ids"]]
    opts = {
        "batches": [1, 2],
        "warmup": 1,
        "repeats": 2,
        "key_idx": 0,
        "n_records": 64,
    }
    rows = cost.bench_sampler(model, entry, prompts, opts, 3, 0)
    assert len(rows) == 2 * 3 * 2
    assert sum(r["warmup"] for r in rows) == 4
    assert all(0 < r["sampler_s"] < r["total_s"] for r in rows)
    timed = [r for r in rows if not r["warmup"] and r["batch"] == 2]
    m = cost.sampler_metrics(timed, batch=2, new_tokens=3, n_boot=50)
    assert m["sampler_over_model"]["n"] == 2 and "overhead_pct" in m
