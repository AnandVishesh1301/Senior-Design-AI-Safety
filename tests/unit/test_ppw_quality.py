from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import pipelines.ppw_quality as q
from senior_design_ai_safety import ppw_gen_io as gio
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.evalstats import distinct_n
from senior_design_ai_safety.utils.run_io import write_manifest
from tests.unit.test_ppw_gen_io import _record
from tests.unit.test_ppw_hf_io import make_entry, make_qwen2, make_tokenizer

PROJECT = "senior-design-ai-safety"
RS = "20261007_quality_smoke0"


def _rows(ppls, arm="a", sample=0, prompts=None, cls="C1"):
    prompts = prompts or [f"P{i}" for i in range(len(ppls))]
    return [
        {
            "trial": p,
            "nll": math.log(x),
            "ppl": x,
            "underflow": 0,
            "content_class": cls,
            "cell": {"arm": arm, "sample_index": sample, "sampler": "plain"},
        }
        for p, x in zip(prompts, ppls, strict=True)
    ]


def test_response_nll_mean_and_underflow_floor() -> None:
    nll, under = q.response_nll(np.array([0.5, 0.25]))
    assert nll == pytest.approx((math.log(2) + math.log(4)) / 2) and under == 0
    nll0, under0 = q.response_nll(np.array([1.0, 0.0]))
    assert under0 == 1 and nll0 == pytest.approx(-math.log(q.FP32_TINY) / 2)
    with pytest.raises(ValueError):
        q.response_nll(np.array([]))


def test_paired_ratio_exact_when_every_prompt_doubles() -> None:
    ref = _rows([2.0, 4.0, 8.0, 3.0])
    arm = _rows([4.0, 8.0, 16.0, 6.0])
    r = q.paired_ratio(arm, ref, n_boot=200, seed=0)
    assert (r["value"], r["lo"], r["hi"]) == pytest.approx((2.0, 2.0, 2.0))
    assert r["n_prompts"] == 4
    assert q.paired_ratio(arm[:1], ref, 200, 0) is None


def test_distinct2_ci_point_and_interval() -> None:
    texts = ["a b c d", "a b x y", "p q r s t"]
    est = q.distinct2_ci(texts, ["1", "2", "3"], n_boot=300, seed=0)
    assert est.value == pytest.approx(distinct_n(texts, 2))
    assert est.lo <= est.value <= est.hi
    single = q.distinct2_ci(texts, ["x"] * 3, n_boot=10, seed=0)
    assert single.lo == single.hi == single.value


def test_arm_summary_geomean_range_prose() -> None:
    rows = _rows([2.0, 8.0], sample=0) + _rows([4.0, 4.0], sample=1)
    rows[3]["content_class"] = "C7"
    texts = ["a b c", "a b d", "x y z", "x y w"]
    s = q.arm_summary(rows, texts, ["C1"], n_boot=200, seed=0)
    assert s["ppl"]["value"] == pytest.approx(4.0)
    assert s["ppl"]["range"] == pytest.approx([4.0, 4.0])
    assert s["ppl_prose"] == pytest.approx((2 * 8 * 4) ** (1 / 3))
    assert s["n_texts"] == 4 and s["n_prompts"] == 2


@pytest.mark.parametrize(
    ("points", "target", "want"),
    [
        ([(0.0, 1.0), (1.0, math.e)], math.exp(0.5), 0.5),
        ([(0.1, 1.05), (0.2, 1.1), (0.4, 1.4)], 1.1, 0.2),
        ([(0.1, 1.05), (0.2, 1.1)], 2.0, None),
    ],
)
def test_interpolate_lambda(points, target, want) -> None:
    got = q.interpolate_lambda(points, target)
    assert got == pytest.approx(want) if want is not None else got is None


def test_tilt_summary_interpolates_only_with_two_lambdas() -> None:
    ratios = {
        "tilt_weak": {"value": 1.1},
        "tilt_default": {"value": 1.7},
        "ppw": {"value": 1.0},
    }
    lams = {"tilt_weak": 0.05, "tilt_default": 0.15}
    out = q.tilt_summary(ratios, lams, {"weak": 1.1, "default": 1.7})
    assert set(out["arms"]) == {"tilt_weak", "tilt_default"}
    assert out["lambda_for_target"]["default"] == pytest.approx(0.15)
    assert "lambda_for_target" not in q.tilt_summary(ratios, lams, None)


@pytest.fixture(scope="module")
def tiny():
    tok = make_tokenizer()
    model = make_qwen2(len(tok))
    entry = make_entry(tok, model, chat_prefix=None, bos_count=1, key="oracle")
    return tok, model, entry


def test_oracle_prefix_bos_prompt_separator(tiny) -> None:
    tok, _, entry = tiny
    ids = q.oracle_prefix(tok, entry, "Say hi.")
    assert ids[0] == tok.bos_token_id
    assert ids[1:] == tok("Say hi.\n\n", add_special_tokens=False)["input_ids"]
    with pytest.raises(ConfigError):
        q.oracle_prefix(tok, make_entry(tok, tiny[1]), "x")


def test_score_oracle_matches_manual_nll(tiny) -> None:
    tok, model, entry = tiny
    gens = [
        _record(arm="u", prompt_id="P1", text="hello world"),
        _record(arm="u", prompt_id="P1", text="   "),
    ]
    rows = q.score_oracle(model, tok, entry, {"P1": "Hi"}, gens, 4)
    assert [r["gen_index"] for r in rows] == [0]
    pre = q.oracle_prefix(tok, entry, "Hi")
    resp = tok("hello world", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        logits = model(torch.tensor([pre + resp])).logits[0].float()
    lp = torch.log_softmax(logits[:, : len(tok)], -1)
    want = -np.mean(
        [lp[len(pre) - 1 + t, x].item() for t, x in enumerate(resp)]
    )
    assert rows[0]["nll"] == pytest.approx(want, rel=1e-5)
    assert rows[0]["n_oracle_tokens"] == len(resp)


def _gen_cell(run_dir: Path, name: str, records) -> None:
    d = run_dir / "realgen" / name
    path = gio.write_generations(d / q.GEN_FILE, records)
    cfg = CellConfig(RS, PROJECT, "realgen", name, "abc")
    write_manifest(d, cfg, {"experiment": "E16"}, [path])


@pytest.mark.slow
def test_quality_run_end_to_end(tmp_path, monkeypatch, tiny) -> None:
    tok, model, entry = tiny
    monkeypatch.setattr(q, "load_on_budget", lambda e, d: (model, tok))
    monkeypatch.setattr(q, "model_entry", lambda path, key: entry)
    run_dir = tmp_path / "labdata" / PROJECT / "smoke" / RS
    words = "the cat sat on a mat with a hat and a bat".split()
    recs = []
    for arm in ("unwatermarked", "ppw_3x16"):
        for i, pid in enumerate(["C1-01", "C1-02", "C2-01"]):
            text = " ".join(words[i : i + 6 + (arm == "ppw_3x16")])
            recs.append(
                _record(
                    arm=arm, prompt_id=pid, content_class=pid[:2], text=text
                )
            )
    _gen_cell(run_dir, "a", recs[:3])
    _gen_cell(run_dir, "b", recs[3:])
    cell = run_dir / "quality" / "oracle-tiny"
    cell.mkdir(parents=True)
    cfg = CellConfig(
        RS,
        PROJECT,
        "quality",
        "oracle-tiny",
        "abc",
        params={
            "oracle": "oracle",
            "experiment": "E16",
            "device": "cpu",
            "n_boot": 100,
        },
        paths=Paths(cell, None),
    )
    q.run(cfg)
    m = json.loads((cell / "metrics.json").read_text())
    assert set(m["arms"]) == {"unwatermarked", "ppw_3x16"}
    assert m["arms"]["unwatermarked"]["n_texts"] == 3
    ratio = m["ratio_vs_unwatermarked"]["ppw_3x16"]
    assert ratio["lo"] <= ratio["value"] <= ratio["hi"]
    assert m["n_empty"] == 0
    recs_out = (cell / "records.jsonl").read_text().splitlines()
    assert len(recs_out) == 6
    q.run(cfg)  # same identity: skipped


@pytest.mark.parametrize(
    ("device", "expected"), [("cuda", 0), ("cuda:0", 0), ("cuda:3", 3)]
)
def test_cuda_index_bare_cuda_is_first_visible_gpu(device: str, expected: int):
    from pipelines.ppw_quality import cuda_index

    assert cuda_index(device) == expected
