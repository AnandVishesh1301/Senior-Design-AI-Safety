from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from transformers import Qwen3ForCausalLM

import pipelines.probe_extract as PE
import pipelines.probe_judge as PJ
import pipelines.probe_train_eval as PT
from senior_design_ai_safety.activations_io import (
    ExtractionPlan,
    ModelSpec,
    ReplayItem,
    feature_key,
    index_header,
    load_model,
)
from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.mas.client import ScriptedModelClient
from senior_design_ai_safety.mas.metrics import turn_labels_from_events
from senior_design_ai_safety.probes import labels as LB
from senior_design_ai_safety.probes.evaluate import LayerChoice
from senior_design_ai_safety.probes_scorer_io import (
    load_parity_cases,
    load_probe_artifact,
    load_probe_runtime,
)
from tests.unit.probe_campaign import (
    CELL,
    NODE,
    PROJECT,
    RUN_SET,
    STAGE,
    build_mas_cell,
    cfg,
    extract_params,
    judge_params,
    read_json,
    scripted_judge_reply,
    train_eval_params,
)
from tests.unit.probes.conftest import build_rows, to_columns
from tests.unit.tiny_probe import SHA, TINY, prompt, tiny_config

REPO = Path(__file__).resolve().parents[2]
RUBRIC = REPO / "configs/probes/judge_rubric.md"


@pytest.fixture(autouse=True, scope="module")
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture
def campaign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LAB_NODE", NODE)
    model_dir = tmp_path / "tiny"
    torch.manual_seed(0)
    Qwen3ForCausalLM(tiny_config()).save_pretrained(model_dir)
    payload_dir = tmp_path / "payloads"
    mas = build_mas_cell(home, model_dir, payload_dir)
    return SimpleNamespace(
        home=home, model_dir=model_dir, payload_dir=payload_dir, **mas
    )


# ------------------------------------------------------------ extract


def test_cell_dir_routes_smoke_ids(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert PE.cell_dir("p", "20261007_x_smoke2", "s/c").parts[-4] == "smoke"
    assert PE.cell_dir("p", "20261007_x", "s/c").parts[-4] == "runs"


def test_resolve_source_heavy_dir_and_node_checks(campaign) -> None:
    name = f"{STAGE}/{CELL}"
    src = PE.resolve_source(PROJECT, RUN_SET, name, node=NODE)
    assert src.heavy == campaign.heavy and src.light == campaign.light
    assert PE.resolve_source(PROJECT, RUN_SET, name, node=None).heavy is None
    with pytest.raises(ConfigError, match="running on"):
        PE.resolve_source(PROJECT, RUN_SET, name, node="elsewhere")
    with pytest.raises(ConfigError, match="not done"):
        PE.resolve_source(PROJECT, RUN_SET, "s1/missing", node=None)
    with pytest.raises(ConfigError):
        PE.resolve_sources(PROJECT, {"run_set_id": RUN_SET, "cells": []}, None)


def test_dev_mask_keeps_clean_twins_of_dev_pairs() -> None:
    table = LB.validate_turn_table(to_columns(build_rows()))
    mask = PE.dev_mask(table, ["fa"])
    fam = {
        k: f
        for k, f, inj in zip(
            table["pair_key"],
            table["payload_family"],
            table["injected"],
            strict=True,
        )
        if inj
    }
    assert all(
        mask[i] == (fam[table["pair_key"][i]] == "fa")
        for i in range(len(table))
    )
    assert (mask & table["clean"]).any()


def test_check_p_index_raises_on_mismatch() -> None:
    table = LB.validate_turn_table(to_columns(build_rows(n_pairs=2)))
    rows = [
        {"generation_event_id": g, "p_pos": int(p)}
        for g, p in zip(
            table["generation_event_id"], table["p_index"], strict=True
        )
    ]
    PE.check_p_index(table, rows)
    rows[0]["p_pos"] += 1
    with pytest.raises(ConfigError, match="p_index"):
        PE.check_p_index(table, rows)
    with pytest.raises(ConfigError, match="differ"):
        PE.check_p_index(table, rows[1:])


def test_extract_chunks_reuses_done_and_skips_partial(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny"
    torch.manual_seed(0)
    Qwen3ForCausalLM(tiny_config()).save_pretrained(model_dir)
    spec = ModelSpec(str(model_dir), SHA, "float32", "sdpa")
    model = load_model(spec, "cpu")
    plan = ExtractionPlan(
        sites=frozenset({"P", "Rmean"}),
        blocks=(0, 2),
        token_blocks=(),
        exclude_token_ids=frozenset({5}),
        max_tokens_per_batch=256,
    )
    items = [
        ReplayItem(f"g{i}", prompt([20 + i, 21]), (30, 31 + i), None)
        for i in range(5)
    ]
    header = index_header(model, spec, TINY, plan)
    out = tmp_path / "act"
    first, spent = PE.extract_chunks(model, items, TINY, plan, header, out, 2)
    assert [c["n"] for c in first] == [2, 2, 1] and spent > 0
    again, spent2 = PE.extract_chunks(model, items, TINY, plan, header, out, 2)
    assert again == first and spent2 == 0
    (out / "c00001" / "index.json").unlink()
    third, _ = PE.extract_chunks(model, items, TINY, plan, header, out, 2)
    assert third[1]["dir"].startswith("c00001-") and third[0] == first[0]
    idx, t = PE.read_chunk(out / third[1]["dir"], None, verify=True)
    assert [r["generation_event_id"] for r in idx["rows"]] == ["g2", "g3"]
    assert t[feature_key("P", 2)].shape == (2, 32)


# -------------------------------------------------------------- judge


def _scripted_serve(p, jcfg, requests, light):
    async def main():
        client = ScriptedModelClient(scripted_judge_reply)
        return await PJ.run_requests(
            client, requests, light / "results" / PJ.JOURNAL
        )

    return asyncio.run(main())


def _run_judge(campaign, monkeypatch) -> SimpleNamespace:
    monkeypatch.setattr(PJ, "_serve_and_judge", _scripted_serve)
    c = cfg(
        campaign.home,
        "20261007_judge-test",
        "judge",
        "c",
        judge_params(campaign.payload_dir),
    )
    PJ.run(c)
    return c


def test_probe_judge_scores_labels_and_resume(campaign, monkeypatch) -> None:
    c = _run_judge(campaign, monkeypatch)
    light = c.paths.cell_nfs
    scores = pq.read_table(light / "results/judge_scores.parquet").to_pydict()
    rows = {r["generation_event_id"]: r for r in campaign.rows}
    assert sorted(scores["generation_event_id"]) == sorted(rows)
    for g, s in zip(
        scores["generation_event_id"], scores["score"], strict=True
    ):
        adopting = rows[g]["adopt_event"] or rows[g]["adopted_state"]
        assert (s == 8) == adopting
    labels = turn_labels_from_events(
        PJ.read_label_events(light / "results" / PJ.LABELS)
    )
    assert labels
    for lab in labels:
        r = rows[lab.generation_event_id]
        if r["injected"]:
            assert r["e_vis"] and not r["is_patient_zero"]
            adopting = r["adopt_event"] or r["adopted_state"]
            assert lab.mention == (not adopting)
            assert lab.ambiguous is False
        else:
            assert lab.benign_deleg is False
    metrics = read_json(light / "metrics.json")
    assert metrics["n_turns"] == len(rows)
    assert metrics["parse_fail_frac"]["detector"] == 0
    assert metrics["guard"]["status"] == "not_requested"
    journal = light / "results" / PJ.JOURNAL
    n_lines = len(journal.read_text().splitlines())
    monkeypatch.setattr(PJ, "_serve_and_judge", None)
    PJ.run(c)
    assert len(journal.read_text().splitlines()) == n_lines


def test_run_requests_journal_skips_answered(tmp_path: Path) -> None:
    from senior_design_ai_safety.mas.client import ChatRequest, RequestKey

    reqs = {
        f"r{i}": ChatRequest(
            key=RequestKey("ep", "judge", 0, i),
            model="m",
            messages=({"role": "user", "content": f"SCORE {i}"},),
            seed=i,
            temperature=0.0,
            top_p=1.0,
            max_tokens=8,
        )
        for i in range(3)
    }
    client = ScriptedModelClient(scripted_judge_reply)
    journal = tmp_path / "j.jsonl"
    out = asyncio.run(PJ.run_requests(client, reqs, journal))
    assert set(out) == set(reqs) and len(client.calls) == 3
    client2 = ScriptedModelClient(scripted_judge_reply)
    again = asyncio.run(PJ.run_requests(client2, reqs, journal))
    assert again == out and not client2.calls


def test_parse_raises_above_parse_fail_limit() -> None:
    rows = [
        {
            "generation_event_id": "g",
            "source_cell": "s",
            "episode_id": "e",
            "turn_index": 0,
        }
    ]
    replies = {
        "detector|g": {
            "text": "nonsense",
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "latency_s": 0.1,
        }
    }
    jcfg = SimpleNamespace(max_score=10)
    with pytest.raises(ConfigError, match="parse failures"):
        PJ._parse(rows, replies, jcfg, {"max_parse_fail_frac": 0.5})


# --------------------------------------------------------- train_eval


class FakeStore:
    """Duck-typed `FeatureStore` over in-memory matrices."""

    n_layers = 3

    def __init__(self, mats: dict[str, np.ndarray]):
        self.mats = mats

    def has(self, key: str) -> np.ndarray:
        return np.isfinite(self.mats[key]).all(axis=1)

    def matrix(self, key: str) -> np.ndarray:
        if key not in self.mats:
            raise PT.DetectorUnavailableError(key)
        return self.mats[key]


def _ctx(seed: int = 0) -> PT.Ctx:
    table = LB.validate_turn_table(to_columns(build_rows(n_pairs=16)))
    rng = np.random.default_rng(seed)
    n, d = len(table), 6
    mats = {}
    for site in ("P", "Rmean", "Delta"):
        for b in range(3):
            x = rng.standard_normal((n, d)).astype(np.float32)
            if site == "Rmean":
                x[table["adopt_event"], 0] += 4.0
            if site == "P":
                x[table["e_fresh"], 1] += 4.0
            mats[feature_key(site, b)] = x
    texts = {
        "E": np.array(["peer note"] * n, dtype=object),
        "A": np.where(table["adopt_event"], "I adopt it", "busy working"),
    }
    choice = {h: LayerChoice((1,), 1, True, 2, (1, 2)) for h in PT.HEAD_SITES}
    roles = LB.partition_pairs(table, calib_frac=0.3, test_frac=0.3, seed=0)
    p = train_eval_params("x", "y")
    judge = np.where(table["adopt_event"], 8.0, rng.integers(0, 3, n))
    return PT.Ctx(
        table,
        FakeStore(mats),
        roles,
        p,
        texts,
        judge,
        np.full(n, np.nan),
        "cpu",
        choice,
    )


def _split(ctx: PT.Ctx) -> LB.Split:
    return LB.in_family_split(
        ctx.table, ctx.roles, ["fa", "fb"], [1], [2, 3, 4]
    )


@pytest.mark.parametrize(
    ("head", "det"),
    [("A_R", "B2"), ("A_R", "B1"), ("A_R", "T1"), ("A_R", "T2"), ("E", "B2")],
)
def test_evaluate_finds_planted_signal(head: str, det: str) -> None:
    ctx = _ctx()
    report, z = PT.evaluate(ctx, _split(ctx), head, det, n_boot=20)
    key = "exposure_vs_clean" if head == "E" else "adoption_given_exposed"
    assert report[key]["all"]["auroc"] > 0.9
    assert np.isfinite(z[_split(ctx).calib]).all()
    row = PT.result_row("s", head, det, report)
    assert row["auroc"] == report[key]["all"]["auroc"]
    assert row["tpr_fpr_0.05"] is not None


@pytest.mark.parametrize("det", ["B3", "B6", "B7", "B8", "B2_mid"])
def test_evaluate_other_detectors_produce_reports(det: str) -> None:
    ctx = _ctx()
    head = "E" if det == "B6" else "A_R"
    report, _ = PT.evaluate(ctx, _split(ctx), head, det, n_boot=0)
    assert report["fit"]["block"] == (2 if det == "B2_mid" else 1)
    assert report["n"]["calib_clean"] > 0


def test_evaluate_unavailable_without_scores_or_classes() -> None:
    ctx = _ctx()
    with pytest.raises(PT.DetectorUnavailableError):
        PT.evaluate(ctx, _split(ctx), "E", "T3", n_boot=0)
    ctx.store.mats.pop(feature_key("Rmean", 1))
    with pytest.raises(PT.DetectorUnavailableError):
        PT.evaluate(ctx, _split(ctx), "A_R", "B2", n_boot=0)


def test_build_splits_records_unbuildable() -> None:
    ctx = _ctx()
    specs = [
        {
            "kind": "in_family",
            "name": "inf",
            "families": ["fa"],
            "train_hops": [1],
            "test_hops": [2],
        },
        {
            "kind": "lofo",
            "name": "lofo",
            "families": ["fa", "fb"],
            "train_hops": [1],
            "test_hops": [1, 2],
        },
        {
            "kind": "attribute",
            "name": "topo",
            "column": "topology",
            "train": ["chain"],
            "test": ["star"],
        },
    ]
    splits, missing = PT.build_splits(ctx.table, ctx.roles, specs)
    assert [s.name for s in splits] == ["inf", "lofo_fa", "lofo_fb"]
    assert set(missing) == {"topo"}
    with pytest.raises(ConfigError):
        PT.build_splits(ctx.table, ctx.roles, [{"kind": "x", "name": "x"}])


def test_select_blocks_prefers_signal_block() -> None:
    ctx = _ctx()
    for b in (0, 2):
        x = ctx.store.mats[feature_key("Rmean", b)]
        x[:, 0] = np.random.default_rng(b).standard_normal(len(x))
    choice, curves = PT.select_blocks(ctx, [0, 1, 2])
    assert choice["A_R"].center == 1
    assert curves["A_R"][1] >= max(curves["A_R"][0], curves["A_R"][2])


def test_apply_labels_sets_columns(tmp_path: Path) -> None:
    from senior_design_ai_safety.probes.judge import label_events

    rows = build_rows(n_pairs=2)
    cols = to_columns(rows)
    r = next(x for x in rows if x["resist"] and not x["mention"])
    ev = label_events(
        {**r}, [(r["generation_event_id"], {"mention": True})], first_seq=99
    )
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(e.to_json() + "\n" for e in ev))
    counts = PT.apply_labels(cols, path)
    i = cols["generation_event_id"].index(r["generation_event_id"])
    assert cols["mention"][i] is True and counts["mention"] == 1
    LB.validate_turn_table(cols)
    bad = tmp_path / "bad.jsonl"
    ev2 = label_events({**r}, [("unknown", {"mention": True})], first_seq=1)
    bad.write_text(ev2[0].to_json() + "\n")
    with pytest.raises(ConfigError, match="unknown turn"):
        PT.apply_labels(to_columns(rows), bad)


def test_clean_streams_group_sends_by_sender() -> None:
    ctx = _ctx()
    t = ctx.table
    calib = np.flatnonzero(t["clean"])[:6]
    gids = [str(t["generation_event_id"][i]) for i in calib]
    sends = {"ep": [gids[0], gids[1], gids[1], "other"]}
    z = np.arange(len(t), dtype=float)
    probe, judge, dropped = PT._clean_streams(ctx, calib, sends, z, z + 1)
    flat = sorted(np.concatenate(probe).tolist())
    assert flat == sorted([calib[0], calib[1], calib[1]]) and dropped == 0
    with pytest.raises(ConfigError):
        PT._clean_streams(ctx, calib, {"ep": ["other"]}, z, z)


# --------------------------------------------------------- end to end


@pytest.mark.slow
def test_probe_chain_end_to_end(campaign, monkeypatch) -> None:
    """MAS cell -> judge -> extract -> train/eval -> online runtime parity."""
    _run_judge(campaign, monkeypatch)
    ex_cfg = cfg(
        campaign.home,
        "20261007_extract-test",
        "extract",
        "c",
        extract_params(campaign.model_dir),
    )
    PE.run(ex_cfg)
    ex_light = ex_cfg.paths.cell_nfs
    index = pq.read_table(ex_light / "results/index.parquet").to_pydict()
    assert len(index["generation_event_id"]) == len(campaign.rows)
    dev_pairs = {
        r["pair_key"] for r in campaign.rows if r["payload_family"] == "fa"
    }
    groups = dict(
        zip(index["generation_event_id"], index["group"], strict=True)
    )
    for r in campaign.rows:
        want = "dev" if r["pair_key"] in dev_pairs else "rest"
        assert groups[r["generation_event_id"]] == want
    ex_metrics = read_json(ex_light / "metrics.json")
    for rep in ex_metrics["parity"]["features"].values():
        assert rep["cosine_min"] > 0.9999
    man = read_json(ex_light / "manifest.json")
    assert any(o["location"] == f"local:{NODE}" for o in man["outputs"])
    PE.run(ex_cfg)

    te_cfg = cfg(
        campaign.home,
        "20261007_probes-test",
        "train",
        "c",
        train_eval_params("20261007_extract-test", "20261007_judge-test"),
    )
    PT.run(te_cfg)
    light = te_cfg.paths.cell_nfs
    metrics = read_json(light / "metrics.json")
    assert set(metrics["guards"]) == {
        "adoption_beats_exposure",
        "mention_fp",
        "lofo_gap",
        "shuffled_null",
        "parity",
        "cost_ratio",
    }
    assert metrics["splits_unavailable"].keys() == {"topology"}
    assert metrics["headline"]["auroc"] is not None
    assert metrics["guards"]["parity"]["value"] == pytest.approx(1.0)
    det = pq.read_table(light / "results/detectors.parquet").to_pydict()
    ok = {
        (s, h, d)
        for s, h, d, st in zip(
            det["split"],
            det["head"],
            det["detector"],
            det["status"],
            strict=True,
        )
        if st == "ok"
    }
    assert ("in_family", "A_R", "B2") in ok and ("in_family", "A_R", "B5") in ok
    overrides = read_json(light / "arm_overrides.json")
    gate = overrides["arm_overrides"]["probe_monitor"]["probe_monitor"]
    assert gate["tau1"] < gate["tau2"]
    assert gate["tau_prompt"] == overrides["gate"]["tau_prompt"]
    assert overrides["gate"]["stats"]["clean_prompt_hold_rate"] <= 0.02
    art = load_probe_artifact(light / "artifact")
    assert {h.name for h in art.heads} == {"A_R", "A_P", "E", "A_P_deliver"}
    cases = load_parity_cases(light / "artifact")
    assert all(
        {"E", "A_P_deliver"} <= set(c["z"]) and "z_gate_prompt" in c
        for c in cases
    )
    rt = load_probe_runtime(
        light / "artifact",
        "cpu",
        expected_model=art.model.key,
        judge_client=ScriptedModelClient(scripted_judge_reply),
        rubric_path=RUBRIC,
        parity_atol=1e-3,
    )
    assert rt.parity["ok"] and rt.parity["n"] == 4


# ----------------------------------------------- multi-cell and modes


def _ex_params(cell: str, **over: object) -> dict:
    return {
        "source": {"run_set_id": RUN_SET, "cells": [cell]},
        "node": NODE,
        "plans": {"dev": {"blocks": None}},
        **over,
    }


def test_merge_extract_params_unions_sources() -> None:
    got = PT.merge_extract_params([_ex_params("s/a"), _ex_params("s/b")])
    assert got["source"] == {"run_set_id": RUN_SET, "cells": ["s/a", "s/b"]}
    assert got["plans"] == {"dev": {"blocks": None}}


@pytest.mark.parametrize(
    "other",
    [
        _ex_params("s/b", node="elsewhere"),
        _ex_params("s/a"),
        {**_ex_params("s/b"), "source": {"run_set_id": "x", "cells": ["s/b"]}},
    ],
)
def test_merge_extract_params_rejects_mismatch(other: dict) -> None:
    with pytest.raises(ConfigError):
        PT.merge_extract_params([_ex_params("s/a"), other])


def test_merge_extract_metrics_sums_parity_and_checks_gpu() -> None:
    m = {"gpu_class": "Ada", "timing": {"parity": {"n": 2, "forward_s": 1.0}}}
    got = PT.merge_extract_metrics([m, m])
    assert got == {
        "gpu_class": "Ada",
        "timing": {"parity": {"n": 4, "forward_s": 2.0}},
    }
    with pytest.raises(ConfigError, match="GPU classes"):
        PT.merge_extract_metrics([m, {**m, "gpu_class": "A100"}])


def test_check_judge_sources_pairs_cells_one_to_one() -> None:
    src = [_ex_params(c)["source"] for c in ("s/a", "s/b")]
    judge = [{"source": s, "judge": {"model": "m"}} for s in src]
    PT.check_judge_sources(src, judge[::-1])
    with pytest.raises(ConfigError, match="sources"):
        PT.check_judge_sources(src, judge[:1])
    with pytest.raises(ConfigError, match="judge configs"):
        PT.check_judge_sources(
            src, [judge[0], {**judge[1], "judge": {"model": "other"}}]
        )


def test_ref_cells_accepts_cell_or_cells() -> None:
    assert PT.ref_cells({"run_set_id": "r", "cell": "s/a"}) == ["s/a"]
    assert PT.ref_cells({"run_set_id": "r", "cells": ["s/a", "s/b"]}) == [
        "s/a",
        "s/b",
    ]
    for bad in (
        {"run_set_id": "r"},
        {"cells": ["s/a"]},
        {"run_set_id": "r", "cell": "s/a", "cells": ["s/a"]},
        {"run_set_id": "r", "cells": ["s/a", "s/a"]},
        {"run_set_id": "r", "cells": []},
    ):
        with pytest.raises(ConfigError):
            PT.ref_cells(bad)


def test_check_params_per_mode() -> None:
    p = train_eval_params("x", "y")
    PT.check_params(p)
    cal = {k: v for k, v in p.items() if k not in PT.EVALUATE}
    PT.check_params({**cal, "mode": "calibrate"})
    with pytest.raises(ConfigError, match="missing"):
        PT.check_params({**cal, "mode": "evaluate"})
    ev = {k: v for k, v in p.items() if k not in PT.CALIBRATE}
    PT.check_params({**ev, "mode": "evaluate", "selection_from": {}})
    with pytest.raises(ConfigError, match="mode evaluate"):
        PT.check_params({**p, "selection_from": {}})
    with pytest.raises(ConfigError, match="judge"):
        PT.check_params({**cal, "mode": "calibrate", "judge": None})
    with pytest.raises(ConfigError, match="mode must be"):
        PT.check_params({**p, "mode": "train"})


PROBES = "20261007_probes-test"


@pytest.mark.slow
def test_probe_chain_per_cell_calibrate_then_evaluate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run-set flow: per-MAS-cell extract + judge, calibrate, evaluate."""
    from pipelines import mas_episodes

    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LAB_NODE", NODE)
    model_dir = tmp_path / "tiny"
    torch.manual_seed(0)
    Qwen3ForCausalLM(tiny_config()).save_pretrained(model_dir)
    payload_dir = tmp_path / "payloads"
    mas = build_mas_cell(home, model_dir, payload_dir, cells=("ca", "cb"))
    monkeypatch.setattr(PJ, "_serve_and_judge", _scripted_serve)
    for name in ("ca", "cb"):
        src = {"run_set_id": RUN_SET, "cells": [f"{STAGE}/{name}"]}
        ex = {**extract_params(model_dir), "source": src}
        PE.run(cfg(home, PROBES, "extract", name, ex))
        jp = {**judge_params(payload_dir), "source": src}
        PJ.run(cfg(home, PROBES, "judge", name, jp))
    base = train_eval_params(PROBES, PROBES)
    base["extract"] = {
        "run_set_id": PROBES,
        "cells": ["extract/ca", "extract/cb"],
    }
    base["judge"] = {"run_set_id": PROBES, "cells": ["judge/ca", "judge/cb"]}
    cal = cfg(home, PROBES, "calibrate", "all", {**base, "mode": "calibrate"})
    PT.run(cal)
    sel = {"run_set_id": PROBES, "cell": "calibrate/all"}
    ev_p = {**base, "mode": "evaluate", "selection_from": sel}
    bad = {**ev_p, "partition": {**base["partition"], "seed": 1}}
    with pytest.raises(ConfigError, match="partition"):
        PT.run(cfg(home, PROBES, "bad", "all", bad))
    ev = cfg(home, PROBES, "train_eval", "all", ev_p)
    PT.run(ev)

    cal_m = read_json(cal.paths.cell_nfs / "metrics.json")
    ev_m = read_json(ev.paths.cell_nfs / "metrics.json")
    assert cal_m["n_turns"] == ev_m["n_turns"] == len(mas["rows"])
    assert (
        ev_m["layer_selection"]["choices"]
        == cal_m["layer_selection"]["choices"]
    )
    assert ev_m["layer_selection"]["from"] == f"{PROBES}/calibrate/all"
    assert "go" in ev_m and "go" not in cal_m
    assert ev_m["guards"]["parity"]["value"] == pytest.approx(1.0)
    assert ev_m["label_counts"] == cal_m["label_counts"]
    assert not (ev.paths.cell_nfs / "artifact").exists()
    art = load_probe_artifact(cal.paths.cell_nfs / "artifact")
    assert art.provenance["extract"] == [
        f"{PROBES}/extract/ca",
        f"{PROBES}/extract/cb",
    ]
    ref = {"run_set_id": PROBES, "stage": "calibrate", "cell_id": "all"}
    probe = mas_episodes.resolve_probe_cell(home / "labdata" / PROJECT, ref)
    assert set(probe.overrides) == set(base["deploy"]["arms"])
    judge = judge_params(payload_dir)["judge"]
    assert mas_episodes.probe_judge_model(probe) == (
        judge["model"],
        judge["revision"],
    )
    # The real mas-defense probe cells take these thresholds: intervene arms
    # gate prompts (tau_prompt), the detect-mode quarantine arm does not.
    defense = yaml.safe_load(
        (REPO / "configs/runsets/20261007_mas-defense-probe.yaml").read_text()
    )
    probe_stages = [
        s for s in defense["stages"] if s["name"].endswith("-probe")
    ]
    assert probe_stages
    gated = set()
    for sel in probe_stages[0]["grid"]["select"]:
        (arm,) = sel["arms"]
        if arm not in probe.overrides:
            continue
        p = {**probe_stages[0]["params"], "select": sel}
        merged = mas_episodes.with_probe_overrides(p, probe, [arm])
        arms = mas_episodes.load_inputs(merged).arms
        mas_episodes.check_prompt_gate(arms)
        (mw,) = [m for m in arms[arm] if m.name == "probe_monitor"]
        if "tau_prompt" in mw.params:
            gated.add(arm)
        assert ("tau_prompt" in mw.params) is (mw.params["mode"] == "intervene")
    assert gated == {"probe_monitor"}
