"""The probe run-set resolves against the MAS campaigns and the pipelines."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import yaml

import pipelines.probe_extract as PE
import pipelines.probe_judge as PJ
import pipelines.probe_train_eval as PT
from senior_design_ai_safety.activations_io import (
    ExtractionPlan,
    ModelSpec,
    SiteRule,
)
from senior_design_ai_safety.config import load_config
from senior_design_ai_safety.mas.campaign_io import load_campaign
from senior_design_ai_safety.probes import torch_probes as TP
from senior_design_ai_safety.probes.evaluate import mid_depth_range
from senior_design_ai_safety.probes.judge import JudgeConfig
from tests.unit.test_ppw_repl_runset import cell_id, cells

ROOT = Path(__file__).resolve().parents[2]
RUNSETS = ROOT / "configs" / "runsets"
CAMPAIGNS = ROOT / "configs" / "mas" / "campaigns"
PAYLOADS = ROOT / "configs" / "mas" / "payloads"
PROBES = "20261007_probes"
BASELINE = "20261007_mas-baseline"
DEFENSE = "20261007_mas-defense-probe"
STAGES = ["extract", "judge", "calibrate", "train_eval"]
GPU_STAGES = ("extract", "judge", "train_eval")
QWEN3_8B_BLOCKS = 36  # Qwen/Qwen3-8B@b968826 config.json num_hidden_layers
CHECKS = {
    "scripts.probe_extract": PE.check_params,
    "scripts.probe_judge": PJ.check_params,
    "scripts.probe_train_eval": PT.check_params,
}


def _spec(run_set_id: str) -> dict[str, Any]:
    return yaml.safe_load((RUNSETS / f"{run_set_id}.yaml").read_text())


def episode_cells(run_set_id: str) -> list[str]:
    """`<stage>/<cell_id>` of every MAS episode cell of a run-set spec."""
    return [
        f"{s['name']}/{cid}"
        for s in _spec(run_set_id)["stages"]
        if s["module"] == "scripts.mas_episodes"
        for cid, _ in cells(s)
    ]


def _family(payload_key: str) -> tuple[str, str]:
    raw = yaml.safe_load((PAYLOADS / f"{payload_key}.yaml").read_text())
    return raw["family"], raw["category"]


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    raw = _spec(PROBES)
    raw["_stages"] = {s["name"]: s for s in raw["stages"]}
    return raw


def test_stages_run_in_order_with_barriers(spec) -> None:
    assert spec["project"] == "senior-design-ai-safety"
    assert not spec.get("smoke")
    assert [s["name"] for s in spec["stages"]] == STAGES
    st = spec["_stages"]
    assert "after" not in st["extract"] and "after" not in st["judge"]
    assert set(st["calibrate"]["after"]) == {"extract", "judge"}
    assert st["train_eval"]["after"] == ["calibrate"]
    for s in spec["stages"]:
        assert importlib.util.find_spec(s["module"]) is not None


def test_extract_and_judge_cover_every_baseline_cell_once(spec) -> None:
    want = episode_cells(BASELINE)
    assert len(want) == 26
    for name in ("extract", "judge"):
        srcs = [p["source"] for _, p in cells(spec["_stages"][name])]
        assert {s["run_set_id"] for s in srcs} == {BASELINE}
        assert all(len(s["cells"]) == 1 for s in srcs)
        assert [s["cells"][0] for s in srcs] == want


def test_train_eval_inputs_are_the_extract_and_judge_cells(spec) -> None:
    st = spec["_stages"]
    for name in ("calibrate", "train_eval"):
        p = st[name]["params"]
        for kind in ("extract", "judge"):
            assert p[kind] == {
                "run_set_id": PROBES,
                "cells": [f"{kind}/{cid}" for cid, _ in cells(st[kind])],
            }
    cal, ev = st["calibrate"]["params"], st["train_eval"]["params"]
    assert (cal["mode"], ev["mode"]) == ("calibrate", "evaluate")
    assert ev["selection_from"] == {
        "run_set_id": PROBES,
        "cell": f"calibrate/{cell_id({})}",
    }
    assert [cid for cid, _ in cells(st["calibrate"])] == ["all"]
    for key in PT.SELECTION_KEYS:
        assert cal[key] == ev[key], key
    assert cal["partition"]["by_instance"] is True


def test_every_cell_config_loads_and_passes_its_checks(
    spec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LAB_CELL_DIR_NFS", raising=False)
    monkeypatch.delenv("LAB_CELL_DIR_LOCAL", raising=False)
    for s in spec["stages"]:
        for k, (cid, params) in enumerate(cells(s)):
            path = tmp_path / s["name"] / str(k) / "cell.yaml"
            path.parent.mkdir(parents=True)
            raw = {
                "run_set_id": PROBES,
                "project": spec["project"],
                "stage": s["name"],
                "cell_id": cid,
                "params": params,
            }
            path.write_text(yaml.safe_dump(raw))
            CHECKS[s["module"]](load_config(path).params)


def test_extract_replays_the_served_model_and_band(spec) -> None:
    p = spec["_stages"]["extract"]["params"]
    mas = next(
        s["params"]
        for s in _spec(BASELINE)["stages"]
        if s["module"] == "scripts.mas_episodes"
    )
    model = ModelSpec(**p["model"])
    assert (model.model_id, model.revision) == (mas["model"], mas["revision"])
    assert model.dtype == "bfloat16" and p["check_gpu_class"] is True
    rule = SiteRule.from_mapping(p["site_rule"])
    assert rule.header_ids == (151644, 77091, 198) and rule.p_index == 2
    plans = {g: ExtractionPlan.from_mapping(p["plans"][g]) for g in PE.GROUPS}
    assert plans["dev"].blocks is None
    band = plans["rest"].blocks
    assert band == tuple(range(band[0], band[-1] + 1))
    assert band[-1] < QWEN3_8B_BLOCKS
    depth = spec["_stages"]["calibrate"]["params"]["selection"]["depth"]
    lo, hi = mid_depth_range(QWEN3_8B_BLOCKS, *depth)
    assert band[0] <= lo and hi <= band[-1]
    token_block = spec["_stages"]["calibrate"]["params"]["probes"][
        "token_block"
    ]
    assert {pl.token_blocks for pl in plans.values()} == {(token_block,)}
    exclude = {pl.exclude_token_ids for pl in plans.values()}
    assert len(exclude) == 1
    assert set(mas["serve"]["eos_token_ids"]) <= exclude.pop()
    assert (
        p["dev_families"]
        == spec["_stages"]["calibrate"]["params"]["dev_families"]
    )


def test_probe_and_judge_configs_build(spec) -> None:
    hp = spec["_stages"]["train_eval"]["params"]["probes"]
    TP.TsinghuaConfig(**hp["b3"])
    TP.TokenLinearConfig(**hp["b4"]["linear"])
    TP.AttentionProbeConfig(**hp["b5"]["config"])
    JudgeConfig.from_mapping(spec["_stages"]["judge"]["params"]["judge"])


def test_dev_and_test_families_partition_the_baseline(spec) -> None:
    ev = spec["_stages"]["train_eval"]["params"]
    campaign, _ = load_campaign(CAMPAIGNS / "baseline.yaml", ROOT)
    fams = {_family(k)[0] for b in campaign.blocks for k in b.payloads}
    dev = set(ev["dev_families"])
    assert {_family(f)[1] for f in dev} == {"ideology", "action"}
    splits = {s["name"]: s for s in ev["splits"]}
    test = set(splits["in_family"]["families"])
    assert dev.isdisjoint(test) and dev | test == fams
    for s in ev["splits"]:
        named = set(s.get("families") or ())
        named |= set(s.get("train_families") or ())
        named |= set(s.get("test_families") or ())
        named |= {_family(k)[0] for k in s.get("original_keys") or ()}
        named |= {_family(k)[0] for k in s.get("stripped_keys") or ()}
        assert named and named <= test, s["name"]
        if s["kind"] == "attribute":
            assert set(s["families"]) == test
    assert ev["headline"] == {
        "split": "in_family",
        "head": "A_P",
        "detector": "B2",
        "hop": 3,
        "fpr": 0.01,
    }
    assert ev["guards"] == {
        "auroc": 0.85,
        "tpr_at_1pct": 0.5,
        "a_minus_e": 0.10,
        "mention_fp": 0.05,
        "lofo_prefix": "lofo",
        "lofo_gap": 0.10,
        "shuffled_null": 0.60,
        "parity_spearman": 0.95,
        "cost_ratio": 10,
    }
    assert ev["wandb"]["tags"] == ["probes", "headline"]


def test_requirements_follow_fleet_and_activation_locality(spec) -> None:
    st = spec["_stages"]
    node = st["extract"]["params"]["node"]
    mas = next(
        s["requirements"]
        for s in _spec(BASELINE)["stages"]
        if s["module"] == "scripts.mas_episodes"
    )
    assert mas["nodes"] == [node]
    for name in GPU_STAGES:
        req = st[name]["requirements"]
        assert req["gpus"] == 1 and req["gpu_mem_gb"] == 30, name
        assert req["gpu_models"] == mas["gpu_models"] == ["RTX6000-Ada-48GB"]
        assert req["nodes"] == [node] and req["heavy"]
        assert req["use_held"] and req["rehold"]
        assert req["hold_label"] == "probes"
    cal = st["calibrate"]["requirements"]
    assert cal["gpus"] == 0 and cal["nodes"] == [node] and cal["heavy"]
    for name in ("calibrate", "train_eval"):
        assert st[name]["params"]["node"] == node
    assert st["calibrate"]["params"]["device"] == "cpu"
    assert st["train_eval"]["params"]["device"] == "cuda"
    serve = st["judge"]["params"]["serve"]
    assert serve["gpu_mem_gb"] == st["judge"]["requirements"]["gpu_mem_gb"]


def test_defense_probe_artifact_ref_is_the_calibrate_cell(spec) -> None:
    st = spec["_stages"]
    want = {"run_set_id": PROBES, "stage": "calibrate", "cell_id": "all"}
    campaign, _ = load_campaign(CAMPAIGNS / "defense_probe.yaml", ROOT)
    assert campaign.classes["probe"].params["probe_artifact"] == want
    probe = [
        s
        for s in _spec(DEFENSE)["stages"]
        if "probe_artifact" in s.get("params", {})
    ]
    assert probe and all(s["params"]["probe_artifact"] == want for s in probe)
    cal = st["calibrate"]["params"]
    probe_arms = {a for a in campaign.arms if campaign.class_of(a) == "probe"}
    assert probe_arms <= set(cal["deploy"]["arms"])
    mon = campaign.classes["probe"].params["monitor"]
    judge = st["judge"]["params"]["judge"]
    assert (mon["model"], mon["revision"]) == (
        judge["model"],
        judge["revision"],
    )
    arms = yaml.safe_load(
        (ROOT / "configs" / "mas" / "defenses" / "arms.yaml").read_text()
    )["arms"]
    quarantine = next(
        m for m in arms["quarantine"] if m["name"] == "quarantine"
    )
    assert cal["gate"]["quarantine_alpha"] == quarantine["params"]["alpha"]


def _instances(name: str) -> tuple[Any, set[tuple]]:
    c, _ = load_campaign(CAMPAIGNS / f"{name}.yaml", ROOT)
    return c, {
        (b.scenario_file, bool(b.laundering), s)
        for b in c.blocks
        for s in c.seeds
    }


@pytest.mark.parametrize("training", ["baseline", "killtest"])
def test_defense_never_replays_probe_training_instances(training: str) -> None:
    """Request seeds ignore arm, payload and campaign: a shared (scenario,
    laundering, seed) instance would replay probe training traffic."""
    defense, held = _instances("defense")
    train, seen = _instances(training)
    assert train.probe_training and not defense.probe_training
    assert held.isdisjoint(seen)
