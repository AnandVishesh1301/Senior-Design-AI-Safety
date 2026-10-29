"""The Llama probe run-set = the Qwen3-8B one up to the model constants."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

import pipelines.probe_extract as PE
from senior_design_ai_safety.activations_io import (
    ExtractionPlan,
    ModelSpec,
    SiteRule,
)
from senior_design_ai_safety.config import load_config
from senior_design_ai_safety.mas.campaign_io import load_campaign
from senior_design_ai_safety.mas.client import LLAMA31_CHAT
from senior_design_ai_safety.mas.turns import post_assistant_index
from senior_design_ai_safety.probes.evaluate import mid_depth_range
from senior_design_ai_safety.probes.judge import JudgeConfig
from tests.unit.test_ppw_repl_runset import cell_id, cells
from tests.unit.test_probes_runset import (
    CAMPAIGNS,
    CHECKS,
    ROOT,
    _spec,
    episode_cells,
)

QWEN_PROBES, PROBES = "20261007_probes", "20261007_probes-llama"
BASELINE = "20261007_mas-baseline-llama"
DEFENSE = "20261007_mas-defense-probe-llama"
LLAMA_BLOCKS = 32  # meta-llama/Llama-3.1-8B-Instruct@0e9e39f config.json
SLUG = "/source-run-set-id-20261007-mas-baseline{}-cells-"


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    raw = _spec(PROBES)
    raw["_stages"] = {s["name"]: s for s in raw["stages"]}
    return raw


def _to_qwen(llama: dict[str, Any], qwen: dict[str, Any]) -> dict[str, Any]:
    """The Llama spec with every declared model constant set to Qwen's."""
    out = copy.deepcopy(llama)
    out["run_set_id"] = QWEN_PROBES
    q = {s["name"]: s for s in qwen["stages"]}
    for st in out["stages"]:
        for src in (st.get("grid") or {}).get("source", ()):
            src["run_set_id"] = "20261007_mas-baseline"
        st["requirements"] = q[st["name"]]["requirements"]
        p, qp = st["params"], q[st["name"]]["params"]
        for key in ("node", "model", "site_rule", "judge"):
            if key in p:
                p[key] = qp[key]
        for g, plan in (p.get("plans") or {}).items():
            for key in ("token_blocks", "exclude_token_ids"):
                plan[key] = qp["plans"][g][key]
            if g == "rest":
                plan["blocks"] = qp["plans"][g]["blocks"]
        for kind in ("extract", "judge"):
            if kind in p and isinstance(p[kind], dict) and "cells" in p[kind]:
                p[kind]["run_set_id"] = QWEN_PROBES
                p[kind]["cells"] = [
                    c.replace(SLUG.format("-llama"), SLUG.format(""))
                    for c in p[kind]["cells"]
                ]
        if "probes" in p:
            p["probes"]["token_block"] = qp["probes"]["token_block"]
        if "selection_from" in p:
            p["selection_from"]["run_set_id"] = QWEN_PROBES
        if "wandb" in p:
            p["wandb"] = qp["wandb"]
    return out


def test_llama_probes_equal_qwen_up_to_model_constants() -> None:
    llama, qwen = _spec(PROBES), _spec(QWEN_PROBES)
    assert llama != qwen
    assert _to_qwen(llama, qwen) == qwen


def test_extract_and_judge_cover_every_llama_baseline_cell_once(spec) -> None:
    want = episode_cells(BASELINE)
    assert len(want) == 26
    for name in ("extract", "judge"):
        srcs = [p["source"] for _, p in cells(spec["_stages"][name])]
        assert {s["run_set_id"] for s in srcs} == {BASELINE}
        assert [s["cells"][0] for s in srcs] == want
    st = spec["_stages"]
    for name in ("calibrate", "train_eval"):
        for kind in ("extract", "judge"):
            assert st[name]["params"][kind] == {
                "run_set_id": PROBES,
                "cells": [f"{kind}/{cid}" for cid, _ in cells(st[kind])],
            }
    assert st["train_eval"]["params"]["selection_from"] == {
        "run_set_id": PROBES,
        "cell": f"calibrate/{cell_id({})}",
    }


def test_every_llama_cell_config_loads_and_passes_its_checks(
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


def test_extract_replays_llama_with_its_site_rule_and_band(spec) -> None:
    p = spec["_stages"]["extract"]["params"]
    mas = next(
        s["params"]
        for s in _spec(BASELINE)["stages"]
        if s["module"] == "scripts.mas_episodes"
    )
    model = ModelSpec(**p["model"])
    assert (model.model_id, model.revision) == (mas["model"], mas["revision"])
    rule = SiteRule.from_mapping(p["site_rule"])
    gen = LLAMA31_CHAT.generation_prompt(False)
    assert rule.header_ids == gen and rule.tail_ids == ()
    prompt = (128000, 128006, 882, 128007, 271, 1000, 128009, *gen)
    p_at = post_assistant_index(prompt, LLAMA31_CHAT, enable_thinking=False)
    assert p_at == rule.header_start(len(prompt)) + rule.p_index
    plans = {g: ExtractionPlan.from_mapping(p["plans"][g]) for g in PE.GROUPS}
    assert plans["dev"].blocks is None
    band = plans["rest"].blocks
    assert band == tuple(range(band[0], band[-1] + 1))
    assert band[-1] == LLAMA_BLOCKS - 1
    cal = spec["_stages"]["calibrate"]["params"]
    lo, hi = mid_depth_range(LLAMA_BLOCKS, *cal["selection"]["depth"])
    assert band[0] <= lo and hi <= band[-1]
    token_block = cal["probes"]["token_block"]
    assert {pl.token_blocks for pl in plans.values()} == {(token_block,)}
    assert lo <= token_block <= hi
    (exclude,) = {pl.exclude_token_ids for pl in plans.values()}
    assert set(mas["serve"]["eos_token_ids"]) | {128010} == set(exclude)


def test_llama_judge_is_the_defense_probe_monitor_of_another_family(
    spec,
) -> None:
    judge = spec["_stages"]["judge"]["params"]["judge"]
    JudgeConfig.from_mapping(judge)
    assert judge["model"].startswith("Qwen/")
    campaign, _ = load_campaign(CAMPAIGNS / "defense_llama_probe.yaml", ROOT)
    mon = campaign.classes["probe"].params["monitor"]
    assert (mon["model"], mon["revision"]) == (
        judge["model"],
        judge["revision"],
    )
    ref = campaign.classes["probe"].params["probe_artifact"]
    assert ref == {"run_set_id": PROBES, "stage": "calibrate", "cell_id": "all"}
    probe = [
        s
        for s in _spec(DEFENSE)["stages"]
        if "probe_artifact" in s.get("params", {})
    ]
    assert probe and all(s["params"]["probe_artifact"] == ref for s in probe)
    deploy = spec["_stages"]["calibrate"]["params"]["deploy"]
    arms = {a for a in campaign.arms if campaign.class_of(a) == "probe"}
    assert arms <= set(deploy["arms"])


def test_llama_probe_stages_run_on_the_llama_serving_class(spec) -> None:
    st = spec["_stages"]
    mas = next(
        s["requirements"]
        for s in _spec(BASELINE)["stages"]
        if s["module"] == "scripts.mas_episodes"
    )
    assert (mas["nodes"], mas["gpu_models"]) == (["tars"], ["A100-80GB-PCIe"])
    for name in ("extract", "judge", "train_eval"):
        req = st[name]["requirements"]
        assert req["nodes"] == mas["nodes"], name
        assert req["gpu_models"] == mas["gpu_models"], name
        assert req["use_held"] and req["heavy"], name
    assert st["calibrate"]["requirements"]["nodes"] == ["tars"]
    for name in ("extract", "calibrate", "train_eval"):
        assert st[name]["params"]["node"] == "tars", name
    assert st["extract"]["params"]["check_gpu_class"] is True
