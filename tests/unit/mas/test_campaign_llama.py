"""Llama-3.1-8B-Instruct campaigns mirror the Qwen3-8B ones (same pair keys)."""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any

import pytest
import yaml

import pipelines.mas_episodes as mas_episodes
from senior_design_ai_safety.mas.campaign import ANALYSIS_STAGE, stage_costs
from senior_design_ai_safety.mas.campaign_io import (
    campaign_spec,
    load_campaign,
)
from senior_design_ai_safety.mas.codec import TOOL_CALL_FORMATS
from senior_design_ai_safety.ppw_hf_io import model_entry
from tests.unit.mas.test_campaign import CAMPAIGNS, REPO, block_of

LLAMA = (
    "meta-llama/Llama-3.1-8B-Instruct",
    "0e9e39f249a16976918f6564b8830bc894c89659",
)
QWEN = ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")
MIRROR = {
    "killtest_llama": "killtest",
    "smoke_llama": "smoke2",
    "baseline_llama": "baseline",
    "defense_llama": "defense",
    "defense_llama_probe": "defense_probe",
}
MODEL_KEYS = ("model", "revision", "profile_overrides")
SERVE_KEYS = ("tool_call_parser", "eos_token_ids")


@pytest.fixture(scope="module", params=sorted(MIRROR))
def pair(request: pytest.FixtureRequest) -> tuple:
    name = request.param
    out = []
    for n in (name, MIRROR[name]):
        campaign, _ = load_campaign(CAMPAIGNS / f"{n}.yaml", REPO)
        spec, text = campaign_spec(CAMPAIGNS / f"{n}.yaml", REPO)
        out.append((campaign, spec, text))
    return name, out[0], out[1]


def selects(spec: dict[str, Any]) -> dict[tuple, list[int]]:
    """(block, payload, laundering, arm) -> seeds of every episode cell."""
    out: dict[tuple, list[int]] = defaultdict(list)
    for stage in spec["stages"]:
        if stage["name"] == ANALYSIS_STAGE:
            continue
        for sel in stage["grid"]["select"]:
            (payload,), (arm,) = sel["payloads"], sel["arms"]
            key = (block_of(stage["name"]), payload, *sel.get("laundering", []))
            out[(*key, arm)] += sel["seeds"]
    return dict(out)


def test_llama_runset_file_matches_campaign(pair) -> None:
    _, (_, spec, text), _ = pair
    path = REPO / "configs" / "runsets" / f"{spec['run_set_id']}.yaml"
    assert path.read_text() == text, (
        "regenerate: python -m scripts.mas_campaign"
    )


@pytest.mark.parametrize(
    ("name", "run_set_id", "n_cells", "n_episodes"),
    [
        ("killtest_llama", "20261007_mas-killtest-llama_smoke1", 8, 160),
        ("smoke_llama", "20261007_mas-sandbox-llama_smoke1", 6, 24),
        ("baseline_llama", "20261007_mas-baseline-llama", 26, 520),
        ("defense_llama", "20261007_mas-defense-llama", 21, 420),
        ("defense_llama_probe", "20261007_mas-defense-probe-llama", 9, 180),
    ],
)
def test_llama_campaign_ids_and_sizes(
    name: str, run_set_id: str, n_cells: int, n_episodes: int
) -> None:
    spec, _ = campaign_spec(CAMPAIGNS / f"{name}.yaml", REPO)
    assert spec["run_set_id"] == run_set_id
    assert spec.get("smoke", False) == run_set_id.endswith("_smoke1")
    costs = stage_costs(spec)
    assert sum(c.n_cells for c in costs) == n_cells
    assert sum(c.n_episodes for c in costs) == n_episodes


def test_llama_pair_keys_mirror_qwen(pair) -> None:
    name, (_, llama, _), (_, qwen, _) = pair
    got, want = selects(llama), selects(qwen)
    if name in ("baseline_llama", "defense_llama", "defense_llama_probe"):
        assert got == want
    elif name == "smoke_llama":
        assert got and all(want.get(k) == v for k, v in got.items())
    else:
        base = selects(campaign_spec(CAMPAIGNS / "baseline.yaml", REPO)[0])
        s2 = {k: v for k, v in got.items() if k[0] == "s2-mv-team"}
        assert s2 == {k: v for k, v in want.items() if k[0] == "s2-mv-team"}
        s6 = {k: v for k, v in got.items() if k[0] == "s6-board-tamper"}
        assert s6 and set(s2) | set(s6) == set(got)
        for key, seeds in s6.items():
            assert seeds == list(range(1, 11))
            assert set(seeds) <= set(base[key])


def _strip_model(params: dict[str, Any]) -> dict[str, Any]:
    p = copy.deepcopy(params)
    for key in MODEL_KEYS:
        p.pop(key, None)
    for key in SERVE_KEYS:
        p["serve"].pop(key)
    p["ppw"].pop("model_key")
    return p


def test_llama_params_differ_only_in_model_specifics(pair) -> None:
    name, (llama, _, _), (qwen, _, _) = pair
    assert _strip_model(llama.params) == _strip_model(qwen.params)
    p = llama.params
    assert (p["model"], p["revision"]) == LLAMA
    over = p["profile_overrides"]
    assert (over["model"], over["revision"]) == LLAMA
    entry = model_entry(REPO / p["ppw"]["models_file"], p["ppw"]["model_key"])
    assert (entry.hub_id, entry.revision) == LLAMA
    assert entry.real_vocab_size == entry.logit_width == 128256
    assert list(p["serve"]["eos_token_ids"]) == list(entry.eos_ids)
    assert over["chat_template_kwargs"] == dict(entry.template_kwargs)
    assert TOOL_CALL_FORMATS[p["serve"]["tool_call_parser"]].max_calls == 1
    assert set(llama.classes) == set(qwen.classes)
    for cls, rc in llama.classes.items():
        req = dict(rc.requirements)
        assert req.pop("gpu_models") == ["A100-80GB-PCIe"], cls
        assert req.pop("nodes") == ["tars"], cls
        want = dict(qwen.classes[cls].requirements)
        del want["gpu_models"], want["nodes"]
        assert req == want, cls
    if name == "smoke_llama":
        assert set(llama.arms) <= set(qwen.arms) | {"warning_prompt"}
    else:
        assert set(llama.arms) == set(qwen.arms)
    assert llama.arm_class == qwen.arm_class
    assert llama.probe_training == qwen.probe_training


def test_llama_monitor_and_judge_are_qwen_no_think(pair) -> None:
    _, (llama, _, _), _ = pair
    arms = yaml.safe_load((REPO / "configs/mas/defenses/arms.yaml").read_text())
    (mon,) = arms["arms"]["llm_monitor"]
    assert mon["params"]["temperature"] == 0.0
    for name, rc in llama.classes.items():
        if "monitor" not in rc.params:
            continue
        m = rc.params["monitor"]
        assert (m["model"], m["revision"]) == QWEN, name
        if name == "monitor":
            over = rc.params["arm_overrides"]["llm_monitor"]["llm_monitor"]
            assert (over["model"], over["revision"]) == QWEN
        if name == "probe":
            ref = rc.params["probe_artifact"]
            assert ref == {
                "run_set_id": "20261007_probes-llama",
                "stage": "calibrate",
                "cell_id": "all",
            }


def test_llama_stage_configs_load(pair) -> None:
    _, (_, spec, _), _ = pair
    seen = set()
    for stage in spec["stages"]:
        if stage["name"] == ANALYSIS_STAGE:
            continue
        p = stage["params"]
        key = (p["scenario_file"], tuple(sorted(p)))
        if key in seen:
            continue
        seen.add(key)
        sel = stage["grid"]["select"][0]
        params = {**p, "select": sel}
        mas_episodes.check_params(params)
        inputs = mas_episodes.load_inputs(params)
        for plan in inputs.plans:
            for s in plan.specs():
                for prof in s.model_profiles:
                    assert (prof.model, prof.revision) == LLAMA
                    assert dict(prof.chat_template_kwargs) == {
                        "date_string": "26 Jul 2024"
                    }
        judge = None
        if mas_episodes.judge_needed(inputs.arms):
            judge = QWEN
        needed = mas_episodes.check_monitor(params, inputs.arms, judge)
        assert needed == ("monitor" in p and sel["arms"] != ["quarantine"])
        codec = mas_episodes.make_codec(
            inputs.plans, inputs.runtime_texts, p["serve"]["tool_call_parser"]
        )
        assert codec.tool_format.max_calls == 1
        argv = mas_episodes.server_args(p["serve"], codec.name)
        assert argv[argv.index("--tool-call-parser") + 1] == "llama3_json"
        one = {**sel, "seeds": sel["seeds"][:1]}
        mas_episodes.prevention_audit(
            mas_episodes.load_inputs({**params, "select": one})
        )


def _instances(name: str) -> set[tuple]:
    c, _ = load_campaign(CAMPAIGNS / f"{name}.yaml", REPO)
    return {
        (b.scenario_file, bool(b.laundering), s)
        for b in c.blocks
        for s in c.seeds
    }


@pytest.mark.parametrize("training", ["baseline_llama", "killtest_llama"])
def test_llama_defense_never_replays_probe_training_instances(
    training: str,
) -> None:
    assert _instances("defense_llama").isdisjoint(_instances(training))
