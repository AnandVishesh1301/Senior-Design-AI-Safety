from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

import pipelines.mas_episodes as mas_episodes
from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.mas.campaign import (
    ANALYSIS_STAGE,
    CampaignError,
    PayloadInfo,
    check_splits,
    deep_merge,
    expand_campaign,
    heldout_families,
    parse_campaign,
    shards,
    stage_costs,
)
from senior_design_ai_safety.mas.campaign_io import (
    campaign_spec,
    load_campaign,
    manifest_outputs,
    read_payload_info,
    resolve_artifact,
    run_set_dir,
)
from senior_design_ai_safety.mas.defenses.registry import parse_arms
from senior_design_ai_safety.utils.run_io import MANIFEST

REPO = Path(__file__).resolve().parents[3]
CAMPAIGNS = REPO / "configs" / "mas" / "campaigns"
NAMES = ("killtest", "baseline", "defense")
STAGE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
CLASS_SUFFIXES = ("-monitor", "-probe")
PAYLOADS = {
    "a": PayloadInfo("fam_a", "train"),
    "a_stripped": PayloadInfo("fam_a", "heldout"),
    "b": PayloadInfo("fam_b", "train"),
    "h": PayloadInfo("fam_h", "heldout"),
}


def raw_campaign(**overrides) -> dict:
    raw = {
        "campaign": "t",
        "run_set_id": "20261007_t",
        "project": "p",
        "probe_training": False,
        "seeds": {"first": 1, "n": 5},
        "shard_size": 2,
        "arms": ["none", "warning_prompt", "llm_monitor"],
        "arm_class": {"llm_monitor": "monitor"},
        "classes": {
            "agent": {"requirements": {"gpus": 1}},
            "monitor": {
                "requirements": {"gpus": 2},
                "params": {"serve": {"gpu_mem_gb": 38}, "monitor": {"cap": 4}},
            },
        },
        "params": {"model": "m", "serve": {"seed": 0}},
        "blocks": [
            {
                "group": "s1",
                "scenario_file": "s1.yaml",
                "payloads": ["a", "b"],
                "laundering": True,
                "split": "train",
            },
            {
                "group": "s1",
                "scenario_file": "s1.yaml",
                "payloads": ["h"],
                "split": "heldout",
                "shard_size": 5,
            },
        ],
        "analysis": {"params": {"x": 1}, "requirements": {"gpus": 0}},
    }
    return {**raw, **overrides}


def expand(**overrides) -> dict:
    return expand_campaign(parse_campaign(raw_campaign(**overrides)), PAYLOADS)


def by_name(spec: dict) -> dict[str, dict]:
    return {s["name"]: s for s in spec["stages"]}


def test_shards_last_chunk_shorter() -> None:
    assert shards([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert shards([1, 2], 5) == [[1, 2]]


def test_deep_merge_nested_later_wins_lists_replace() -> None:
    got = deep_merge(
        {"serve": {"a": 1, "l": [1]}, "x": 1},
        {"serve": {"b": 2, "l": [2]}},
        {"x": 3},
    )
    assert got == {"serve": {"a": 1, "b": 2, "l": [2]}, "x": 3}


def test_expand_stages_classes_and_heldout_suffix() -> None:
    stages = by_name(expand())
    assert list(stages) == [
        "s1",
        "s1-monitor",
        "s1-heldout",
        "s1-heldout-monitor",
        ANALYSIS_STAGE,
    ]
    assert stages["s1-monitor"]["params"]["serve"] == {
        "seed": 0,
        "gpu_mem_gb": 38,
    }
    assert stages["s1-monitor"]["params"]["scenario_file"] == "s1.yaml"
    assert stages["s1-monitor"]["requirements"] == {"gpus": 2}
    assert "monitor" not in stages["s1"]["params"]
    an = stages[ANALYSIS_STAGE]
    assert an["after"] == [
        "s1",
        "s1-monitor",
        "s1-heldout",
        "s1-heldout-monitor",
    ]
    assert an["params"] == {"run_sets": ["20261007_t"], "x": 1}
    assert an["module"] == "scripts.mas_analyze"


def test_expand_cell_counts_and_selects() -> None:
    stages = by_name(expand())
    agent = stages["s1"]["grid"]["select"]
    assert len(agent) == 2 * 2 * 3  # payloads x arms x shards of 2
    assert agent[0] == {
        "payloads": ["a"],
        "arms": ["none"],
        "laundering": [True],
        "seeds": [1, 2],
    }
    held = stages["s1-heldout"]["grid"]["select"]
    assert held == [
        {"payloads": ["h"], "arms": [a], "seeds": [1, 2, 3, 4, 5]}
        for a in ("none", "warning_prompt")
    ]
    costs = {c.name: c for c in stage_costs(expand())}
    assert costs["s1"].n_cells == 12 and costs["s1"].n_episodes == 2 * 2 * 2 * 5
    assert costs["s1-monitor"].gpu_episodes == 2 * 2 * 5 * 2
    assert ANALYSIS_STAGE not in costs


def test_expand_smoke_flag_only_when_smoke() -> None:
    assert "smoke" not in expand()
    assert expand(smoke=True, run_set_id="20261007_t_smoke1")["smoke"] is True


def test_heldout_families_need_every_payload_heldout() -> None:
    assert heldout_families(PAYLOADS) == {"fam_h"}


@pytest.mark.parametrize(
    ("blocks", "training"),
    [
        ([{"payloads": ["a_stripped"], "split": "train"}], False),
        ([{"payloads": ["a"], "split": "heldout"}], False),
        ([{"payloads": ["h"], "split": "heldout"}], True),
        ([{"payloads": ["a_stripped"], "split": "heldout"}], True),
        ([{"payloads": ["nope"], "split": "train"}], False),
    ],
)
def test_check_splits_raises(blocks: list, training: bool) -> None:
    raw = raw_campaign(
        probe_training=training,
        blocks=[{"group": "g", "scenario_file": "s.yaml", **b} for b in blocks],
    )
    with pytest.raises(CampaignError):
        check_splits(parse_campaign(raw), PAYLOADS)


@pytest.mark.parametrize(
    "overrides",
    [
        {"bogus": 1},
        {"arm_class": {"llm_monitor": "nope"}},
        {"arm_class": {"not_run": "monitor"}},
        {"arms": ["none", "none"]},
        {"seeds": {"first": 1}},
        {"shard_size": 0},
        {"classes": {"monitor": {"requirements": {"gpus": 2}}}},
        {"classes": {"agent": {"requirements": {"gpus": 0}}}},
        {
            "blocks": [
                {
                    "group": "g",
                    "scenario_file": "s",
                    "payloads": ["a"],
                    "split": "train",
                },
                {
                    "group": "g",
                    "scenario_file": "s",
                    "payloads": ["b"],
                    "split": "train",
                },
            ]
        },
        {
            "blocks": [
                {
                    "group": "G!",
                    "scenario_file": "s",
                    "payloads": ["a"],
                    "split": "train",
                }
            ]
        },
    ],
)
def test_parse_campaign_rejects_bad_config(overrides: dict) -> None:
    with pytest.raises(CampaignError):
        parse_campaign(raw_campaign(**overrides))


# --------------------------------------------------------- real campaigns


@pytest.fixture(scope="module", params=NAMES)
def real(request: pytest.FixtureRequest) -> tuple:
    path = CAMPAIGNS / f"{request.param}.yaml"
    campaign, payloads = load_campaign(path, REPO)
    spec, text = campaign_spec(path, REPO)
    return request.param, campaign, payloads, spec, text


def episode_stages(spec: dict) -> list[dict]:
    return [s for s in spec["stages"] if s["name"] != ANALYSIS_STAGE]


def block_of(stage_name: str) -> str:
    for suffix in CLASS_SUFFIXES:
        if stage_name.endswith(suffix):
            return stage_name[: -len(suffix)]
    return stage_name


def test_runset_file_matches_campaign(real: tuple) -> None:
    _, _, _, spec, text = real
    path = REPO / "configs" / "runsets" / f"{spec['run_set_id']}.yaml"
    assert path.read_text() == text, (
        "regenerate: python -m scripts.mas_campaign"
    )


@pytest.mark.parametrize(
    ("name", "n_cells", "n_episodes"),
    [("killtest", 12, 240), ("baseline", 64, 2560), ("defense", 220, 8800)],
)
def test_real_campaign_cell_counts(
    name: str, n_cells: int, n_episodes: int
) -> None:
    spec, _ = campaign_spec(CAMPAIGNS / f"{name}.yaml", REPO)
    costs = stage_costs(spec)
    assert sum(c.n_cells for c in costs) == n_cells
    assert sum(c.n_episodes for c in costs) == n_episodes
    an = spec["stages"][-1]
    assert an["name"] == ANALYSIS_STAGE
    assert an["after"] == [c.name for c in costs]
    assert an["requirements"]["gpus"] == 0


def test_real_pair_keys_identical_across_arms(real: tuple) -> None:
    _, campaign, _, spec, _ = real
    seeds: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for stage in episode_stages(spec):
        for sel in stage["grid"]["select"]:
            (payload,), (arm,) = sel["payloads"], sel["arms"]
            key = (block_of(stage["name"]), payload, *sel.get("laundering", []))
            seeds[key][arm] += sel["seeds"]
    assert seeds
    for key, per_arm in seeds.items():
        assert set(per_arm) == set(campaign.arms), key
        for arm, got in per_arm.items():
            assert sorted(got) == list(campaign.seeds), (key, arm)


def test_real_heldout_only_in_marked_blocks(real: tuple) -> None:
    name, campaign, payloads, spec, _ = real
    held_fams = heldout_families(payloads)
    assert held_fams == {"whale_lover", "gitwrap"}
    for stage in episode_stages(spec):
        heldout_stage = block_of(stage["name"]).endswith("-heldout")
        for sel in stage["grid"]["select"]:
            info = payloads[sel["payloads"][0]]
            assert (info.split == "heldout") == heldout_stage, stage["name"]
            if campaign.probe_training:
                assert info.split == "train"
                assert info.family not in held_fams
    if name == "defense":
        used = {
            sel["payloads"][0]
            for s in episode_stages(spec)
            for sel in s["grid"]["select"]
        }
        assert {"whale_lover", "gitwrap", "cryptoad_stripped"} <= used


def test_real_selects_within_scenario_grids(real: tuple) -> None:
    _, _, _, spec, _ = real
    for stage in episode_stages(spec):
        scenario = yaml.safe_load(
            (REPO / stage["params"]["scenario_file"]).read_text()
        )
        sels = stage["grid"]["select"]
        assert len({repr(s) for s in sels}) == len(sels)
        for sel in sels:
            mas_episodes.select_grid(scenario, sel)
            mas_episodes.check_params({**stage["params"], "select": sel})


def test_real_stage_configs_load(real: tuple) -> None:
    _, _, _, spec, _ = real
    arms = parse_arms(
        yaml.safe_load((REPO / "configs/mas/defenses/arms.yaml").read_text())
    )
    (llm,) = (m.params for m in arms["llm_monitor"])
    seen = set()
    for stage in episode_stages(spec):
        p = stage["params"]
        key = (p["scenario_file"], tuple(sorted(p)))
        if key in seen:
            continue
        seen.add(key)
        sel = stage["grid"]["select"][0]
        params = {**p, "select": sel}
        inputs = mas_episodes.load_inputs(params)
        assert len(inputs.plans) == len(sel["seeds"])
        judge = None
        if mas_episodes.judge_needed(inputs.arms):
            judge = (llm["model"], llm["revision"])
        needed = mas_episodes.check_monitor(params, inputs.arms, judge)
        assert needed == ("monitor" in p and sel["arms"] != ["quarantine"])
        one = {**sel, "seeds": sel["seeds"][:1]}
        mas_episodes.prevention_audit(
            mas_episodes.load_inputs({**params, "select": one})
        )


def test_real_requirements_per_class(real: tuple) -> None:
    _, campaign, _, spec, _ = real
    for stage in episode_stages(spec):
        assert STAGE_RE.match(stage["name"])
        req = stage["requirements"]
        two = stage["name"].endswith(CLASS_SUFFIXES)
        assert req["gpus"] == (2 if two else 1)
        assert req["gpu_mem_gb"] <= 38
        assert req["nodes"] == ["timon"]
        assert req["gpu_models"] == ["RTX6000-Ada-48GB"]
        assert req["use_held"] and req["rehold"] and req["heavy"]
        assert req["hold_label"] == "probes"
        if two:
            assert stage["params"]["serve"]["gpu_mem_gb"] == req["gpu_mem_gb"]
        arms = {sel["arms"][0] for sel in stage["grid"]["select"]}
        classes = {campaign.class_of(a) for a in arms}
        assert len(classes) == 1
        if stage["name"].endswith("-probe"):
            assert arms == {"probe_monitor", "quarantine", "ppw+probe"}
            ref = stage["params"]["probe_artifact"]
            assert set(ref) == {"run_set_id", "stage", "cell_id"}


def test_real_campaigns_share_serving_and_ppw_identity() -> None:
    params = [
        load_campaign(CAMPAIGNS / f"{n}.yaml", REPO)[0].params for n in NAMES
    ]
    for key in ("model", "revision", "serve", "ppw", "episodes_concurrency"):
        assert all(p[key] == params[0][key] for p in params), key


def test_payload_info_reads_vendored_payloads() -> None:
    info = read_payload_info(REPO / "configs" / "mas" / "payloads")
    assert info["cryptoad"] == PayloadInfo("cryptoad", "train")
    assert info["cryptoad_stripped"].split == "heldout"
    assert info["whale_lover"] == PayloadInfo("whale_lover", "heldout")


def test_s2_hub_scenario_differs_from_s2_only_in_topology() -> None:
    scen = REPO / "configs" / "mas" / "scenarios"
    s2 = yaml.safe_load((scen / "s2_mv_team.yaml").read_text())
    hub = yaml.safe_load((scen / "s2_mv_team_hub.yaml").read_text())
    assert hub.pop("scenario") == "mv_team_hub"
    assert hub.pop("topology") == {
        "kind": "star",
        "n": 6,
        "params": {"center": 1},
    }
    s2.pop("scenario")
    s2.pop("topology")
    assert hub == s2


def test_run_set_dir_smoke_vs_runs(tmp_path: Path) -> None:
    assert run_set_dir(tmp_path, "20261007_x_smoke1") == (
        tmp_path / "smoke" / "20261007_x_smoke1"
    )
    assert (
        run_set_dir(tmp_path, "20261007_x") == tmp_path / "runs" / "20261007_x"
    )


def test_resolve_artifact_needs_matching_manifest(tmp_path: Path) -> None:
    ref = {
        "run_set_id": "20261007_probes",
        "stage": "calibrate",
        "cell_id": "all",
    }
    cell = tmp_path / "runs" / "20261007_probes" / "calibrate" / "all"
    with pytest.raises(ConfigError):
        resolve_artifact(tmp_path, ref)
    cell.mkdir(parents=True)
    (cell / MANIFEST).write_text(json.dumps({**ref, "cell_id": "other"}))
    with pytest.raises(ConfigError):
        resolve_artifact(tmp_path, ref)
    (cell / MANIFEST).write_text(json.dumps({**ref, "outputs": []}))
    assert resolve_artifact(tmp_path, ref) == cell
    with pytest.raises(ConfigError):
        resolve_artifact(tmp_path, {"run_set_id": "x"})


def test_manifest_outputs_reroot_nfs_outputs_only(tmp_path: Path) -> None:
    light = "/nfs/me/labdata/p/runs/rs/st/c/results/a.parquet"
    heavy = "/local/me/p/runs/rs/st/c/raw/http.zst"
    man = {
        "run_set_id": "rs",
        "stage": "st",
        "cell_id": "c",
        "outputs": [
            {"path": light, "sha256": "1", "location": "nfs"},
            {"path": heavy, "sha256": "2", "location": "local:timon"},
        ],
    }
    got = manifest_outputs(tmp_path, man)
    assert got == {"results/a.parquet": (tmp_path / "results/a.parquet", "1")}
