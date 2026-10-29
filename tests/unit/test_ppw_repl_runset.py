"""The PPW replication run-sets agree with the repo's configs and stages."""

from __future__ import annotations

import importlib.util
import itertools
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

import pipelines.ppw_realgen as rg
from senior_design_ai_safety import ppw_experiments_io as xio
from senior_design_ai_safety.ppw import targets as T
from senior_design_ai_safety.ppw_hf_io import load_registry

ROOT = Path(__file__).resolve().parents[2]
RUNSETS = ROOT / "configs" / "runsets"
EXP_DIR = ROOT / "configs" / "ppw" / "experiments"
REGISTRY = ROOT / "configs" / "ppw" / "models.yaml"
PROJECT = "senior-design-ai-safety"
FULL = "20261007_ppw-repl"
IDS = [f"{FULL}_smoke1", FULL]
PREP = {FULL: "20261007_ppw-prep", f"{FULL}_smoke1": "20261007_ppw-prep_smoke1"}
REPLAY_MODULE = "scripts.ppw_replay"


def _slug(v: Any) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", str(v)).strip("-") or "x"


def cell_id(point: dict[str, Any]) -> str:
    """Labkit's cell id (`labkit/domain/runset.py::cell_id`)."""
    if not point:
        return "all"
    return "_".join(f"{_slug(k)}-{_slug(point[k])}" for k in sorted(point))


def cells(stage: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """(cell id, params) of every grid point (labkit: grid wins)."""
    grid = stage.get("grid") or {}
    keys = sorted(grid)
    out = []
    for values in itertools.product(*(grid[k] for k in keys)):
        point = dict(zip(keys, values, strict=True))
        out.append((cell_id(point), {**stage.get("params", {}), **point}))
    return out


def _spec(run_set_id: str) -> dict[str, Any]:
    return yaml.safe_load((RUNSETS / f"{run_set_id}.yaml").read_text())


def _ancestors(stages: dict[str, dict], name: str) -> set[str]:
    out: set[str] = set()
    todo = list(stages[name].get("after", []))
    while todo:
        s = todo.pop()
        if s not in out:
            out.add(s)
            todo += stages[s].get("after", [])
    return out


def _as_list(v: str | list[str]) -> list[str]:
    return [v] if isinstance(v, str) else list(v)


def _real_exps() -> dict[str, Any]:
    out = {}
    for path in sorted(EXP_DIR.glob("E*.yaml")):
        exp, raw, _ = xio.read_experiment(path)
        if exp.regime == "real" and exp.experiment != "E17":
            out[exp.experiment] = xio.load_real_experiment(path)[0]
    return out


@pytest.fixture(scope="module", params=IDS)
def spec(request) -> dict[str, Any]:
    raw = _spec(request.param)
    raw["_stages"] = {s["name"]: s for s in raw["stages"]}
    return raw


def test_header_modules_and_stage_order(spec) -> None:
    rid = spec["run_set_id"]
    assert spec["project"] == PROJECT
    assert spec.get("smoke", False) == ("_smoke" in rid)
    names = [s["name"] for s in spec["stages"]]
    assert len(set(names)) == len(names)
    for i, s in enumerate(spec["stages"]):
        assert importlib.util.find_spec(s["module"]) is not None
        assert set(s.get("after", [])) <= set(names[:i]), s["name"]
    sinks = set(names) - {a for s in spec["stages"] for a in s.get("after", [])}
    assert sinks == {"aggregate"}


def test_requirements_follow_fleet_policy(spec) -> None:
    for s in spec["stages"]:
        req = s["requirements"]
        if not req.get("gpus"):
            assert req["nodes"] == ["tars"], s["name"]
            continue
        assert req["use_held"] and req["hold_label"] == "probes"
        if s["name"] == "cost-ada":
            assert req["gpu_models"] == ["RTX6000-Ada-48GB"]
            assert req["nodes"] == ["timon"]
        else:
            assert req["gpu_models"] == ["A100-80GB-PCIe"], s["name"]
            assert req["nodes"] == ["tars"] and req["heavy"]


def test_prep_inputs_match_the_tree(spec) -> None:
    prep = PREP[spec["run_set_id"]]
    tree = "smoke" if spec.get("smoke") else "runs"
    for s in spec["stages"]:
        p = s.get("params", {})
        for key in ("bank_run_set", "prep_run_set"):
            if p.get(key) is not None:
                assert p[key] == prep, (s["name"], key)
        if "prep_tree" in p:
            assert p["prep_tree"] == tree


def test_replay_and_null_stages_cover_their_configs(spec) -> None:
    stages = spec["_stages"]
    replay = set()
    for s in spec["stages"]:
        if s["module"] != REPLAY_MODULE:
            continue
        for _, p in cells(s):
            exp, _ = xio.load_experiment(EXP_DIR / f"{p['experiment']}.yaml")
            assert exp.regime == "replay"
            assert 0 <= p["shard"] < p["num_shards"]
            replay.add(exp.experiment)
        if not spec.get("smoke"):
            assert s["grid"]["shard"] == list(range(s["params"]["num_shards"]))
    want = {
        p.stem
        for p in EXP_DIR.glob("E*.yaml")
        if xio.load_experiment(p)[0].regime == "replay"
    }
    assert replay == want
    null = {}
    for name in ("nullverify", "nullverify-e24"):
        for _, p in cells(stages[name]):
            exp, _ = xio.load_experiment(EXP_DIR / f"{p['experiment']}.yaml")
            assert exp.regime == "null"
            arms = [p["arm"]] if p.get("arm") else [a.name for a in exp.arms]
            assert set(arms) <= set(exp.options["studies"])
            null.setdefault(exp.experiment, set()).update(arms)
    assert null == {"E15": {"n1", "n2", "n3"}, "E24": {"main"}}


def test_realgen_cells_cover_every_arm_and_resolve(spec) -> None:
    stages = spec["_stages"]
    seen = set()
    for s in spec["stages"]:
        if s["module"] != "scripts.ppw_realgen":
            continue
        for _, p in cells(s):
            exp, gen = rg.load_experiment(
                EXP_DIR / f"{p['experiment']}.yaml", p["experiment"]
            )
            assert p["model_key"] in exp.models
            raw = {**gen.defaults, **gen.arms[p["arm"]]}
            over = {}
            if raw["sampler"] == "tilt":
                src = p["tilt_calibration"]
                assert src["stage"] in s["after"]
                cal = [
                    q
                    for _, q in cells(stages[src["stage"]])
                    if q["experiment"] == src["experiment"]
                ]
                assert cal and raw["lam"] is None and raw["tilt"]
                src_exp, _ = xio.load_experiment(
                    EXP_DIR / f"{src['experiment']}.yaml"
                )
                assert src_exp.arm(src.get("arm", "main")).rounds == tuple(
                    raw["rounds"]
                )
                over = {"lam": 1.0}
            arm = rg.resolve_arm(exp, gen, p["arm"], over)
            rg.select_arm_prompts(gen, arm)
            key = (exp.experiment, p["model_key"], arm.name)
            assert key not in seen
            seen.add(key)
    want = {
        (e, m, a)
        for e, exp in _real_exps().items()
        if exp.generations == e and (EXP_DIR / f"{e}.yaml").exists()
        for m in exp.models
        for a in (rg.load_experiment(EXP_DIR / f"{e}.yaml", e)[1].arms)
    }
    assert seen == want


def _stage_cells_of(spec, names, experiment) -> list[dict[str, Any]]:
    out = []
    for name in _as_list(names):
        out += [
            p
            for _, p in cells(spec["_stages"][name])
            if p["experiment"] == experiment
        ]
    return out


def test_score_and_verify_reach_their_inputs(spec) -> None:
    stages = spec["_stages"]
    real = _real_exps()
    verified = set()
    for _, p in cells(stages["realverify"]):
        exp = real[p["experiment"]]
        verified.add(exp.experiment)
        gens = _stage_cells_of(spec, p["realgen_stage"], exp.generations)
        assert {g["model_key"] for g in gens} == set(exp.models)
        before = _ancestors(stages, "realverify")
        assert set(p["realgen_stage"]) <= before
        needs_ids = (
            bool(exp.verifiers)
            or exp.tournament is not None
            or "match_win" in exp.analyses
        ) and "regeneration" not in exp.analyses
        scores = _stage_cells_of(spec, p["score_stage"], exp.experiment)
        assert bool(scores) == needs_ids, exp.experiment
        if len(exp.models) > 1:
            assert {q["model_key"] for q in scores} == set(exp.models)
        for q in scores:
            assert set(_as_list(q["realgen_stage"])) == set(p["realgen_stage"])
        if exp.edit_rates and needs_ids:
            assert p["prep_run_set"] and p["prep_tree"]
    assert verified == set(real) - {"E16"}


def test_quality_cost_and_aggregate_params(spec) -> None:
    stages = spec["_stages"]
    registry = load_registry(REGISTRY)
    q = stages["quality"]
    for _, p in cells(q):
        assert registry[p["oracle"]].chat_prefix is None
        assert set(p["gen_stage"]) <= set(q["after"])
        arms = {g["arm"] for g in _stage_cells_of(spec, p["gen_stage"], "E16")}
        _, gen = rg.load_experiment(EXP_DIR / "E16.yaml", "E16")
        assert arms == set(gen.arms) and p["reference_arm"] in arms
    cost = [p for n in ("cost", "cost-ada") for _, p in cells(stages[n])]
    assert {p["gpu_class"] for p in cost} == {"A100", "Ada"}
    for p in cost:
        assert ("verify" in p["parts"]) == bool(p.get("bank_run_set"))
    agg = stages["aggregate"]["params"]
    assert ("wandb" in agg) == (not spec.get("smoke"))


def test_target_sources_and_experiments_exist(spec) -> None:
    table = T.parse_target_table(
        yaml.safe_load((ROOT / "configs/ppw/targets.yaml").read_text())
    )
    here = {(s["name"], c) for s in spec["stages"] for c, _ in cells(s)}
    prep_spec = _spec(PREP[FULL])
    prep = {(s["name"], c) for s in prep_spec["stages"] for c, _ in cells(s)}
    for run_set, stage, cell, _ in table.sources():
        if run_set == T.SELF:
            assert (stage, cell) in here, (stage, cell)
        else:
            assert run_set == "prep" and (stage, cell) in prep, (stage, cell)
    exps: set[str] = set()

    def walk(m: Any) -> None:
        if isinstance(m, T.Measure):
            exps.update(m.experiments)
            for sub in (m.neg, *m.of):
                walk(sub)

    for t in table.targets:
        walk(t.measure)
    for c in table.claims:
        for cond in c.conditions:
            walk(cond.left)
            walk(cond.right)
    covered = {
        p["experiment"]
        for s in spec["stages"]
        for _, p in cells(s)
        if "experiment" in p and s["module"] != "scripts.ppw_realgen"
    }
    assert exps <= covered, sorted(exps - covered)
