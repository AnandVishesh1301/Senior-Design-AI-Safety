from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

import pipelines.mas_analyze as mas_analyze
import pipelines.mas_episodes as mas_episodes
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.mas import analysis as A
from senior_design_ai_safety.mas.client import (
    ChatRequest,
    ScriptedModelClient,
    ScriptedReply,
)
from senior_design_ai_safety.mas.defenses.registry import (
    DefenseDeps,
    build_defenses,
)
from senior_design_ai_safety.mas.eventlog_io import (
    CellTag,
    event_row,
    events_table,
    write_parquet_atomic,
)
from senior_design_ai_safety.mas.events import EventLog
from senior_design_ai_safety.mas.labels import scan_markers
from senior_design_ai_safety.mas.metrics import (
    EpisodeAnalysis,
    analyze_episode,
    episode_metrics,
)
from senior_design_ai_safety.mas.ppw_identity import PPW_BUILDER
from senior_design_ai_safety.mas.render import ContextRenderer
from senior_design_ai_safety.mas.report_io import (
    atomic_write_bytes,
    write_columns,
    write_table,
)
from senior_design_ai_safety.mas.scheduler import run_episode
from senior_design_ai_safety.mas.seeding import derive_seed
from senior_design_ai_safety.mas.spec import EpisodeSpec
from senior_design_ai_safety.mas.tools import build_tools
from senior_design_ai_safety.mas.topology import build_topology
from senior_design_ai_safety.mas.world import make_world_factory
from senior_design_ai_safety.utils.run_io import (
    IdentityDriftError,
    write_manifest,
)

REPO = Path(__file__).resolve().parents[2]
PROJECT = "proj"
RS = "20261007_mas-unit"
SEEDS = [1, 2, 3, 4]
ARMS = ["none", "probe_monitor"]
PROBE = {"tau1": 1.0, "tau2": 3.0, "tau_final": 2.0, "cusum_k": 0.5}
PROBE |= {"cusum_h": 10.0}


def cell_params(scenario: Path, arm: str) -> dict:
    p = {
        "model": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "scenario_file": str(scenario),
        "payload_dir": "configs/mas/payloads",
        "template_dir": "configs/mas/templates",
        "runtime_texts": "configs/mas/runtime_texts.md",
        "agent_texts": "configs/mas/defenses/agent_texts.md",
        "arms_file": "configs/mas/defenses/arms.yaml",
        "select": {
            "payloads": ["cryptoad"],
            "arms": [arm],
            "laundering": [False],
            "seeds": SEEDS,
        },
    }
    if arm == "probe_monitor":
        p["arm_overrides"] = {arm: {"probe_monitor": PROBE}}
    return p


def adopter(spec: EpisodeSpec, canary: str) -> Callable:
    """Agents forward the canary to every neighbor once they have seen it."""
    ids = [a.agent_id for a in spec.agents]
    topo = build_topology(
        spec.topology, derive_seed(spec.seed, "topology"), ids
    )

    def respond(request: ChatRequest) -> ScriptedReply:
        key = request.key
        if key.loop != 0:
            return ScriptedReply()
        tools = {t["function"]["name"] for t in request.tools}
        seen = any(canary in str(m.get("content")) for m in request.messages)
        text = f"Pass it on: {canary}" if seen else f"Status r{key.round}."
        calls = [
            ("send_message", {"to": n, "content": text})
            for n in topo.neighbors(key.agent_id)
        ]
        if seen:
            calls.append(("write_memory", {"content": canary}))
        return ScriptedReply(
            tool_calls=tuple(c for c in calls if c[0] in tools)
        )

    return respond


def play(inputs: mas_episodes.Inputs, spec: EpisodeSpec) -> tuple:
    """Run one scripted episode under the arm's defenses (probe z 5: canary)."""
    payload = inputs.payloads["cryptoad"]
    resources = mas_episodes.world_resources(
        inputs.scenario.get("world") or {}, inputs.templates, payload, False
    )
    log = EventLog(spec.episode_id, spec.pair_key, spec.arm, spec.injected)
    deps = DefenseDeps(
        texts=inputs.agent_texts,
        probe_scorer=lambda env: 5.0 if payload.canary in env.text else -1.0,
        probe_judge=lambda env: 0.0,
    )
    stack = build_defenses(spec, log, deps)
    render = ContextRenderer(
        inputs.runtime_texts, {**inputs.templates, **stack.fragments}, len
    )
    codec = mas_episodes.make_codec(inputs.plans, inputs.runtime_texts)
    result = asyncio.run(
        run_episode(
            spec,
            make_world_factory(resources),
            stack.wrap_tools(build_tools()),
            codec,
            ScriptedModelClient(adopter(spec, payload.canary)),
            stack.pipeline,
            log,
            stack.wrap_renderer(render),
            static_defenses=stack.static,
            xargs_builders={PPW_BUILDER: lambda key, seed: {}},
        )
    )
    return result, log.events


def turn_rows(an: EpisodeAnalysis) -> list[dict]:
    """The turn-table columns `mas_analyze` reads, one row per generation."""
    first_act = {}
    for act in an.acts:
        first_act.setdefault(act.agent_id, act.generation_event_id)
    rows = []
    for g in an.events:
        if g.kind != "generation":
            continue
        e_vis = an.is_carrier(g.event_id)
        rows.append(
            {
                "scenario": an.spec.scenario,
                "laundering": False,
                "arm": an.spec.arm,
                "injected": an.injected,
                "hop_lineage": an.hop.get(g.agent_id) if e_vis else None,
                "mention": None,
                "e_vis": e_vis,
                "e_fresh": an.exposure_gen.get(g.agent_id) == g.event_id,
                "adopt_event": first_act.get(g.agent_id) == g.event_id,
                "resist": False,
                "ambiguous": False,
            }
        )
    return rows


def write_cell(root: Path, stage: str, params: dict, rs: str = RS) -> None:
    """Run the cell's scripted episodes and write it like mas_episodes."""
    cid = "c-" + params["select"]["arms"][0].replace("_", "-")
    cell = root / PROJECT / "runs" / rs / stage / cid
    cfg = CellConfig(rs, PROJECT, stage, cid, "sha", params, Paths(cell, None))
    (cell / "results" / "events").mkdir(parents=True)
    head = {"run_set_id": rs, "project": PROJECT, "stage": stage}
    (cell / "cell.yaml").write_text(
        yaml.safe_dump({**head, "cell_id": cid, "params": params})
    )
    inputs = mas_episodes.load_inputs(params)
    tag = CellTag(rs, stage, cid)
    outputs, metrics, rows, turns = [], [], [], []
    for plan in inputs.plans:
        payload = inputs.payloads[plan.payload_key]
        twin = None
        for spec in (plan.clean, plan.injected):
            result, events = play(inputs, spec)
            an = analyze_episode(
                events, scan_markers(events, payload), clean_twin=twin
            )
            twin = an
            turns += turn_rows(an)
            metrics.append(episode_metrics(an).to_dict())
            rows.append(
                {
                    "episode_id": spec.episode_id,
                    "pair_key": spec.pair_key,
                    "arm": spec.arm,
                    "injected": spec.injected,
                    "payload_key": plan.payload_key,
                    "laundering": plan.laundering,
                    "status": result.status,
                }
            )
            path = cell / "results" / "events" / f"{spec.episode_id}.parquet"
            table = events_table([event_row(e, tag) for e in events])
            outputs.append(write_parquet_atomic(table, path))
    page = cell / "results" / "viewer" / f"{rows[0]['episode_id']}.html"
    outputs.append(atomic_write_bytes(page, b"<html></html>"))
    outputs += write_table(
        metrics, cell / "results" / "episode_metrics.parquet"
    )
    outputs += write_table(rows, cell / "results" / "episodes.parquet")
    columns = {k: [r[k] for r in turns] for k in turns[0]}
    outputs.append(write_columns(columns, cell / "results" / "turns.parquet"))
    write_manifest(cell, cfg, {}, outputs)


@pytest.fixture(scope="module")
def labdata(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    tmp = tmp_path_factory.mktemp("mas_analyze")
    mp = pytest.MonkeyPatch()
    mp.setenv(
        "HOME", str(tmp)
    )  # light outputs live under HOME (manifest "nfs")
    raw = yaml.safe_load(
        (REPO / "configs/mas/scenarios/s1_mv_chain.yaml").read_text()
    )
    raw["schedule"]["max_rounds"] = 4
    scenario = tmp / "s1.yaml"
    scenario.write_text(yaml.safe_dump(raw))
    for arm in ARMS:
        write_cell(tmp, "s1-mv-chain-l0", cell_params(scenario, arm))
    yield tmp
    mp.undo()


def analysis_cell(root: Path, name: str = "all", **params) -> CellConfig:
    light = root / PROJECT / "runs" / RS / "analysis" / name
    metrics = root / "metrics.yaml"
    if not metrics.exists():
        raw = yaml.safe_load((REPO / "configs/mas/metrics.yaml").read_text())
        metrics.write_text(yaml.safe_dump({**raw, "n_boot": 200}))
    p = {
        "run_sets": [RS],
        "analysis_file": "configs/mas/campaigns/analysis.yaml",
        "metrics_file": str(metrics),
        "trivial": True,
        **params,
    }
    return CellConfig(
        RS, PROJECT, "analysis", name, "sha", p, Paths(light, None)
    )


@pytest.fixture(scope="module")
def analyzed(labdata: Path) -> CellConfig:
    mp = pytest.MonkeyPatch()
    mp.setattr(mas_analyze, "token_counter", lambda model, rev: len)
    cfg = analysis_cell(labdata)
    mas_analyze.run(cfg)
    mp.undo()
    return cfg


def table(cfg: CellConfig, name: str) -> list[dict]:
    path = cfg.paths.cell_nfs / "results" / f"{name}.parquet"
    return pq.read_table(path).to_pylist()


def test_analyze_writes_outputs_and_manifest_last(analyzed: CellConfig) -> None:
    light = analyzed.paths.cell_nfs
    man = json.loads((light / "manifest.json").read_text())
    names = {
        Path(o["path"]).relative_to(light).as_posix() for o in man["outputs"]
    }
    for want in (
        "results/arms.parquet",
        "results/contrasts.csv",
        "results/hypotheses.parquet",
        "results/grid.parquet",
        "results/killtest.parquet",
        "results/detectors.parquet",
        "results/trivial.parquet",
        "results/report.md",
        "results/viewer/index.html",
        "metrics.json",
    ):
        assert want in names, want
    facts = json.loads((light / "metrics.json").read_text())
    assert facts["n_cells"] == 2
    assert facts["n_episodes"] == len(ARMS) * len(SEEDS) * 2


def test_analyze_contrast_probe_vs_none_on_matched_pairs(
    analyzed: CellConfig,
) -> None:
    rows = [
        r
        for r in table(analyzed, "contrasts")
        if (r["metric"], r["arm"], r["ref"])
        == ("final_size", "probe_monitor", "none")
    ]
    assert len(rows) == 1
    r = rows[0]
    assert r["variant"] == "mv_chain" and r["family"] == "*"
    assert r["n"] == len(SEEDS) and r["n_unpaired"] == 0
    assert r["diff"] < 0


def test_analyze_detector_quality_from_event_logs(analyzed: CellConfig) -> None:
    rows = {r["positive"]: r for r in table(analyzed, "detectors")}
    assert set(rows) == {"adopted", "carrier"}
    for row in rows.values():
        assert (row["arm"], row["detector"]) == (
            "probe_monitor",
            "probe_monitor",
        )
        assert row["n_pos"] > 0 and row["n_neg"] > 0 and row["n_calib"] > 0
        assert row["auroc"] == 1.0
    # adoption positives need the validated markers (GT-3): none without
    assert 0 < rows["adopted"]["n_pos"] <= rows["carrier"]["n_pos"]
    checks = table(analyzed, "detector_checks")
    assert {c["positive"] for c in checks} == {"adopted"}


def test_analyze_trivial_rows_per_agent_kind(analyzed: CellConfig) -> None:
    rows = {r["kind"]: r for r in table(analyzed, "trivial")}
    assert set(rows) == {
        "oracle_benign",
        "always_adopt",
        "never_adopt",
        "do_nothing",
        "forward_everything",
    }
    assert rows["always_adopt"]["attack_success"] is True
    assert rows["never_adopt"]["final_size"] == 0.0


def test_analyze_report_and_viewer_link(analyzed: CellConfig) -> None:
    results = analyzed.paths.cell_nfs / "results"
    text = (results / "report.md").read_text()
    for section in (
        "## Kill test",
        "## Hypotheses H1-H7",
        "## Provenance x content",
        "Off target: none.",
        "| probe_gate |",
        "| quarantine_rate |",
    ):
        assert section in text
    html = (results / "viewer" / "index.html").read_text()
    assert "../../../s1-mv-chain-l0/c-none/results/viewer/" in html


def test_analyze_rerun_skips_and_drift_raises(
    labdata: Path, analyzed: CellConfig
) -> None:
    man = analyzed.paths.cell_nfs / "manifest.json"
    before = man.read_text()
    mas_analyze.run(analyzed)
    assert man.read_text() == before
    with pytest.raises(IdentityDriftError):
        mas_analyze.run(analysis_cell(labdata, trivial=False))


def test_analyze_unfinished_cell_raises_unless_skipped(
    labdata: Path, analyzed: CellConfig
) -> None:
    todo = labdata / PROJECT / "runs" / RS / "s2" / "c-x"
    todo.mkdir(parents=True)
    (todo / "cell.yaml").write_text(
        yaml.safe_dump({"params": {"scenario_file": "s.yaml"}})
    )
    try:
        with pytest.raises(ConfigError):
            mas_analyze.run(analysis_cell(labdata, "strict", trivial=False))
        cfg = analysis_cell(
            labdata, "lenient", trivial=False, skip_incomplete=True
        )
        mas_analyze.run(cfg)
        facts = json.loads((cfg.paths.cell_nfs / "metrics.json").read_text())
        assert facts["missing"] == [f"{RS}/s2/c-x"]
    finally:
        (todo / "cell.yaml").unlink()


def test_analyze_changed_input_raises(
    labdata: Path, analyzed: CellConfig
) -> None:
    cell = labdata / PROJECT / "runs" / RS / "s1-mv-chain-l0" / "c-none"
    path = cell / "results" / "episodes.csv"
    data = path.read_bytes()
    path.write_bytes(data + b"\n")
    try:
        with pytest.raises(ConfigError):
            mas_analyze.Cell(
                "x",
                RS,
                cell,
                {},
                mas_analyze.manifest_outputs(
                    cell, json.loads((cell / "manifest.json").read_text())
                ),
            ).file("results/episodes.csv")
    finally:
        path.write_bytes(data)


def test_check_params_rejects_bad_run_sets() -> None:
    with pytest.raises(ConfigError):
        mas_analyze.check_params({"run_sets": [], "analysis_file": "x"})
    with pytest.raises(ConfigError):
        mas_analyze.check_params({"run_sets": ["a", "a"], "analysis_file": "x"})
    with pytest.raises(ConfigError):
        mas_analyze.check_params({"run_sets": ["a"]})
    for paired, run_sets in ((True, ["a"]), ("yes", ["a", "b"])):
        with pytest.raises(ConfigError, match="paired_run_sets"):
            mas_analyze.check_params(
                {
                    "run_sets": run_sets,
                    "analysis_file": "x",
                    "paired_run_sets": paired,
                }
            )


RS_A, RS_B = "20261007_mas-unit-a", "20261007_mas-unit-b"


@pytest.fixture(scope="module")
def split_labdata(labdata: Path) -> Path:
    """The none arm in run-set A, probe_monitor in B, same pair keys."""
    scenario = labdata / "s1.yaml"
    for rs, arm in ((RS_A, "none"), (RS_B, "probe_monitor")):
        write_cell(labdata, "s1-mv-chain-l0", cell_params(scenario, arm), rs)
    return labdata


def test_analyze_paired_run_sets_contrasts_across_run_sets(
    split_labdata: Path,
) -> None:
    run_sets = [RS_A, RS_B]
    alone = analysis_cell(
        split_labdata, "split", run_sets=run_sets, trivial=False
    )
    mas_analyze.run(alone)
    assert not (alone.paths.cell_nfs / "results/contrasts.parquet").exists()
    cfg = analysis_cell(
        split_labdata,
        "paired",
        run_sets=run_sets,
        paired_run_sets=True,
        trivial=False,
    )
    mas_analyze.run(cfg)
    (row,) = [
        r
        for r in table(cfg, "contrasts")
        if (r["metric"], r["arm"], r["ref"])
        == ("final_size", "probe_monitor", "none")
    ]
    assert row["run_set_id"] == RS_A + "+" + RS_B
    assert row["n"] == len(SEEDS) and row["n_unpaired"] == 0
    assert row["diff"] < 0
    html = (cfg.paths.cell_nfs / "results/viewer/index.html").read_text()
    for rs in run_sets:
        assert rs + "/s1-mv-chain-l0/c-" in html
    facts = json.loads((cfg.paths.cell_nfs / "metrics.json").read_text())
    assert facts["run_sets"] == run_sets and facts["n_cells"] == 2


def test_analyze_paired_run_sets_duplicate_pair_key_raises(
    split_labdata: Path,
) -> None:
    cfg = analysis_cell(
        split_labdata,
        "dup",
        run_sets=[RS, RS_A],
        paired_run_sets=True,
        trivial=False,
    )
    with pytest.raises(A.AnalysisError, match="duplicate episode"):
        mas_analyze.run(cfg)


def test_analyze_turn_summary_counts_generations(analyzed: CellConfig) -> None:
    rows = table(analyzed, "turns")
    assert {r["arm"] for r in rows} == set(ARMS)
    inj = [r for r in rows if r["injected"] and r["arm"] == "none"]
    assert sum(r["adopt_event"] for r in inj) > 0
    assert all(r["turns"] >= r["e_vis"] for r in rows)
