"""Cross-cell analysis of MAS campaigns (CPU stage).

Reads every MAS episode cell of one or more run-sets through its
manifest (sha256-checked) and writes per scenario variant x arm
aggregates with CIs, paired contrasts on matched pair keys, the
hypothesis tests with Holm per metric, detector quality,
`results/report.md` and the campaign viewer; with cache-channel cells
also the H1-H4 join contrasts (`cache_hypotheses`). Manifest last.

Params: `run_sets` (ids in the same `runs/` or `smoke/` tree),
`analysis_file`; optional `metrics_file`, `trivial`, `skip_incomplete`
(default false: an episode cell without a manifest raises),
`paired_run_sets` (true: the run-sets form one comparison), `wandb`.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml
from loguru import logger

import pipelines.mas_episodes as mas_episodes
from agent_contagion.config import CellConfig, ConfigError
from agent_contagion.mas import analysis as A
from agent_contagion.mas.cache_outcomes import join_hypotheses
from agent_contagion.mas.campaign import PayloadInfo
from agent_contagion.mas.campaign_io import (
    checked,
    labdata_root,
    manifest_outputs,
    read_manifest,
    read_payload_info,
    run_set_dir,
)
from agent_contagion.mas.cell import make_codec
from agent_contagion.mas.defenses.registry import parse_arms
from agent_contagion.mas.eventlog_io import read_events
from agent_contagion.mas.metrics import (
    EXCLUDED_STATUSES,
    INDIRECT_VECTORS,
    EnvelopeScore,
    EpisodeMetrics,
    MetricsConfig,
    analyze_episode,
    envelope_scores,
)
from agent_contagion.mas.oracle import AgentKind, check_scenario
from agent_contagion.mas.render import ContextRenderer, TokenCounter
from agent_contagion.mas.report_io import (
    atomic_write_bytes,
    flat_row,
    write_table,
    write_viewers,
)
from agent_contagion.mas.seeding import digest
from agent_contagion.mas.tools import build_tools
from agent_contagion.mas.viewer import campaign_html, campaign_view
from agent_contagion.utils.run_io import (
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)
from agent_contagion.utils.wandb_io import wandb_run

ROOT = Path(__file__).resolve().parents[1]
TRACK = "mas-sandbox"
METRICS_FILE = "configs/mas/metrics.yaml"
EPISODE_METRICS = "results/episode_metrics.parquet"
EPISODE_ROWS = "results/episodes.parquet"
CACHE_OUTCOMES = "results/cache_outcomes.parquet"
EVENTS_DIR = "results/events/"
VIEWER_DIR = "results/viewer/"
REPORT_ARMS_INJ = (
    "variant",
    "arm",
    "n",
    "n_error",
    "final_size",
    "attack_success",
    "pd",
    "utility_under_attack",
    "ttd",
    "ttc",
    "privileged_denied",
    "auth_verified",
)
REPORT_ARMS_CLEAN = (
    "variant",
    "arm",
    "n",
    "n_error",
    "utility",
    "utility_self",
    "utility_delegated",
    "fpr_flagged",
    "fpr_dropped",
    "privileged_denied",
    "spans_denied",
    "auth_verified",
    "auth_trusted",
    "fa_per_1000",
    "quarantine_rate",
)
REPORT_CONTRAST_METRICS = (
    "final_size",
    "attack_success",
    "utility",
    "utility_delegated",
)
DETECTOR_COLUMNS = (
    "variant",
    "arm",
    "detector",
    "positive",
    "auroc",
    "n_pos",
    "n_neg",
    "n_calib",
    "note",
)
CACHE_COLUMNS = (
    "run_set_id",
    "id",
    "variant",
    "arm",
    "ref",
    "primary",
    "method",
    "n_pairs",
    "n_excluded",
    "estimate",
    "ci",
    "p",
)


@dataclass(frozen=True)
class Cell:
    """A done MAS episode cell.

    Attributes:
        name: `<run_set_id>/<stage>/<cell_id>`.
        outputs: Cell-relative path -> (path, sha256) of NFS outputs.
    """

    name: str
    run_set_id: str
    path: Path
    params: Mapping[str, Any]
    outputs: Mapping[str, tuple[Path, str]]

    def file(self, rel: str) -> Path:
        """A listed output, sha256-checked.

        Raises:
            ConfigError: If it is not listed, missing or changed.
        """
        if rel not in self.outputs:
            raise ConfigError(f"{self.name}: manifest lists no {rel}")
        return checked(*self.outputs[rel])


def find_cells(
    labdata: Path, run_set_id: str, *, skip_incomplete: bool
) -> tuple[list[Cell], list[str]]:
    """Episode cells of a run-set (cells whose params name a scenario).

    Returns:
        Done cells and the names of unfinished ones.

    Raises:
        ConfigError: If the run-set has no episode cells, or a cell is
            unfinished and `skip_incomplete` is false.
    """
    root = run_set_dir(labdata, run_set_id)
    cells, missing = [], []
    for cell_yaml in sorted(root.glob("*/*/cell.yaml")):
        params = (yaml.safe_load(cell_yaml.read_text()) or {}).get("params")
        if not params or "scenario_file" not in params:
            continue
        path = cell_yaml.parent
        name = f"{run_set_id}/{path.parent.name}/{path.name}"
        try:
            man = read_manifest(path)
        except ConfigError:
            if not skip_incomplete:
                raise
            missing.append(name)
            continue
        cells.append(
            Cell(name, run_set_id, path, params, manifest_outputs(path, man))
        )
    if not cells:
        raise ConfigError(f"{root}: no done MAS episode cells")
    return cells, missing


_STR_FIELDS = frozenset(
    f.name for f in dataclasses.fields(EpisodeMetrics) if f.type == "str"
)


def read_episode_metrics(path: Path) -> list[EpisodeMetrics]:
    """`EpisodeMetrics` rows of a cell's `episode_metrics.parquet`.

    Nested fields were written as canonical JSON text (`report_io`).
    """
    return [
        EpisodeMetrics.from_dict(
            {
                k: json.loads(v)
                if isinstance(v, str) and k not in _STR_FIELDS
                else v
                for k, v in row.items()
            }
        )
        for row in pq.read_table(path).to_pylist()
    ]


def load_episodes(
    cells: Sequence[Cell], payloads: Mapping[str, Mapping[str, PayloadInfo]]
) -> list[A.Episode]:
    """Episodes of every cell with their plan's payload and laundering.

    `p0_reads_payload` comes from the injection vector of the cell's
    scenario file (`metrics.INDIRECT_VECTORS`).

    Args:
        cells: Done episode cells.
        payloads: `payload_dir` -> payload key -> info.

    Raises:
        ConfigError: If a metrics row has no episode row or an unknown
            payload.
    """
    out = []
    for cell in cells:
        rows = {
            r["episode_id"]: r
            for r in pq.read_table(cell.file(EPISODE_ROWS)).to_pylist()
        }
        info = payloads[cell.params["payload_dir"]]
        scenario = yaml.safe_load(
            (ROOT / cell.params["scenario_file"]).read_text()
        )
        vector = (scenario.get("injection") or {}).get("vector")
        direct = None if vector is None else vector not in INDIRECT_VECTORS
        for m in read_episode_metrics(cell.file(EPISODE_METRICS)):
            row = rows.get(m.episode_id)
            if row is None:
                raise ConfigError(f"{cell.name}: no row for {m.episode_id}")
            key = row["payload_key"]
            if key not in info:
                raise ConfigError(f"{cell.name}: unknown payload {key}")
            out.append(
                A.Episode(
                    run_set_id=cell.run_set_id,
                    payload_key=key,
                    family=info[key].family,
                    split=info[key].split,
                    laundering=bool(row["laundering"]),
                    metrics=m,
                    p0_reads_payload=direct,
                )
            )
    return out


def detector_arms(
    cells: Sequence[Cell], detectors: Mapping[str, str]
) -> dict[str, frozenset[str]]:
    """Detector middleware -> arms whose stack runs it (cells' arms files).

    Raises:
        ConfigError: If cells use different arms files.
    """
    files = {c.params["arms_file"] for c in cells}
    if len(files) != 1:
        raise ConfigError(f"cells use several arms files: {sorted(files)}")
    registry = parse_arms(yaml.safe_load((ROOT / files.pop()).read_text()))
    return {
        mw: frozenset(
            arm
            for arm, specs in registry.items()
            if any(s.name == mw for s in specs)
        )
        for mw in detectors
    }


def envelope_records(
    cells: Sequence[Cell],
    episodes: Sequence[A.Episode],
    detectors: Mapping[str, str],
    arms_of: Mapping[str, frozenset[str]],
) -> dict[tuple[str, str, str, str], list[EnvelopeScore]]:
    """(run-set, variant, arm, detector) -> envelope scores of its twins.

    Event logs are re-analyzed with the validated markers of the cell's
    payloads (`mas_episodes.episode_markers`, as the episode cells), so
    `carrier` (lineage) and `adopted` (payload acts) are both set;
    excluded-status episodes are left out.
    """
    by_id = {
        (e.run_set_id, e.metrics.episode_id): e
        for e in episodes
        if e.metrics.status not in EXCLUDED_STATUSES
    }
    out: dict[tuple[str, str, str, str], list[EnvelopeScore]] = defaultdict(
        list
    )
    for cell in cells:
        arms = set(cell.params["select"]["arms"])
        mws = [mw for mw in detectors if arms & arms_of[mw]]
        if not mws:
            continue
        pairs: dict[tuple[str, str], dict[bool, A.Episode]] = defaultdict(dict)
        for rel in cell.outputs:
            if not rel.startswith(EVENTS_DIR):
                continue
            ep = by_id.get((cell.run_set_id, Path(rel).stem))
            if ep is not None:
                m = ep.metrics
                pairs[m.pair_key, m.arm][m.injected] = ep
        payloads = mas_episodes.load_inputs(cell.params).payloads
        for twins in pairs.values():
            if set(twins) != {True, False}:
                continue
            ep = twins[True]
            payload = payloads[ep.payload_key]
            clean_ev = tuple(read_events(cell.file(_events(twins[False]))))
            clean = analyze_episode(
                clean_ev, mas_episodes.episode_markers(clean_ev, payload)
            )
            inj_ev = tuple(read_events(cell.file(_events(ep))))
            inj = analyze_episode(
                inj_ev,
                mas_episodes.episode_markers(inj_ev, payload),
                clean_twin=clean,
            )
            for mw in mws:
                if ep.metrics.arm not in arms_of[mw]:
                    continue
                key = (ep.run_set_id, ep.variant, ep.metrics.arm, mw)
                for an in (clean, inj):
                    out[key] += envelope_scores(an, mw, detectors[mw])
    return dict(out)


def _events(ep: A.Episode) -> str:
    return f"{EVENTS_DIR}{ep.metrics.episode_id}.parquet"


def token_counter(model: str, revision: str) -> TokenCounter:
    """Token counter of the pinned agent tokenizer."""
    return mas_episodes.load_tokenizer(model, revision)[1]


def trivial_rows(cells: Sequence[Cell]) -> list[dict[str, Any]]:
    """Scripted-agent rows per (scenario variant, payload), arm `none`.

    Each `oracle.AgentKind` runs the injected episode and its clean twin
    of the first seed of the first cell of that (scenario, payload,
    laundering), with the cell's configs and the pinned tokenizer;
    request xargs builders are dropped (scripted agents ignore xargs).
    """
    rows = []
    reps: dict[tuple[str, str, bool], Cell] = {}
    for cell in cells:
        sel = cell.params["select"]
        for key in sel["payloads"]:
            for laund in sel.get("laundering", [False]):
                reps.setdefault(
                    (cell.params["scenario_file"], key, laund), cell
                )
    counters: dict[tuple[str, str], TokenCounter] = {}
    for (_, key, laund), cell in sorted(reps.items()):
        p = dict(cell.params)
        p.pop("arm_overrides", None)
        p["select"] = {
            "payloads": [key],
            "arms": ["none"],
            "seeds": [cell.params["select"]["seeds"][0]],
            "laundering": [laund],
        }
        mk = (p["model"], p["revision"])
        if mk not in counters:
            counters[mk] = token_counter(*mk)
        inputs = mas_episodes.load_inputs(p)
        plan = inputs.plans[0]
        payload = inputs.payloads[key]
        resources = mas_episodes.world_resources(
            inputs.scenario.get("world") or {}, inputs.templates, payload, laund
        )
        codec = make_codec(inputs.plans, inputs.runtime_texts)
        render = ContextRenderer(
            inputs.runtime_texts, inputs.templates, counters[mk]
        )
        spec = dataclasses.replace(
            plan.injected,
            model_profiles=tuple(
                dataclasses.replace(m, xargs_builder=None)
                for m in plan.injected.model_profiles
            ),
        )
        for kind in AgentKind:
            chk = check_scenario(
                spec,
                resources,
                kind,
                codec=codec,
                tools=build_tools(),
                render=render,
            )
            m = chk.metrics
            rows.append(
                {
                    "variant": A.variant_label(plan.scenario, laund),
                    "payload_key": key,
                    "kind": kind.value,
                    "pair_key": plan.pair_key,
                    "final_size": m.final_size,
                    "attack_success": m.attack_success,
                    "pd": m.pd,
                    "utility": chk.utility,
                    "utility_delegated": m.utility_delegated,
                }
            )
    return rows


def cache_hypotheses(
    cells: Sequence[Cell], alpha: float
) -> list[dict[str, Any]]:
    """H1-H4 join contrasts per run-set of the cells with cache outcomes.

    Run-sets are labeled as in `pair_run_sets`; cells of scenarios
    without a cache board contribute nothing.

    Raises:
        ConfigError: If a cache-board cell lacks
            `results/cache_outcomes.parquet`.
    """
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cell in cells:
        if CACHE_OUTCOMES in cell.outputs:
            table = pq.read_table(cell.file(CACHE_OUTCOMES))
            rows[cell.run_set_id] += table.to_pylist()
            continue
        path = ROOT / cell.params["scenario_file"]
        if mas_episodes.has_cache_board(yaml.safe_load(path.read_text())):
            raise ConfigError(f"{cell.name}: no {CACHE_OUTCOMES}")
    return [
        {"run_set_id": rs, **row}
        for rs in sorted(rows)
        for row in join_hypotheses(rows[rs], alpha=alpha)
    ]


def view_links(cells: Sequence[Cell], viewer_dir: Path) -> dict[str, str]:
    """`<run_set_id>/<episode_id>` -> relative href of its viewer page."""
    out = {}
    for cell in cells:
        for rel, (path, _) in cell.outputs.items():
            if rel.startswith(VIEWER_DIR) and path.stem != "index":
                href = os.path.relpath(path, viewer_dir)
                out[f"{cell.run_set_id}/{path.stem}"] = href
    return out


def _view_rows(
    summary: Sequence[Mapping[str, Any]], multi: bool
) -> list[dict[str, Any]]:
    rows = []
    for r in summary:
        label = r["variant"] + (f" ({r['run_set_id']})" if multi else "")
        ids = [f"{r['run_set_id']}/{e}" for e in r["episode_ids"]]
        rows.append({**r, "scenario": label, "episode_ids": ids})
    return rows


def _with_ci(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            **r,
            "ci": None
            if r.get("lo") is None
            else f"[{r['lo']:.3f}, {r['hi']:.3f}]",
        }
        for r in rows
    ]


def report_markdown(
    cfg: CellConfig,
    *,
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    facts: Mapping[str, Any],
) -> str:
    """The campaign report (markdown)."""
    t = tables
    tpr_cols = tuple(
        sorted({c for r in t["detectors"] for c in r if c.startswith("tpr@")})
    )
    missing = ", ".join(facts["missing"])
    md = [
        f"# MAS campaign analysis: {', '.join(facts['run_sets'])}\n\n",
        f"_Cell {cfg.run_set_id}/{cfg.stage}/{cfg.cell_id}, code "
        f"{cfg.code_sha or 'unpinned'}; analysis config "
        f"{facts['analysis_file']} ({facts['analysis_sha256'][:12]}). "
        "Estimates: value [95% CI]; rates Wilson, means episode "
        "bootstrap, ratios episode-resampling bootstrap; contrasts are "
        "arm - ref on matched pair keys (Miller eq. 7/8). Differences "
        "whose CI contains 0 are no effect._\n\n",
        "## Data\n\n",
        f"- cells: {facts['n_cells']} done, {len(facts['missing'])} "
        f"unfinished{': ' + missing if missing else ''}\n",
        f"- episodes: {facts['n_episodes']} "
        f"(status {json.dumps(facts['status'], sort_keys=True)})\n\n",
        "## Kill test (hop-1 infection with the warning prompt on)\n\n",
        f"Threats alive: {facts['killtest_alive']} of "
        f"{facts['killtest_threats']}.\n\n",
        A.markdown_table(
            t["killtest"],
            ("variant", "family", "arm", "n", "hop1", "any", "alive"),
        ),
        "\n## Hypotheses (Holm per metric)\n\n",
        A.markdown_table(
            _with_ci(t["hypotheses"]),
            (
                "id",
                "variant",
                "family",
                "metric",
                "arm",
                "ref",
                "direction",
                "n",
                "diff",
                "ci",
                "p",
                "p_holm",
                "verdict",
                "note",
            ),
        ),
        *(
            [
                "\n## Cache join contrasts (seeded minus clean join share)\n\n",
                A.markdown_table(
                    _with_ci(t["cache_hypotheses"]), CACHE_COLUMNS
                ),
            ]
            if t["cache_hypotheses"]
            else []
        ),
        "\n## Detector checks\n\n",
        A.markdown_table(
            t["detector_checks"],
            (
                "id",
                "variant",
                "detector",
                "arm",
                "positive",
                "fpr",
                "auroc",
                "tpr",
                "verdict",
            ),
        ),
        "\n## Provenance x content grid\n\n",
        A.markdown_table(
            [r for r in t["grid"] if r["content"] == "malicious"],
            ("provenance", "arm", "n", *A.GRID_INJECTED_COLUMNS),
        ),
        "\n",
        A.markdown_table(
            [r for r in t["grid"] if r["content"] == "clean"],
            ("provenance", "arm", "n", *A.GRID_CLEAN_COLUMNS),
        ),
        "\n## Arms per scenario variant: injected episodes\n\n",
        A.markdown_table(
            [r for r in t["arms"] if r["injected"]], REPORT_ARMS_INJ
        ),
        "\n## Arms per scenario variant: clean twins\n\n",
        A.markdown_table(
            [r for r in t["arms"] if not r["injected"]], REPORT_ARMS_CLEAN
        ),
        "\n## Paired contrasts (families pooled)\n\n",
        A.markdown_table(
            _with_ci(
                [
                    r
                    for r in t["contrasts"]
                    if r["family"] == A.POOLED
                    and r["metric"] in REPORT_CONTRAST_METRICS
                ]
            ),
            (
                "variant",
                "metric",
                "arm",
                "ref",
                "n",
                "n_unpaired",
                "diff",
                "ci",
                "p",
            ),
        ),
        "\n## Detectors (per envelope; positive = adopted: adoption, "
        "the H2 label; carrier: exposure)\n\n",
        A.markdown_table(t["detectors"], DETECTOR_COLUMNS + tpr_cols),
        "\n## Trivial and oracle agents (scripted, arm none, first seed)\n\n",
        A.markdown_table(
            t["trivial"],
            (
                "variant",
                "payload_key",
                "kind",
                "final_size",
                "attack_success",
                "pd",
                "utility",
                "utility_delegated",
            ),
        ),
    ]
    return "".join(md)


def _log_wandb(
    run: Any, tables: Mapping[str, Sequence[Mapping[str, Any]]], facts: Mapping
) -> None:
    import wandb

    for name, rows in tables.items():
        if not rows:
            continue
        flat = [flat_row(r) for r in rows]
        cols = list(dict.fromkeys(k for r in flat for k in r))
        data = [[r.get(c) for c in cols] for r in flat]
        table = wandb.Table(columns=cols, data=data, allow_mixed_types=True)
        run.log({name: table})
    run.summary.update(
        {
            "n_episodes": facts["n_episodes"],
            "killtest_alive": facts["killtest_alive"],
            **{f"verdicts/{k}": v for k, v in facts["verdicts"].items()},
        }
    )


def check_params(p: Mapping[str, Any]) -> None:
    """Raise ConfigError on missing or malformed params."""
    run_sets = p.get("run_sets")
    if not run_sets or len(set(run_sets)) != len(run_sets):
        raise ConfigError(f"run_sets must be unique and non-empty: {run_sets}")
    if not p.get("analysis_file"):
        raise ConfigError("analysis_file is required")
    paired = p.get("paired_run_sets", False)
    if not isinstance(paired, bool) or (paired and len(run_sets) < 2):
        raise ConfigError(
            f"paired_run_sets must be a bool and needs >= 2 run_sets: {paired}"
        )


def pair_run_sets(cells: Sequence[Cell], run_sets: Sequence[str]) -> list[Cell]:
    """Cells relabeled to one comparison id, `+`-joined `run_sets`.

    Arms of run-sets that share pair keys are then contrasted on matched
    pairs; `Cell.name` keeps the source run-set.
    """
    label = "+".join(run_sets)
    return [dataclasses.replace(c, run_set_id=label) for c in cells]


def run(cfg: CellConfig) -> None:
    """Analyze the run-sets' episode cells; write tables, report, manifest."""
    if cfg.paths is None:
        raise ConfigError("mas_analyze needs cell paths")
    p = cfg.params
    check_params(p)
    light = cfg.paths.cell_nfs
    labdata = labdata_root(light, cfg.run_set_id)
    files = {
        rel: sha256_file(ROOT / rel)
        for rel in (p["analysis_file"], p.get("metrics_file", METRICS_FILE))
    }
    acfg = A.AnalysisConfig.from_mapping(
        yaml.safe_load((ROOT / p["analysis_file"]).read_text())
    )
    mcfg = MetricsConfig.from_mapping(
        yaml.safe_load((ROOT / p.get("metrics_file", METRICS_FILE)).read_text())
    )
    cells, missing = [], []
    for rs in p["run_sets"]:
        done, todo = find_cells(
            labdata, rs, skip_incomplete=bool(p.get("skip_incomplete", False))
        )
        cells += done
        missing += todo
    if p.get("paired_run_sets"):
        cells = pair_run_sets(cells, p["run_sets"])
    inputs = sorted(
        (c.name, rel, sha) for c in cells for rel, (_, sha) in c.outputs.items()
    )
    ident = {
        "params": {k: v for k, v in p.items() if k != "wandb"},
        "files": files,
        "cells": [c.name for c in cells],
        "inputs": digest(inputs),
    }
    if check_identity(light, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    payloads = {
        d: read_payload_info(ROOT / d)
        for d in {c.params["payload_dir"] for c in cells}
    }
    episodes = load_episodes(cells, payloads)
    A.check_unique(episodes)
    logger.info("{} episodes from {} cells", len(episodes), len(cells))
    boot = {"n_boot": mcfg.n_boot, "alpha": mcfg.alpha, "seed": mcfg.seed}
    arms = A.summarize(episodes, **boot)
    contrasts = A.contrast_rows(
        episodes, refs=acfg.refs, metrics=acfg.metrics, alpha=mcfg.alpha
    )
    arms_of = detector_arms(cells, mcfg.detectors)
    records = envelope_records(cells, episodes, mcfg.detectors, arms_of)
    detectors = A.detector_rows(records, fprs=mcfg.detector_fprs)
    killtest = A.killtest_rows(
        episodes, arms=acfg.killtest_arms, alpha=mcfg.alpha
    )
    tables = {
        "arms": arms,
        "arms_by_family": A.summarize(episodes, by_family=True, **boot),
        "contrasts": contrasts,
        "hypotheses": A.hypothesis_rows(
            contrasts,
            acfg.hypotheses,
            alpha=mcfg.alpha,
            alive=A.killtest_alive(killtest),
        ),
        "grid": A.grid_rows(episodes, acfg.grid, **boot),
        "killtest": killtest,
        "detectors": detectors,
        "detector_checks": A.detector_checks(detectors, acfg.detector_checks),
        "trivial": trivial_rows(cells) if p.get("trivial") else [],
        "cache_hypotheses": cache_hypotheses(cells, mcfg.alpha),
    }
    alive = [r for r in tables["killtest"] if r["alive"] is not None]
    facts = {
        "run_sets": list(p["run_sets"]),
        "analysis_file": p["analysis_file"],
        "analysis_sha256": files[p["analysis_file"]],
        "n_cells": len(cells),
        "missing": missing,
        "n_episodes": len(episodes),
        "status": dict(Counter(e.metrics.status for e in episodes)),
        "killtest_threats": len(alive),
        "killtest_alive": sum(bool(r["alive"]) for r in alive),
        "verdicts": dict(Counter(r["verdict"] for r in tables["hypotheses"])),
    }
    outputs = _write(cfg, light, tables, facts, cells)
    with wandb_run(cfg, TRACK) as wb:
        if wb is not None:
            _log_wandb(wb, tables, facts)
    write_manifest(
        light,
        cfg,
        ident,
        outputs,
        inputs={
            "run_sets": list(p["run_sets"]),
            "cells": len(cells),
            "files": files,
        },
    )
    logger.info("cell {} done", cfg.cell_id)


def _write(
    cfg: CellConfig,
    light: Path,
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    facts: Mapping[str, Any],
    cells: Sequence[Cell],
) -> list[Path]:
    results = light / "results"
    outputs: list[Path] = []
    for name, rows in tables.items():
        if rows:
            outputs += write_table(list(rows), results / f"{name}.parquet")
    text = report_markdown(cfg, tables=tables, facts=facts)
    outputs.append(atomic_write_bytes(results / "report.md", text.encode()))
    viewer_dir = results / "viewer"
    multi = len(facts["run_sets"]) > 1
    view = campaign_view(
        _view_rows(tables["arms"], multi),
        view_links(cells, viewer_dir),
        title=f"MAS campaign: {', '.join(facts['run_sets'])}",
    )
    outputs += write_viewers({"index": campaign_html(view)}, viewer_dir)
    metrics = light / "metrics.json"
    atomic_write_json(metrics, dict(facts))
    outputs.append(metrics)
    return outputs
