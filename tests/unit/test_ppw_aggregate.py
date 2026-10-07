from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

import pipelines.ppw_aggregate as agg
from pipelines.ppw_replay import write_records
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.evalstats import Estimate
from senior_design_ai_safety.utils.run_io import (
    IdentityDriftError,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "senior-design-ai-safety"
RS = "20261007_agg_smoke0"
PREP = "20261007_prep_smoke0"
E15 = ROOT / "configs" / "ppw" / "experiments" / "E15.yaml"

TARGETS = {
    "defaults": {"decimals": 2, "role": "target"},
    "acceptance": {"n_boot": 100},
    "targets": [
        {"id": "text.priv.50", "target": "T1", "table": "tab:replay",
         "row": "Text-only", "col": "50", "tex": "L164", "kind": "rate",
         "value": 0.20, "n_paper": 200, "experiment": "E01",
         "cell": {"verifier": "text", "n": 50}, "metric": "priv_correct"},
        {"id": "lr.priv.50", "target": "T2", "table": "tab:replay",
         "row": "Likelihood", "col": "50", "tex": "L165", "kind": "rate",
         "value": 0.90, "n_paper": 200, "experiment": "E01",
         "cell": {"verifier": "lr", "n": 50}, "metric": "priv_correct"},
        {"id": "bank.entropy", "target": "T13", "table": "text:entropy",
         "tex": "L174", "kind": "mean", "value": 2.05,
         "source": {"run_set": "prep", "stage": "bank", "cell": "all",
                    "key": "entropy_nats.overall"}},
        {"id": "wrong.ids", "target": "T30", "table": "text:splice",
         "tex": "L214", "kind": "count", "role": "null", "value": 0,
         "experiment": "E01", "cell": {}, "metric": "misattribution"},
        {"id": "null.ai", "target": "T49", "table": "text:calibration",
         "tex": "L273", "kind": "rate", "value": 0.01, "n_paper": 4020,
         "experiment": "E15", "cell": {"study": "N1"}, "metric": "ai_logp",
         "threshold": 0.01},
    ],
    "claims": [
        {"id": "Q1", "text": "text < lr", "tex": "L164",
         "conditions": [{"op": "ll", "label": "text << lr @50",
                         "left": {"experiment": "E01",
                                  "cell": {"verifier": "text", "n": 50},
                                  "metric": "priv_correct"},
                         "right": {"experiment": "E01",
                                   "cell": {"verifier": "lr", "n": 50},
                                   "metric": "priv_correct"}}]},
    ],
}  # fmt: skip


def _cell(run_dir: Path, stage: str, cell_id: str) -> tuple[Path, CellConfig]:
    d = run_dir / stage / cell_id
    d.mkdir(parents=True, exist_ok=True)
    cfg = CellConfig(
        run_dir.name, PROJECT, stage, cell_id, "abc", paths=Paths(d, None)
    )
    return d, cfg


def _replay_records() -> list[dict]:
    out = []
    for i in range(200):
        for ver, ok in (("text", i < 40), ("lr", i < 180)):
            out.append(
                {
                    "experiment": "E01",
                    "regime": "replay",
                    "trial": i,
                    "keyset": i % 20,
                    "cell": {"verifier": ver, "n": 50, "mode": "whole"},
                    "priv_status": "authenticated" if ok else "abstain",
                    "priv_correct": ok,
                    "misattribution": False,
                    "scan": None,
                }
            )
    return out


def _null_records() -> list[dict]:
    return [
        {
            "experiment": "E15",
            "regime": "null",
            "trial": i,
            "cell": {"study": "N1", "verifier": "lr", "n": 100},
            "ai_logp": math.log((i + 0.5) / 400),
            "org_logp": 0.0,
            "log_B_FA": 0.0,
            "priv_status": "abstain",
            "invalid": False,
            "audit": False,
            "audit_agree": None,
        }
        for i in range(400)
    ]


@pytest.fixture
def runset(tmp_path: Path) -> dict:
    labdata = tmp_path / "labdata" / PROJECT / "smoke"
    run_dir = labdata / RS
    d, cfg = _cell(run_dir, "replay", "experiment-E01_shard-0")
    write_manifest(d, cfg, {"x": 1}, write_records(d, _replay_records()))
    d, cfg = _cell(run_dir, "nullverify", "experiment-E15_shard-0")
    path = d / "trials.parquet"
    pq.write_table(pa.Table.from_pylist(_null_records()), path)
    write_manifest(d, cfg, {"x": 2}, [path])
    d, _ = _cell(run_dir, "replay", "experiment-E07_shard-0")
    (d / "records.jsonl").write_text("{}\n")  # unfinished: no manifest
    d, cfg = _cell(labdata / PREP, "bank", "all")
    metrics = {"entropy_nats": {"overall": 2.0}, "gates": {"i": {"pass": True}}}
    (d / "metrics.json").write_text(json.dumps(metrics))
    write_manifest(d, cfg, {"x": 3}, [d / "metrics.json"])
    exp_dir = tmp_path / "experiments"
    exp_dir.mkdir()
    raw = yaml.safe_load(E15.read_text())
    crit = raw["options"]["null_criteria"]
    crit.update(
        alphas={"N1": [0.1, 0.01]},
        tally_experiments=["E01"],
        audited_studies=[],
        audit_min=0,
    )
    (exp_dir / "E15.yaml").write_text(yaml.safe_dump(raw))
    targets = tmp_path / "targets.yaml"
    targets.write_text(yaml.safe_dump(TARGETS))
    _, cfg = _cell(run_dir, "aggregate", "all")
    cfg = CellConfig(
        RS,
        PROJECT,
        "aggregate",
        "all",
        "abc",
        params={
            "targets_file": str(targets),
            "experiments_dir": str(exp_dir),
            "prep_run_set": PREP,
        },
        paths=cfg.paths,
    )
    return {"cfg": cfg, "run_dir": run_dir, "targets": targets}


def test_unflatten_nests_dotted_keys() -> None:
    got = agg.unflatten({"cell.n": 50, "cell.verifier": "lr", "trial": 3})
    assert got == {"cell": {"n": 50, "verifier": "lr"}, "trial": 3}


@pytest.mark.parametrize(
    ("value", "want"),
    [
        (2.0, Estimate(2.0, 2.0, 2.0)),
        ({"value": 1.0, "lo": 0.5, "hi": 1.5}, Estimate(1.0, 0.5, 1.5)),
        ({"value": None}, None),
        (True, None),
        (math.nan, None),
        ("x", None),
    ],
)
def test_as_estimate(value, want) -> None:
    assert agg.as_estimate(value) == want


def test_read_cell_records_flat_and_struct_parquet(runset) -> None:
    run_dir = runset["run_dir"]
    recs, used = agg.read_cell_records(
        run_dir / "replay" / "experiment-E01_shard-0"
    )
    assert len(recs) == 400 and recs[0]["cell"]["verifier"] == "text"
    assert list(used)[0].endswith("records.parquet")
    nulls, _ = agg.read_cell_records(
        run_dir / "nullverify" / "experiment-E15_shard-0"
    )
    assert nulls[0]["cell"] == {"study": "N1", "verifier": "lr", "n": 100}


def test_read_cell_records_tampered_file_raises(runset) -> None:
    d = runset["run_dir"] / "nullverify" / "experiment-E15_shard-0"
    pq.write_table(
        pa.Table.from_pylist(_null_records()[:3]), d / "trials.parquet"
    )
    with pytest.raises(ConfigError, match="sha256"):
        agg.read_cell_records(d)


def test_aggregate_run_end_to_end(runset) -> None:
    cfg = runset["cfg"]
    agg.run(cfg)
    nfs = cfg.paths.cell_nfs
    verdict = json.loads((nfs / "results" / "verdict.json").read_text())
    # text 40/200 vs .20 and lr 180/200 vs .90: consistent; entropy 2.0 vs
    # 2.05 within 5%; null tail 4/400 at 1e-2 vs .01 consistent.
    assert (verdict["n_targets"], verdict["n_consistent"]) == (4, 4)
    assert verdict["claims"] == {"Q1": True}
    assert verdict["null_zero_targets_ok"] is True
    assert verdict["cells"]["not_done"] == ["replay/experiment-E07_shard-0"]
    assert verdict["prep_gates"] == {"bank/all": {"i": {"pass": True}}}
    crit = verdict["null"]["criteria"]
    assert crit["tails"] is True and crit["misattributions"] is True
    assert verdict["verdict"] == "validated"
    rows = list(csv.DictReader((nfs / "results" / "target_table.csv").open()))
    assert {r["id"]: r["status"] for r in rows}["bank.entropy"] == "consistent"
    md = (nfs / "results" / "target_table.md").read_text()
    assert "## tab:replay" in md and "0.20 (0.20) ok" in md
    metrics = json.loads((nfs / "metrics.json").read_text())
    assert metrics["n_records"] == 800 and metrics["n_cells_done"] == 2
    man = json.loads((nfs / "manifest.json").read_text())
    assert man["stage"] == "aggregate" and len(man["outputs"]) == 4
    agg.run(cfg)  # same identity: skipped
    raw = yaml.safe_load(runset["targets"].read_text())
    raw["targets"][0]["value"] = 0.25
    runset["targets"].write_text(yaml.safe_dump(raw))
    with pytest.raises(IdentityDriftError):
        agg.run(cfg)


def test_aggregate_failing_target_and_missing_source(runset) -> None:
    raw = yaml.safe_load(runset["targets"].read_text())
    raw["targets"][0]["value"] = 0.50
    raw["targets"][2]["source"]["key"] = "entropy_nats.prose"
    runset["targets"].write_text(yaml.safe_dump(raw))
    agg.run(runset["cfg"])
    nfs = runset["cfg"].paths.cell_nfs
    verdict = json.loads((nfs / "results" / "verdict.json").read_text())
    assert verdict["missing"] == ["bank.entropy"]
    assert [f["id"] for f in verdict["failing"]] == ["text.priv.50"]
    assert verdict["failing"][0]["direction"] == "below"
    assert verdict["verdict"] == "incomplete"


def test_aggregate_bad_targets_file_is_contract_error(runset) -> None:
    runset["targets"].write_text(yaml.safe_dump({"targets": [{"id": "x"}]}))
    with pytest.raises(ConfigError):
        agg.run(runset["cfg"])
