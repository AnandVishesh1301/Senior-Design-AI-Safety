from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import pipelines.ppw_nullverify as nv
from pipelines.ppw_replay import _identity_sha
from senior_design_ai_safety import ppw_data_io as dio
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.utils.run_io import write_manifest
from tests.unit.test_ppw_hf_io import SPECIALS, make_tokenizer
from tests.unit.test_ppw_nullscore import REV, _registry

PROJECT = "senior-design-ai-safety"
PREP = "20261007_prep_smoke0"
RS = "20261007_nullv_smoke0"
L, N_ROWS, TOPK = 8, 4, 16
EXPERIMENT = """
experiment: E15
table: t
regime: "null"
sampler: ppw
N: 64
keysets: 2
seed: 0
arms:
  - name: n1
    codeword: 3x16
    verifiers: [text, lr, match]
    lengths: [8]
    trials_per_cell: 4
  - name: t
    sampler: tournament
    rounds: [2, 3, 20]
    verifiers: [binomial_db]
    lengths: [8]
    trials_per_cell: 4
options:
  studies: {n1: N1, t: N1}
  audit: {n1: 2, t: 0}
"""


def test_audit_set_seeded_and_capped() -> None:
    a = nv.audit_set(RS, "E15", "N1", [50, 100], 10, 5)
    assert len(a) == 5 and a == nv.audit_set(RS, "E15", "N1", [50, 100], 10, 5)
    assert all(L in (50, 100) and 0 <= r < 10 for L, r in a)
    assert a != nv.audit_set(RS, "E15", "N2", [50, 100], 10, 5)
    assert len(nv.audit_set(RS, "E15", "N1", [50], 3, 99)) == 3
    assert nv.audit_set(RS, "E15", "N1", [50], 3, 0) == frozenset()


@pytest.mark.parametrize(
    ("fields", "want"),
    [
        ({"ai_logp": -1.0, "log_B_FA": 0.0, "priv_record": 3}, None),
        ({"ai_logp": math.nan}, "bad ai_logp"),
        ({"log_B_conf": 0.5}, "bad log_B_conf"),
        ({"priv_record": 64}, "outside the DB"),
    ],
)
def test_invalid_reason(fields, want) -> None:
    got = nv.invalid_reason(fields, 64)
    assert got == want or (want is not None and want in got)


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


def _prep(root: Path, tok) -> Path:
    """Done nullprep + nullscore cells of the prep run-set (study N1)."""
    rng = np.random.default_rng(0)
    vocab = len(tok)
    prep = root / "labdata" / PROJECT / "smoke" / PREP
    ids = rng.integers(len(SPECIALS), vocab, (N_ROWS, L), dtype=np.int32)
    sets = [
        dio.PassageSet(
            "N1",
            L,
            ("s.json.gz",) * N_ROWS,
            np.arange(N_ROWS, dtype=np.int64),
            tuple(f"u{i}" for i in range(N_ROWS)),
            ids,
        )
    ]
    cell = prep / "nullprep" / "all"
    table = dio.write_passage_table(
        cell / "results" / "null_passages_N1.parquet", sets
    )
    tok_pin = {"repo_id": "local/tiny", "revision": REV, "vocab_size": vocab}
    write_manifest(
        cell,
        CellConfig(PREP, PROJECT, "nullprep", "all", "abc"),
        {"seed": 0},
        [table],
        inputs={"tokenizer": tok_pin},
    )
    top_ids = np.stack(
        [
            np.stack([rng.permutation(vocab)[:TOPK] for _ in range(L)])
            for _ in range(N_ROWS)
        ]
    ).astype(np.int32)
    top_p = np.sort(rng.dirichlet(np.ones(TOPK + 1), (N_ROWS, L))[..., :TOPK])[
        ..., ::-1
    ]
    p_obs = rng.uniform(0.01, 0.5, (N_ROWS, L))
    hit = top_ids == ids[..., None]
    p_obs = np.where(hit.any(-1), (top_p * hit).sum(-1), p_obs)
    score = prep / "nullscore" / "shard-0"
    arrays = {
        "row": np.arange(N_ROWS),
        "p_obs": p_obs,
        "topk_ids": top_ids,
        "topk_probs": np.ascontiguousarray(top_p),
    }
    outs = []
    for k, a in arrays.items():
        path = score / "scores" / f"N1_L{L}" / f"{k}.npy"
        dio.save_npy(path, a)
        outs.append(path)
    ident = {
        "studies": ["N1"],
        "tables_sha256": {"N1": nv.sha256_file(table)},
        "model": {"hub_id": "local/tiny", "revision": REV},
    }
    write_manifest(
        score,
        CellConfig(PREP, PROJECT, "nullscore", "shard-0", "abc"),
        ident,
        outs,
    )
    return prep


@pytest.fixture
def setup(tmp_path, tok) -> dict:
    _prep(tmp_path, tok)
    exp_dir = tmp_path / "experiments"
    exp_dir.mkdir()
    (exp_dir / "E15.yaml").write_text(EXPERIMENT)
    registry = _registry(tmp_path, tok)
    cell = tmp_path / "labdata" / PROJECT / "smoke" / RS / "nullverify" / "all"
    cell.mkdir(parents=True)
    cfg = CellConfig(
        RS,
        PROJECT,
        "nullverify",
        "all",
        "abc",
        params={
            "experiment": "E15",
            "shard": 0,
            "num_shards": 1,
            "prep_run_set": PREP,
            "model_key": "tiny",
            "experiments_dir": str(exp_dir),
            "models_file": str(registry),
        },
        paths=Paths(cell, None),
    )
    return {"cfg": cfg, "cell": cell}


def _records(cell: Path) -> list[dict]:
    return [
        json.loads(x) for x in (cell / "records.jsonl").read_text().splitlines()
    ]


@pytest.mark.slow
def test_nullverify_run_end_to_end_and_resume(setup) -> None:
    cfg, cell = setup["cfg"], setup["cell"]
    nv.run(cfg)
    recs = _records(cell)
    assert len(recs) == N_ROWS * 4
    assert {r["cell"]["verifier"] for r in recs} == {
        "text",
        "lr",
        "match",
        "binomial_db",
    }
    assert all(
        r["regime"] == "null" and r["cell"]["study"] == "N1" for r in recs
    )
    assert all(r["keyset"] == r["trial"] % 2 for r in recs)
    assert not any(r["invalid"] for r in recs)
    assert all(str(r["priv_status"]).lower() != "authenticated" for r in recs)
    audited = [r for r in recs if r["audit"]]
    assert len(audited) == 2 * 3 and all(r["audit_agree"] for r in audited)
    assert all(not r["audit"] for r in recs if r["cell"]["arm"] == "t")
    metrics = json.loads((cell / "metrics.json").read_text())
    assert metrics["n_records"] == 16 and metrics["authenticated"] == 0
    assert not (cell / nv.PARTIAL).exists()
    nv.run(cfg)  # done, same identity: skipped
    man = json.loads((cell / "manifest.json").read_text())
    task = ["n1", L, 0]
    sentinel = [{**recs[0], "resumed": True}]
    (cell / nv.PARTIAL).write_text(
        json.dumps({"identity_sha256": _identity_sha(man["run_identity"])})
        + "\n"
        + json.dumps({"task": task, "records": sentinel})
        + "\n{truncated"
    )
    (cell / "manifest.json").unlink()
    nv.run(cfg)
    again = _records(cell)
    assert len(again) == 16 - 3 + 1
    assert sum(bool(r.get("resumed")) for r in again) == 1


def test_nullverify_missing_scores_is_contract_error(setup) -> None:
    prep = setup["cell"].parents[3] / "smoke" / PREP
    (prep / "nullscore" / "shard-0" / "manifest.json").unlink()
    with pytest.raises(ConfigError, match="no nullscore cell"):
        nv.run(setup["cfg"])


def test_nullverify_rejects_non_null_experiment(setup) -> None:
    exp_dir = Path(setup["cfg"].params["experiments_dir"])
    raw = EXPERIMENT.replace('regime: "null"', "regime: replay")
    (exp_dir / "E15.yaml").write_text(raw)
    with pytest.raises(ConfigError):
        nv.run(setup["cfg"])
