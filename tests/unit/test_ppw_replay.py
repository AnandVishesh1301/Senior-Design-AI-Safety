from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

import pipelines.ppw_replay as PR
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.ppw import experiments as X
from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import replay as R
from senior_design_ai_safety.ppw import tournament as T
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.utils.run_io import write_manifest

ROOT = Path(__file__).resolve().parents[2]
BANK_RS = "20991231_ppw-prep_smoke1"
RS = "20991231_ppw-repl_smoke1"
CLASSES = ("C1", "C1", "C2", "C3", "C5", "C7")
ROWS_PER_PROMPT = 40
TOP_K = 80
V = 400
REQUIRED = {
    "experiment",
    "regime",
    "cell",
    "trial",
    "keyset",
    "seed",
    "true_record",
    "nonce_P",
    "nonce_O",
    "n_tokens",
    "n_observed",
    "scored_A",
    "scored_O",
    "scored_P",
    "ai_logp",
    "ai_detect",
    "org_logp",
    "org_detect",
    "priv_status",
    "priv_record",
    "priv_correct",
    "misattribution",
    "log_B_FA",
    "log_B_conf",
    "timings_ms",
}
BASE_EXP = {
    "regime": "replay",
    "table": "test",
    "N": 300,
    "keysets": 2,
    "seed": 5,
    "trials_per_cell": 4,
}


def _bank_arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    n = len(CLASSES) * ROWS_PER_PROMPT
    top, tail = np.zeros((n, TOP_K), np.float32), np.zeros(n)
    ent, sp2 = np.zeros(n), np.zeros(n)
    for i in range(n):
        p = rng.permutation(np.arange(1, V + 1.0) ** -rng.uniform(1.0, 1.6))
        p /= p.sum()
        t = np.sort(p)[::-1][:TOP_K]
        top[i], tail[i] = t, 1.0 - t.astype(np.float32).astype(float).sum()
        ent[i], sp2[i] = -(p * np.log(p)).sum(), (p * p).sum()
    pidx = np.repeat(np.arange(len(CLASSES)), ROWS_PER_PROMPT)
    return {
        "topk_probs": top,
        "tail_mass": tail,
        "entropy": ent,
        "sum_p2": sp2,
        "prompt_index": pidx.astype(np.int16),
        "step": np.tile(np.arange(ROWS_PER_PROMPT), len(CLASSES)).astype(
            np.int16
        ),
    }


def _write_bank(labdata: Path, heavy: Path, model_key: str = "qwen25_05b"):
    heavy.mkdir(parents=True)
    arrays = _bank_arrays()
    files = []
    for name, arr in arrays.items():
        np.save(heavy / f"{name}.npy", arr)
        files.append(heavy / f"{name}.npy")
    meta = {
        "format_version": 1,
        "model": {
            "key": model_key,
            "hub_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        },
        "prompts": [
            {
                "index": i,
                "id": f"{c}-{i}",
                "class": c,
                "offset": i * ROWS_PER_PROMPT,
                "positions": ROWS_PER_PROMPT,
            }
            for i, c in enumerate(CLASSES)
        ],
        "arrays": {
            name: {
                "file": f"{name}.npy",
                "dtype": arr.dtype.str,
                "shape": list(arr.shape),
            }
            for name, arr in arrays.items()
        },
    }
    (heavy / PR.BANK_META).write_text(json.dumps(meta))
    cell_dir = labdata / "smoke" / BANK_RS / "bank" / "all"
    cell_dir.mkdir(parents=True)
    cfg = CellConfig(BANK_RS, "p", "bank", "all", "sha")
    write_manifest(cell_dir, cfg, {}, [*files, heavy / PR.BANK_META])
    return cell_dir


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("replay")
    labdata = base / "labdata"
    _write_bank(labdata, base / "heavy" / "bank")
    exps = base / "experiments"
    exps.mkdir()
    return {"labdata": labdata, "exps": exps}


def _cell(world: dict[str, Path], exp: dict, cell: str, **params) -> CellConfig:
    path = world["exps"] / f"{exp['experiment']}.yaml"
    path.write_text(yaml.safe_dump({**BASE_EXP, **exp}))
    nfs = world["labdata"] / "smoke" / RS / "replay" / cell
    return CellConfig(
        run_set_id=RS,
        project="p",
        stage="replay",
        cell_id=cell,
        code_sha="sha",
        params={
            "experiment": exp["experiment"],
            "shard": 0,
            "num_shards": 1,
            "bank_run_set": BANK_RS,
            "bank_stage": "bank",
            "bank_cell": "all",
            "bank_model_key": "qwen25_05b",
            "experiments_dir": str(world["exps"]),
            "workers": 1,
            **params,
        },
        paths=Paths(nfs, None),
    )


def _records(cfg: CellConfig) -> list[dict]:
    text = (cfg.paths.cell_nfs / PR.RECORDS_JSONL).read_text()
    return [json.loads(line) for line in text.splitlines()]


def _strip(recs: list[dict]) -> list[dict]:
    return [
        {k: v for k, v in r.items() if k not in ("timings_ms", "gen_ms")}
        for r in recs
    ]


PPW_EXP = {
    "experiment": "E01",
    "codeword": "4x12",
    "verifiers": ["text", "lr", "match", "dual"],
    "lengths": [60],
}


def test_run_ppw_cell_records_schema_and_zero_misattributions(world) -> None:
    cfg = _cell(world, PPW_EXP, "e01")
    PR.run(cfg)
    recs = _records(cfg)
    assert len(recs) == 4 * 4
    assert [r["trial"] for r in recs] == [t for t in range(4) for _ in range(4)]
    for r in recs:
        assert REQUIRED <= set(r)
        assert r["regime"] == "replay" and r["n_tokens"] == 60
        assert r["keyset"] == r["trial"] % 2
        assert 0 <= r["true_record"] < 300
        assert r["misattribution"] is False
        assert r["priv_status"] in ("authenticated", "likely", "abstain")
        assert r["scored_A"] + r["scored_O"] + r["scored_P"] <= 58
        if r["priv_status"] == "authenticated":
            assert r["priv_correct"] and r["priv_record"] == r["true_record"]
    assert sum(r["priv_correct"] for r in recs) >= 8
    by_trial = {}
    for r in recs:
        by_trial.setdefault(r["trial"], set()).add(r["seed"])
    assert all(len(s) == 1 for s in by_trial.values())
    table = pq.read_table(cfg.paths.cell_nfs / PR.RECORDS_PARQUET)
    assert table.num_rows == 16
    assert {"cell.n", "cell.verifier", "timings_ms.total"} <= set(
        table.column_names
    )
    metrics = json.loads((cfg.paths.cell_nfs / "metrics.json").read_text())
    assert metrics["n_records"] == 16 and metrics["misattributions"] == 0
    assert not (cfg.paths.cell_nfs / PR.PARTIAL).exists()
    man = json.loads((cfg.paths.cell_nfs / "manifest.json").read_text())
    assert man["run_identity"]["bank_cell"] == f"{BANK_RS}/bank/all"
    mtime = (cfg.paths.cell_nfs / PR.RECORDS_JSONL).stat().st_mtime_ns
    PR.run(cfg)
    assert (cfg.paths.cell_nfs / PR.RECORDS_JSONL).stat().st_mtime_ns == mtime


def test_run_records_identical_across_worker_counts_and_resume(world) -> None:
    exp = {**PPW_EXP, "experiment": "E02", "verifiers": ["lr"]}
    one = _cell(world, exp, "w1")
    PR.run(one)
    two = _cell(world, exp, "w2", workers=2)
    PR.run(two)
    assert _strip(_records(one)) == _strip(_records(two))
    resumed = _cell(world, exp, "resume")
    ident = PR.run_identity(
        resumed,
        *PR.load_experiment(world["exps"] / "E02.yaml"),
        PR.resolve_bank(world["labdata"], BANK_RS, "bank", "all", "qwen25_05b"),
    )
    nfs = resumed.paths.cell_nfs
    nfs.mkdir(parents=True)
    first = [r for r in _records(one) if r["trial"] == 2]
    (nfs / PR.PARTIAL).write_text(
        json.dumps({"identity_sha256": PR._identity_sha(ident)})
        + "\n"
        + json.dumps({"task": ["trial", 0, 2], "records": first})
        + '\n{"task": ["trial", 0'
    )
    PR.run(resumed)
    assert _strip(_records(resumed)) == _strip(_records(one))


def test_run_splice_cell_hmm_authority_metrics(world) -> None:
    exp = {
        "experiment": "E10",
        "codeword": "4x12",
        "verifiers": ["lr"],
        "compositions": ["O90+E60", "F40"],
        "scan": ["whole", "scan"],
        "hmm": True,
        "trials_per_cell": 3,
    }
    cfg = _cell(world, exp, "e10")
    PR.run(cfg)
    recs = _records(cfg)
    assert len(recs) == 2 * 3 * 2
    for r in recs:
        assert {"foreign_mean", "foreign_any", "owner_retained"} <= set(r)
        assert r["misattribution"] is False
        comp = r["cell"]["composition"]
        if comp == "F40":
            assert r["true_record"] is None and r["owner_retained"] is None
            assert r["priv_status"] != "authenticated"
            assert r["foreign_mean"] == 0.0 and r["foreign_any"] is False
        else:
            assert (r["n_owner"], r["n_foreign"]) == (90, 60)
        if r["cell"]["mode"] == "scan":
            assert r["scan"]["n_windows"] >= 0
        else:
            assert r["scan"] is None
        if r["cell"]["mode"] == "whole" and r["priv_status"] == "authenticated":
            assert r["foreign_mean"] == 1.0 and r["owner_retained"] == 1.0


def test_run_token_org_cell_member_and_external(world) -> None:
    exp = {
        "experiment": "E11",
        "codeword": "3x16",
        "verifiers": ["lr"],
        "private": False,
        "trials_per_cell": 2,
        "arms": [
            {
                "name": "token",
                "org_mode": "token",
                "writer": "C",
                "lengths": [400],
            },
            {
                "name": "external",
                "org_mode": "token",
                "writer": "E",
                "lengths": [400],
            },
            {
                "name": "shared",
                "org_mode": "shared",
                "writer": "C",
                "lengths": [100],
            },
        ],
    }
    cfg = _cell(world, exp, "e11")
    PR.run(cfg)
    recs = {(r["cell"]["arm"], r["trial"]): r for r in _records(cfg)}
    for t in range(2):
        tok, ext = recs[("token", t)], recs[("external", t)]
        assert tok["org_token"]["status"] == "MEMBER"
        assert tok["org_token"]["correct"] and tok["org_detect"]
        assert tok["org_token"]["n_claims"] <= 64
        assert ext["org_token"]["status"] == "NOT_VERIFIED"
        assert ext["org_detect"] is False
        assert tok["priv_status"] is None and tok["true_record"] is None
        assert recs[("shared", t)]["org_logp"] is not None


def test_run_tournament_cell_db_blind_and_edits(world) -> None:
    exp = {
        "experiment": "E23r",
        "sampler": "tournament",
        "rounds": [2, 3, 20],
        "bank_classes": ["C1", "C2", "C3"],
        "verifiers": ["binomial_db", "binomial_blind"],
        "trials_per_cell": 2,
        "arms": [
            {
                "name": "edits",
                "lengths": [120],
                "edits": {"kind": "token", "rates": [0.0, 0.2]},
            },
            {"name": "cross", "compositions": ["C80", "O40+F40"]},
        ],
    }
    cfg = _cell(world, exp, "e23r")
    PR.run(cfg)
    recs = _records(cfg)
    assert len(recs) == 2 * (4 + 4)
    for r in recs:
        assert REQUIRED <= set(r)
        assert r["misattribution"] is False
        assert r["priv_status"] in (
            "authenticated",
            "likely",
            "abstain",
            "invalid",
        )
        if r["cell"].get("composition") == "C80":
            assert r["priv_status"] != "authenticated"
    clean = [
        r
        for r in recs
        if r["cell"].get("edit_rate") == 0.0
        and r["cell"]["verifier"] == "binomial_db"
    ]
    assert all(r["n_observed"] == 120 for r in clean)


def test_run_calibrated_tilt_and_weighted_rounds(world) -> None:
    exp = {
        "experiment": "E20",
        "rounds": [2, 3, 20],
        "lengths": [60],
        "trials_per_cell": 2,
        "calibration": {"trials": 2, "n": 40},
        "arms": [
            {
                "name": "tilt",
                "sampler": "tilt",
                "tilts": ["weak", "default", "strong"],
            },
            {
                "name": "weighted",
                "sampler": "tournament",
                "weightings": ["unweighted", "weighted"],
            },
        ],
        "tilt_targets": {"weak": 1.05, "default": 1.3},
        "tilt_strong_factor": 2.0,
    }
    cfg = _cell(world, exp, "e20")
    PR.run(cfg)
    metrics = json.loads((cfg.paths.cell_nfs / "metrics.json").read_text())
    lams = metrics["calibration"]["tilt"]["lambda"]
    assert 0 < lams["weak"] < lams["default"]
    assert lams["strong"] == pytest.approx(2 * lams["default"])
    ratio = metrics["calibration"]["tilt"]["ppl_ratio"]
    assert ratio["default"] == pytest.approx(1.3, rel=1e-6)
    weights = metrics["calibration"]["weighted"]["weights"]
    assert len(weights) == 25 and all(1 <= w <= 8 for w in weights)
    recs = _records(cfg)
    tilt = [r for r in recs if r["cell"]["arm"] == "tilt"]
    assert {r["cell"]["tilt"] for r in tilt} == {"weak", "default", "strong"}
    assert all(r["lam"] == lams[r["cell"]["tilt"]] for r in tilt)
    w = [r for r in recs if r["cell"]["arm"] == "weighted"]
    assert {r["cell"]["weighting"] for r in w} == {"unweighted", "weighted"}


def test_tilt_log_ratio_zero_at_zero_and_calibration_hits_target() -> None:
    rng = np.random.default_rng(1)
    B = rng.dirichlet(np.ones(6), size=50)
    A = B * (1.0 + np.arange(6)) * rng.uniform(0.9, 1.1, size=B.shape)
    assert PR.tilt_log_ratio(A, B, 5, 0.0) == pytest.approx(0.0, abs=1e-12)
    lam = PR.calibrate_tilt(A, B, 5, 1.2)
    assert math.exp(PR.tilt_log_ratio(A, B, 5, lam)) == pytest.approx(1.2)


def test_calibrate_tilt_unreachable_raises() -> None:
    B = np.full((3, 3), 1 / 3)
    with pytest.raises(ConfigError, match="unreachable"):
        PR.calibrate_tilt(B.copy(), B, 2, 1.5)


def test_reweighted_message_deterministic_tournament_draw() -> None:
    rng_bank = np.random.default_rng(0)
    probs = rng_bank.dirichlet(np.ones(70), size=30)
    top = np.sort(probs, axis=1)[:, ::-1][:, :64]
    bank = R.ReplayBank(
        probs=top,
        tail=1.0 - top.sum(axis=1),
        entropy=-(probs * np.log(probs)).sum(axis=1),
        sum_p2=(probs * probs).sum(axis=1),
        content_class=np.full(30, "C1"),
        prompt_index=np.zeros(30, dtype=np.int64),
        step=np.arange(30),
    )
    keys = K.keyset_keyring(bytes(32), 0, K.Role.RECIPIENT)
    cfg = T.TournamentConfig(2, 3, 20)
    p = PPWParams()
    a = PR.reweighted_message(
        bank, 25, "owner", keys, 7, p, cfg, np.random.default_rng(3)
    )
    b = PR.reweighted_message(
        bank, 25, "owner", keys, 7, p, cfg, np.random.default_rng(3)
    )
    np.testing.assert_array_equal(a.tokens, b.tokens)
    assert a.n == 25 and set(a.layer.tolist()) == {""}
    assert a.segments[0].address == 7 and (a.labels == "owner").all()
    t = PR.reweighted_message(
        bank, 25, "owner", keys, 7, p, cfg, np.random.default_rng(3), lam=0.3
    )
    np.testing.assert_array_equal(t.ids, a.ids)


def test_resolve_bank_errors(world, tmp_path: Path) -> None:
    lab = world["labdata"]
    with pytest.raises(ConfigError, match="not done"):
        PR.resolve_bank(lab, BANK_RS, "bank", "nope", "qwen25_05b")
    with pytest.raises(ConfigError, match="model"):
        PR.resolve_bank(lab, BANK_RS, "bank", "all", "gemma2_2b")
    src = PR.resolve_bank(lab, BANK_RS, "bank", "all", "qwen25_05b")
    assert src.prompt_classes == CLASSES
    assert PR.run_set_dir(lab, RS) == lab / "smoke" / RS
    assert PR.run_set_dir(lab, "20991231_x") == lab / "runs" / "20991231_x"
    bad = tmp_path / "lab"
    _write_bank(bad, tmp_path / "heavy")
    np.save(tmp_path / "heavy" / "entropy.npy", np.zeros(240))
    src = PR.resolve_bank(bad, BANK_RS, "bank", "all", "qwen25_05b")
    with pytest.raises(ConfigError):
        PR.verify_bank(src)


def test_open_replay_bank_class_slice_is_a_view(world) -> None:
    src = PR.resolve_bank(
        world["labdata"], BANK_RS, "bank", "all", "qwen25_05b"
    )
    sub = PR.open_replay_bank(src, ["C1", "C2"])
    assert sub.n_rows == 3 * ROWS_PER_PROMPT
    assert set(sub.content_class.tolist()) == {"C1", "C2"}
    assert not sub.probs.flags.owndata
    with pytest.raises(ConfigError, match="no rows"):
        PR.open_replay_bank(src, ["C9"])


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"shard": 1}, "shard"),
        ({"workers": 0}, "workers"),
        ({"experiment": "E99"}, "no experiment config"),
    ],
)
def test_run_bad_params_raise(world, over: dict, match: str) -> None:
    cfg = _cell(world, PPW_EXP, "bad")
    cfg.params.update(over)
    with pytest.raises(ConfigError, match=match):
        PR.run(cfg)


def test_run_rejects_non_replay_experiment(world) -> None:
    exp = {**PPW_EXP, "experiment": "E03", "regime": "real"}
    with pytest.raises(ConfigError, match="real experiment"):
        PR.run(_cell(world, exp, "real"))


def test_trial_tasks_cover_shard_ranges_in_keyset_order() -> None:
    exp = X.parse_experiment(
        {**BASE_EXP, **PPW_EXP, "lengths": [10, 20], "trials_per_cell": 7}
    )
    tasks = [PR.trial_tasks(exp, s, 3, {}) for s in range(3)]
    flat = sorted((t[1], t[2]) for ts in tasks for t in ts)
    assert flat == [(u, i) for u in range(2) for i in range(7)]
    keysets = [X.keyset_of(t[2], 2) for t in tasks[0]]
    assert keysets == sorted(keysets)


def test_run_paired_codeword_regenerates_per_codeword_with_paired_draws(
    world,
) -> None:
    exp = {
        **PPW_EXP,
        "experiment": "E02",
        "codeword": ["4x12", "3x16"],
        "paired": ["codeword"],
        "verifiers": ["lr"],
    }
    cfg = _cell(world, exp, "e02-paired")
    PR.run(cfg)
    recs = _records(cfg)
    assert {r["cell"]["codeword"] for r in recs} == {"4x12", "3x16"}
    by_trial: dict[int, list[dict]] = {}
    for r in recs:
        by_trial.setdefault(r["trial"], []).append(r)
    for rows in by_trial.values():
        assert len(rows) == 2
        assert len({r["seed"] for r in rows}) == 1
        assert len({r["true_record"] for r in rows}) == 1
        assert len({r["nonce_P"] for r in rows}) == 1
        assert all(r["misattribution"] is False for r in rows)
