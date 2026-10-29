from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import pipelines.ppw_scale_score as score
import pipelines.ppw_scale_verify as verify
import scripts.ppw_scale_score as score_script
import scripts.ppw_scale_verify as verify_script
from senior_design_ai_safety import ppw_hf_io as io
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.ppw import codeword as C
from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw import scaling as SC
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw_data_io import save_npy
from senior_design_ai_safety.utils.run_io import (
    IdentityDriftError,
    write_manifest,
)
from tests.unit.test_ppw_hf_io import (
    CHATML_PREFIX,
    PAD_ROWS,
    make_qwen2,
    make_tokenizer,
)

ROOT = Path(__file__).resolve().parents[2]
MASTER = bytes(range(32))
P = PPWParams()
REV = "0123456789abcdef0123456789abcdef01234567"
V = 300
TOP_K = 8
LENGTHS = [40, 80]


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _cfg(stage: str, params: dict, nfs: Path, local: Path | None = None):
    return CellConfig(
        run_set_id="20261007_ppw-scale_smoke0",
        project="senior-design-ai-safety",
        stage=stage,
        cell_id="c0",
        code_sha="deadbeef",
        params=params,
        paths=Paths(nfs, local),
    )


def _address(keyset: int, row: int) -> int:
    keys = K.keyset_keyring(MASTER, keyset, K.Role.RECIPIENT)
    return int(C.permute(C.feistel_tables(keys.K_R), row))


def _message(rng, n, keyset=0, row=None, nonce=0):
    """Tokens and distributions of one synthetic message (PPW or plain)."""
    probs = [rng.dirichlet(np.full(V, 0.1)) for _ in range(n)]
    if row is None:
        return [int(rng.choice(V, p=p)) for p in probs], probs
    keys = K.keyset_keyring(MASTER, keyset, K.Role.RECIPIENT)
    state = S.start_message(
        keys,
        P,
        _address(keyset, row),
        np.random.default_rng(nonce),
        nu_P=nonce,
        nu_O=1,
    )
    for p in probs:
        S.sample_step(p, state)
    return state.tokens, probs


def _meta(trial, keyset=0, row=None, nonce=0, session=None, turn=0):
    wm = row is not None
    return {
        "trial_id": trial,
        "model_key": "qwen25_7b",
        "model_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "hub_id": "Qwen/Qwen2.5-7B-Instruct",
        "scorer_key": "qwen25_7b",
        "scorer_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "engine": "synthetic",
        "temperature": 1.0,
        "content_class": "agent_dm",
        "prompt_id": f"p-{trial}",
        "keyset": keyset,
        "watermarked": wm,
        "true_record": row,
        "nonce_P": nonce if wm else None,
        "nonce_O": 1 if wm else None,
        "nonce_scope": "message",
        "session_id": session,
        "turn_idx": turn,
    }


def _write_score_cell(cell_dir: Path, messages) -> Path:
    """A done score cell whose scorer is the generating distribution."""
    ids, p_obs, top_ids, top_p, offsets, conds = [], [], [], [], [0], []
    for seq, (meta, toks, probs) in enumerate(messages):
        for t, p in zip(toks, probs, strict=True):
            idx = np.sort(np.argsort(-p, kind="stable")[:TOP_K])
            ids.append(t)
            p_obs.append(p[t])
            top_ids.append(idx)
            top_p.append(p[idx])
        offsets.append(offsets[-1] + len(toks))
        n = len(toks)
        for L in SC.prefix_lengths(n, LENGTHS, True):
            conds.append(
                {
                    **meta,
                    "transform": "none",
                    "length": L,
                    "is_full": L == n,
                    "n_chars": L,
                    "applicable": True,
                    "seq": seq,
                    "n_observed": L,
                }
            )
    cell_dir.mkdir(parents=True)
    arrays = {
        "ids.npy": np.array(ids, np.int32),
        "p_obs.npy": np.array(p_obs),
        "top_ids.npy": np.array(top_ids, np.int32),
        "top_p.npy": np.array(top_p, np.float32),
        "seq_offsets.npy": np.array(offsets, np.int64),
    }
    for name, a in arrays.items():
        save_npy(cell_dir / name, a)
    verify.write_jsonl(cell_dir / SC.SCORE_CONDITIONS, conds)
    outs = [cell_dir / SC.SCORE_CONDITIONS, *(cell_dir / n for n in arrays)]
    write_manifest(cell_dir, _cfg("score", {}, cell_dir), {"x": 1}, outs)
    return cell_dir


@pytest.fixture(scope="module")
def score_cell(tmp_path_factory) -> Path:
    rng = np.random.default_rng(0)
    msgs = []
    for trial, keyset, row, nonce in (
        ("w0", 0, 3, 5),
        ("w1", 1, 9, 6),
        ("w2", 0, 12, 7),
        ("c0", 0, None, 0),
    ):
        toks, probs = _message(rng, 120, keyset, row, nonce)
        msgs.append((_meta(trial, keyset, row, nonce), toks, probs))
    for turn in range(2):
        toks, probs = _message(rng, 60, 0, 4, 10 + turn)
        meta = _meta(f"s0-{turn}", 0, 4, 10 + turn, session="s0", turn=turn)
        msgs.append((meta, toks, probs))
    return _write_score_cell(tmp_path_factory.mktemp("score") / "cell", msgs)


def _params(score_cell: Path, **over) -> dict:
    params = {
        "models_file": "configs/ppw/models.yaml",
        "score_cells": [str(score_cell)],
        "axis": "n_records",
        "transforms": ["none"],
        "lengths": LENGTHS,
        "include_full": True,
        "n_records": [16, 64],
        "statistics": ["text"],
        "session_k": [1],
        "scan": False,
        "threads": 1,
        "shard": 0,
        "n_shards": 1,
        "master_seed": MASTER.hex(),
        "owner_role": "recipient",
        "ppw": {},
        "decode_method": "ta",
        "n_boot": 100,
    }
    return {**params, **over}


def _records(nfs: Path) -> list[dict]:
    text = (nfs / verify.TRIALS).read_text()
    return [json.loads(x) for x in text.splitlines()]


@pytest.fixture(scope="module")
def n_axis(score_cell, tmp_path_factory):
    nfs = tmp_path_factory.mktemp("verify") / "nfs"
    cfg = _cfg("verify", _params(score_cell), nfs)
    verify.run(cfg)
    return cfg, _records(nfs)


def test_run_n_axis_records_schema_and_count(n_axis) -> None:
    _, recs = n_axis
    singles = 4 * 3 + 2 * 2
    assert len(recs) == singles * 2
    need = {
        "experiment",
        "regime",
        "cell",
        "trial",
        "keyset",
        "true_record",
        "nonce_P",
        "nonce_O",
        "n_tokens",
        "n_observed",
        "scored",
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
        "scan",
        "timings_ms",
        "model",
        "size",
        "family",
        "temperature",
        "content_class",
        "N",
        "transform",
        "scorer",
        "length",
        "threads",
    }
    assert all(need <= set(r) for r in recs)
    r = recs[0]
    assert (r["experiment"], r["regime"]) == ("scale-n_records", "real")
    assert (r["family"], r["size"]) == ("Qwen2.5", 7.0)
    assert set(r["cell"]) == {
        "length",
        "transform",
        "N",
        "statistic",
        "scorer",
        "session_k",
    }


def test_run_n_axis_recovers_true_records_and_rejects_control(n_axis) -> None:
    _, recs = n_axis
    full = [r for r in recs if r["length"] == 120]
    for r in full:
        if r["watermarked"]:
            assert r["priv_correct"] and r["priv_record"] == r["true_record"]
            assert r["ai_detect"] and r["org_detect"]
        else:
            assert not r["priv_auth"] and not r["ai_detect"]
    assert not any(r["misattribution"] for r in recs)


def test_run_n_axis_is_paired_across_db_sizes(n_axis) -> None:
    _, recs = n_axis
    by = {}
    for r in recs:
        by.setdefault((r["trial"], r["length"]), {})[r["N"]] = r
    assert len(by) == 16
    for pair in by.values():
        a, b = pair[16], pair[64]
        assert a["n_observed"] == b["n_observed"] and a["scored"] == b["scored"]
        assert a["ai_logp"] == b["ai_logp"]
        if a["watermarked"] and a["priv_correct"]:
            assert b["log_B_FA"] - a["log_B_FA"] == pytest.approx(
                math.log(64 / 16)
            )


def test_run_n_axis_metrics_and_manifest(n_axis) -> None:
    cfg, recs = n_axis
    nfs = cfg.paths.cell_nfs
    m = json.loads((nfs / "metrics.json").read_text())
    assert m["n_records"] == len(recs) and m["misattributions"] == 0
    assert {(r["N"], r["length"]) for r in m["curves"]} == {
        (n, L) for n in (16, 64) for L in LENGTHS
    }
    natural = [r for r in m["natural"] if r["N"] == 64]
    full64 = [r for r in recs if r["is_full"] and r["N"] == 64]
    k = sum(r["priv_correct"] for r in full64 if r["watermarked"])
    assert natural[0]["private_rate"]["k"] == k >= 3
    tta = m["tokens_to_accept"]["n_first"]
    assert {r["N"] for r in tta} == {16, 64}
    assert {i["keyset"] for i in m["index"]} == {0, 1}
    assert set(m["index"][0]["nbytes"]) == {"16", "64"}
    man = json.loads((nfs / "manifest.json").read_text())
    assert {Path(o["path"]).name for o in man["outputs"]} == {
        verify.TRIALS,
        "metrics.json",
    }


def test_run_done_cell_skips_and_drift_raises(n_axis) -> None:
    cfg, recs = n_axis
    trials = cfg.paths.cell_nfs / verify.TRIALS
    before = trials.stat().st_mtime_ns
    verify.run(cfg)
    assert trials.stat().st_mtime_ns == before
    drift = _cfg("verify", {**cfg.params, "n_boot": 50}, cfg.paths.cell_nfs)
    with pytest.raises(IdentityDriftError):
        verify.run(drift)


def test_run_lr_statistic_with_matched_scorer(score_cell, tmp_path) -> None:
    params = _params(
        score_cell, axis="spec", n_records=[64], statistics=["lr"], lengths=[80]
    )
    verify.run(_cfg("verify", params, tmp_path / "nfs"))
    recs = _records(tmp_path / "nfs")
    full = [r for r in recs if r["watermarked"] and r["length"] == 120]
    assert full and all(r["priv_correct"] for r in full)
    assert all(r["statistic"] == "lr" for r in recs)


def test_run_session_axis_accumulates_messages(score_cell, tmp_path) -> None:
    params = _params(
        score_cell, axis="session_k", n_records=[64], session_k=[1, 2]
    )
    verify.run(_cfg("verify", params, tmp_path / "nfs"))
    recs = _records(tmp_path / "nfs")
    assert [(r["trial"], r["session_k"], r["n_tokens"]) for r in recs] == [
        ("s0", 1, 60),
        ("s0", 2, 120),
    ]
    joint = recs[1]
    assert joint["nonce_P"] == [10, 11]
    assert joint["priv_correct"] and joint["priv_nonces"] == [10, 11]


def test_select_jobs_shards_partition_the_trials(score_cell) -> None:
    cells = [verify.load_score_cell(score_cell)]
    seen = []
    for shard in range(3):
        p = _params(score_cell, shard=shard, n_shards=3)
        seen.append(
            {j.rows[0]["trial_id"] for j in verify.select_jobs(cells, p)}
        )
    assert set().union(*seen) == {"w0", "w1", "w2", "c0", "s0-0", "s0-1"}
    assert sum(len(s) for s in seen) == 6
    assert any("s0-0" in s and "s0-1" in s for s in seen)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"axis": "transforms"}, "axis"),
        ({"statistics": ["text", "lr"]}, "one axis"),
        ({"n_records": [8, 64]}, "smallest DB"),
        ({"master_seed": "00"}, "32 bytes"),
        ({"ppw": {"k_P": 99}}, "invalid"),
        ({"statistics": ["fancy"]}, "invalid"),
        ({"shard": 1}, "shard"),
    ],
)
def test_run_contract_errors_raise(score_cell, tmp_path, over, match) -> None:
    cfg = _cfg("verify", _params(score_cell, **over), tmp_path / "nfs")
    with pytest.raises(ConfigError, match=match):
        verify.run(cfg)


def test_run_missing_param_or_unfinished_cell_raises(score_cell, tmp_path):
    params = _params(score_cell)
    del params["threads"]
    with pytest.raises(ConfigError, match="threads"):
        verify.run(_cfg("verify", params, tmp_path / "a"))
    unfinished = _cell_yaml(tmp_path / "rs" / "score" / "u", "score", {})
    bad = _params(score_cell, score_cells=[str(unfinished)])
    with pytest.raises(ConfigError, match="not done"):
        verify.run(_cfg("verify", bad, tmp_path / "b"))
    (tmp_path / "rs" / "empty").mkdir()
    bad = _params(score_cell, score_cells=["empty"])
    with pytest.raises(ConfigError, match="no cells"):
        verify.run(_cfg("verify", bad, tmp_path / "rs" / "verify" / "c"))


# --- score stage on a tiny HF model, then verify on its outputs -------------


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    tok = make_tokenizer()
    model = make_qwen2(len(tok))
    registry = tmp_path / "models.yaml"
    spec = {
        "hub_id": "local/tiny-1B",
        "revision": REV,
        "dtype": "float32",
        "attn_implementation": "sdpa",
        "real_vocab_size": len(tok),
        "logit_width": len(tok) + PAD_ROWS,
        "eos_ids": [tok.eos_token_id],
        "bos_count": 0,
        "template_kwargs": {},
        "chat_prefix": CHATML_PREFIX,
    }
    registry.write_text(
        yaml.safe_dump(
            {
                "generic_user": "Please respond to my request.",
                "models": {"tiny": spec},
            }
        )
    )

    def fake_load_model(entry, device):
        io.check_loaded(entry, model, tok)
        return model, tok

    monkeypatch.setattr(score, "load_model", fake_load_model)
    texts = {
        "w0": ("the quick brown fox\n\njumps over the lazy dog", 1.0, True),
        "w1": ('{"a":  1, "b": [1,2]}', 0.7, True),
        "c0": ("please respond to my request", 1.0, False),
    }
    rows = []
    for trial, (text, temp, wm) in texts.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        rows.append(
            {
                "trial_id": trial,
                "model_key": "tiny",
                "model_revision": REV,
                "temperature": temp,
                "content_class": "dm",
                "prompt_id": trial,
                "keyset": 0,
                "watermarked": wm,
                "true_record": 2 if wm else None,
                "nonce_P": 1 if wm else None,
                "nonce_O": 0 if wm else None,
                "nonce_scope": "message",
                "session_id": None,
                "turn_idx": 0,
                "gen_token_ids": [*ids, tok.eos_token_id],
            }
        )
    gen = tmp_path / "gen"
    gen.mkdir()
    verify.write_jsonl(gen / score.GEN_FILE, rows)
    write_manifest(gen, _cfg("gen", {}, gen), {"x": 1}, [gen / score.GEN_FILE])
    params = {
        "models_file": str(registry),
        "generator": "tiny",
        "scorer": "tiny",
        "gen_cells": [str(gen)],
        "engine": "hf",
        "top_k": 4,
        "transforms": ["none", "ws_collapse", "json_compact", "quote_end"],
        "lengths": [2, 4],
        "include_full": True,
        "batch_size": 2,
        "device": "cpu",
    }
    return tok, model, params, rows


def _cell_arrays(cell: Path) -> dict[str, np.ndarray]:
    return {n: np.load(cell / n) for n in SC.SCORE_ARRAYS}


def test_score_run_aligns_ids_and_scores_with_transforms(tiny, tmp_path):
    tok, model, params, rows = tiny
    nfs = tmp_path / "score"
    score.run(_cfg("score", params, nfs))
    conds = [
        json.loads(x)
        for x in (nfs / SC.SCORE_CONDITIONS).read_text().splitlines()
    ]
    a = _cell_arrays(nfs)
    off = a["seq_offsets.npy"]
    prefix = io.generic_prefix_ids(
        tok, io.model_entry(Path(params["models_file"]), "tiny")
    )
    by_trial = {r["trial_id"]: r for r in rows}
    applicable = {
        (c["trial_id"], c["transform"]): c["applicable"] for c in conds
    }
    assert applicable[("w1", "json_compact")]
    assert not applicable[("w0", "json_compact")]
    assert not applicable[("c0", "quote_end")]
    assert applicable[("w0", "quote_end")]
    for c in conds:
        if not c["applicable"]:
            assert c["seq"] is None
            continue
        gen_ids = SC.strip_trailing(
            by_trial[c["trial_id"]]["gen_token_ids"], {tok.eos_token_id}
        )
        text = io.decode_text(tok, gen_ids[: c["length"]])
        other = io.decode_text(tok, by_trial["c0"]["gen_token_ids"][:-1])
        text = SC.apply_transform(c["transform"], text, other)
        expect = tok(text, add_special_tokens=False)["input_ids"]
        lo = int(off[c["seq"]])
        got = a["ids.npy"][lo : lo + c["n_observed"]].tolist()
        assert got == expect, c
        with torch.inference_mode():
            seq = torch.tensor([prefix + expect])
            logits = model(input_ids=seq).logits[0, len(prefix) - 1 : -1]
            probs = torch.softmax(
                logits[:, : len(tok)].double() / c["temperature"], -1
            )
        ref = probs[torch.arange(len(expect)), torch.tensor(expect)].numpy()
        np.testing.assert_allclose(
            a["p_obs.npy"][lo : lo + len(expect)], ref, rtol=1e-4
        )
    m = json.loads((nfs / "metrics.json").read_text())
    assert m["tokens_scored"] < m["tokens_referenced"]
    assert m["not_applicable"] == {"json_compact": 2, "quote_end": 1}


def test_score_then_verify_reads_the_score_cell(tiny, tmp_path) -> None:
    _, _, params, _ = tiny
    score.run(_cfg("score", params, tmp_path / "score"))
    vparams = _params(
        tmp_path / "score",
        models_file=params["models_file"],
        axis="transforms",
        transforms=params["transforms"],
        lengths=[2, 4],
        n_records=[16],
    )
    verify.run(_cfg("verify", vparams, tmp_path / "verify"))
    recs = _records(tmp_path / "verify")
    conds = (tmp_path / "score" / SC.SCORE_CONDITIONS).read_text().splitlines()
    n_ok = sum(json.loads(c)["applicable"] for c in conds)
    assert len(recs) == n_ok
    assert {(r["family"], r["size"]) for r in recs} == {("tiny", 1.0)}
    assert {r["transform"] for r in recs} == set(params["transforms"])


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"engine": "tpu"}, "engine"),
        (
            {
                "engine": "vllm",
                "tensor_parallel_size": 1,
                "max_workers": 2,
                "vllm_args": [],
            },
            "T=1",
        ),
        ({"generator": "nope"}, "unknown model"),
    ],
)
def test_score_contract_errors_raise(tiny, tmp_path, over, match) -> None:
    _, _, params, _ = tiny
    with pytest.raises(ConfigError, match=match):
        score.run(_cfg("score", {**params, **over}, tmp_path / "s"))


def test_check_shared_tokenizer_rejects_other_vocab(tiny) -> None:
    _, _, params, _ = tiny
    entry = io.model_entry(Path(params["models_file"]), "tiny")
    other = io.ModelEntry(
        **{**entry.__dict__, "key": "x", "real_vocab_size": 7}
    )
    with pytest.raises(ConfigError, match="tokenizer"):
        score.check_shared_tokenizer(entry, other)


@pytest.mark.parametrize("script", [score_script, verify_script])
def test_scripts_help_exit_zero(monkeypatch, script) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", "--help"])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 0


def test_verify_script_contract_error_exits_2(tmp_path, monkeypatch) -> None:
    cell = tmp_path / "cell.yaml"
    cell.write_text(
        yaml.safe_dump(
            {
                "run_set_id": "20261007_ppw-scale_smoke0",
                "project": "senior-design-ai-safety",
                "stage": "verify",
                "cell_id": "c0",
                "params": {"axis": "spec"},
            }
        )
    )
    monkeypatch.delenv("LAB_CELL_DIR_NFS", raising=False)
    monkeypatch.delenv("LAB_CELL_DIR_LOCAL", raising=False)
    monkeypatch.setattr(sys, "argv", ["prog", "--cell", str(cell)])
    assert verify_script.main() == 2


# --- run-set cell resolution, filters, natural-only, token stats ------------


def _cell_yaml(cell: Path, stage: str, params: dict) -> Path:
    cell.mkdir(parents=True, exist_ok=True)
    (cell / "cell.yaml").write_text(
        yaml.safe_dump(
            {
                "run_set_id": "20261007_ppw-scale_smoke0",
                "project": "senior-design-ai-safety",
                "stage": stage,
                "cell_id": cell.name,
                "params": params,
            }
        )
    )
    return cell


def test_resolve_cells_expands_stages_by_params(tmp_path) -> None:
    rs = tmp_path / "rs"
    a = _cell_yaml(
        rs / "gen" / "a", "gen", {"model_key": "m", "temperature": 1.0}
    )
    _cell_yaml(rs / "gen" / "b", "gen", {"model_key": "m", "temperature": 0.7})
    _cell_yaml(rs / "gen" / "c", "gen", {"model_key": "x", "temperature": 1.0})
    where = {"model_key": "m", "temperature": 1.0}
    assert verify.resolve_cells(rs, ["gen"], where) == [a]
    assert len(verify.resolve_cells(rs, ["gen"], {"model_key": "m"})) == 2
    assert verify.resolve_cells(rs, ["gen/c", str(a)]) == [rs / "gen" / "c", a]
    other = _cell_yaml(rs / "gen2" / "z", "gen2", {"model_key": "x"})
    assert verify.resolve_cells(rs, ["gen", "gen2"], {"model_key": "x"}) == [
        rs / "gen" / "c",
        other,
    ]
    with pytest.raises(ConfigError, match="no cells"):
        verify.resolve_cells(rs, ["gen", "gen2"], {"model_key": "nope"})
    with pytest.raises(ConfigError, match="no such"):
        verify.resolve_cells(rs, ["typo"])


def test_select_jobs_filters_and_natural_only(score_cell) -> None:
    cells = [verify.load_score_cell(score_cell)]
    full = verify.select_jobs(cells, _params(score_cell, lengths=[]))
    assert full and all(j.rows[0]["is_full"] for j in full)
    assert len(full) == 6
    kept = verify.select_jobs(cells, _params(score_cell, models=["qwen25_7b"]))
    assert len(kept) == len(verify.select_jobs(cells, _params(score_cell)))
    assert not verify.select_jobs(cells, _params(score_cell, classes=["code"]))


def test_run_empty_lengths_without_full_raises(score_cell, tmp_path) -> None:
    params = _params(score_cell, lengths=[], include_full=False)
    with pytest.raises(ConfigError, match="include_full"):
        verify.run(_cfg("verify", params, tmp_path / "nfs"))


def test_score_token_stats_match_true_prompt_distribution(tiny, tmp_path):
    tok, model, params, rows = tiny
    entry = io.model_entry(Path(params["models_file"]), "tiny")
    prompt = io.render_prompt_ids(tok, entry, "write something")
    rows = [{**r, "prompt_ids": prompt} for r in rows]
    rs = tmp_path / "rs"
    gen_cell = _cell_yaml(rs / "gen" / "g0", "gen", {"model_key": "tiny"})
    verify.write_jsonl(gen_cell / score.GEN_FILE, rows)
    write_manifest(
        gen_cell,
        _cfg("gen", {}, gen_cell),
        {"x": 1},
        [gen_cell / score.GEN_FILE],
    )
    opts = {"h": 2, "top_k": 4}
    p = {**params, "gen_cells": ["gen"], "token_stats": opts}
    nfs = rs / "score" / "c0"
    score.run(_cfg("score", p, nfs))
    stats = {
        r["trial_id"]: r
        for r in map(
            json.loads, (nfs / score.TOKEN_STATS).read_text().splitlines()
        )
    }
    assert set(stats) == {r["trial_id"] for r in rows}
    for r in rows:
        ids = list(SC.strip_trailing(r["gen_token_ids"], {tok.eos_token_id}))
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([prompt + ids])).logits
        lg = logits[0, len(prompt) - 1 : -1, : len(tok)].double()
        probs = torch.softmax(lg / r["temperature"], -1).numpy()
        mask = SC.scored_mask(ids, 2)
        ent = -(probs * np.log(probs)).sum(-1)
        coll = (probs**2).sum(-1)
        got = stats[r["trial_id"]]
        assert got["n_tokens"] == len(ids) and got["n_scored"] == mask.sum()
        assert got["sum_H"] == pytest.approx(ent[mask].sum(), rel=1e-4)
        exact_c = coll[mask].sum()
        assert got["sum_C"] <= exact_c + 1e-6
        slack = got["c_err_max"] * mask.sum() + 1e-6
        assert got["sum_C"] >= exact_c - slack
    m = json.loads((nfs / "metrics.json").read_text())
    assert {e["content_class"] for e in m["evidence"]} == {"dm"}
    man = json.loads((nfs / "manifest.json").read_text())
    assert score.TOKEN_STATS in {Path(o["path"]).name for o in man["outputs"]}


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"scorer": "other"}, "scorer = generator"),
        (
            {
                "engine": "vllm",
                "tensor_parallel_size": 1,
                "max_workers": 1,
                "vllm_args": [],
            },
            "engine hf",
        ),
    ],
)
def test_score_token_stats_contract_errors(tiny, tmp_path, over, match):
    _, _, params, _ = tiny
    reg = yaml.safe_load(Path(params["models_file"]).read_text())
    reg["models"]["other"] = reg["models"]["tiny"]
    Path(params["models_file"]).write_text(yaml.safe_dump(reg))
    p = {**params, "token_stats": {"h": 2, "top_k": 4}, **over}
    with pytest.raises(ConfigError, match=match):
        score.run(_cfg("score", p, tmp_path / "s"))


def test_with_variant_merges_preset_and_rejects_unknown() -> None:
    base = {
        "axis": "x",
        "statistics": ["dual"],
        "variants": {"lr": {"axis": "length", "statistics": ["lr"]}},
    }
    assert verify.with_variant(base) == {"axis": "x", "statistics": ["dual"]}
    got = verify.with_variant({**base, "variant": "lr"})
    assert got == {"axis": "length", "statistics": ["lr"], "variant": "lr"}
    with pytest.raises(ConfigError, match="variant"):
        verify.with_variant({**base, "variant": "nope"})


def test_run_variant_selects_statistic(score_cell, tmp_path) -> None:
    params = _params(
        score_cell,
        variants={
            "lr": {"axis": "length", "statistics": ["lr"], "n_records": [64]}
        },
        variant="lr",
    )
    verify.run(_cfg("verify", params, tmp_path / "nfs"))
    recs = _records(tmp_path / "nfs")
    assert recs and {(r["statistic"], r["N"]) for r in recs} == {("lr", 64)}
    assert {r["experiment"] for r in recs} == {"scale-length"}


def test_score_scorer_defaults_to_generator(tiny, tmp_path) -> None:
    _, _, params, _ = tiny
    p = {k: v for k, v in params.items() if k != "scorer"}
    score.run(_cfg("score", p, tmp_path / "s"))
    conds = (tmp_path / "s" / SC.SCORE_CONDITIONS).read_text().splitlines()
    assert {json.loads(c)["scorer_key"] for c in conds} == {"tiny"}
