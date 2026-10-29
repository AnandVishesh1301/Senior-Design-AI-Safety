from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import pipelines.ppw_throughput as pt
import scripts.ppw_throughput as ppw_throughput_script
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.ppw import sampler
from senior_design_ai_safety.ppw.codeword import (
    build_synthetic_index,
    feistel_tables,
    permute,
)
from senior_design_ai_safety.ppw.decode import verify_artifact
from senior_design_ai_safety.ppw.decode_private import (
    Statistic,
    Status,
    decode_index,
)
from senior_design_ai_safety.ppw.keys import Role, keyset_keyring
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw_hf_io import (
    BANK_FORMAT_VERSION,
    BANK_META,
    DecodeState,
    model_entry,
)
from senior_design_ai_safety.utils.run_io import sha256_file

ROOT = Path(__file__).resolve().parents[2]
PPW_FQCN = "senior_design_ai_safety.ppw_vllm:PPWLogitsProcessor"
NOOP_FQCN = "senior_design_ai_safety.ppw_vllm:NoopLogitsProcessor"
GUMBEL = {"algorithm": "gumbel", "key": 20261007, "context_width": 2}
ARMS = {
    "v1_none": {"engine": "vllm", "runner": "v1"},
    "v1_noop": {
        "engine": "vllm",
        "runner": "v1",
        "logits_processors": [NOOP_FQCN],
    },
    "v1_ppw": {
        "engine": "vllm",
        "runner": "v1",
        "logits_processors": [PPW_FQCN],
        "ppw_mode": "ppw",
    },
    "v2_none": {"engine": "vllm", "runner": "v2"},
    "v2_gumbel": {"engine": "vllm", "runner": "v2", "watermark": GUMBEL},
    "hf_none": {"engine": "hf", "chooser": "plain"},
    "hf_ppw": {"engine": "hf", "chooser": "ppw"},
}
A100 = "NVIDIA A100 80GB PCIe"


# --- arms ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "env", "ppw_keys"),
    [
        ("v1_none", {"FLASHINFER_DISABLE_JIT": "1", pt.V2_ENV: "0"}, False),
        ("v1_noop", {"FLASHINFER_DISABLE_JIT": "1", pt.V2_ENV: "0"}, False),
        ("v1_ppw", {"FLASHINFER_DISABLE_JIT": "1", pt.V2_ENV: "0"}, True),
        ("v2_none", {"FLASHINFER_DISABLE_JIT": "1", pt.V2_ENV: None}, False),
        ("v2_gumbel", {"FLASHINFER_DISABLE_JIT": "1", pt.V2_ENV: None}, False),
        ("hf_none", {}, False),
        ("hf_ppw", {}, True),
    ],
)
def test_build_arm_standard_arms_env_and_keys(
    name: str, env: dict, ppw_keys: bool
) -> None:
    arm = pt.build_arm(name, ARMS[name])
    assert arm.env == env
    assert arm.uses_ppw_keys is ppw_keys
    assert arm.runner == ("hf" if name.startswith("hf") else name[:2])


def test_build_arm_freezes_fields() -> None:
    arm = pt.build_arm("v2_gumbel", ARMS["v2_gumbel"])
    assert dict(arm.watermark) == GUMBEL
    with pytest.raises(TypeError):
        arm.watermark["key"] = 1
    assert pt.build_arm("v1_ppw", ARMS["v1_ppw"]).logits_processors == (
        PPW_FQCN,
    )


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (
            {
                "engine": "vllm",
                "runner": "v2",
                "watermark": GUMBEL,
                "logits_processors": [PPW_FQCN],
            },
            "rejects custom logits processors",
        ),
        (
            {
                "engine": "vllm",
                "runner": "v1",
                "watermark": GUMBEL,
                "logits_processors": [NOOP_FQCN],
            },
            "rejects custom logits processors",
        ),
        ({"engine": "vllm", "runner": "v1", "watermark": GUMBEL}, "V2 only"),
        (
            {"engine": "vllm", "runner": "v2", "logits_processors": [PPW_FQCN]},
            "V1 only",
        ),
        ({"engine": "vllm", "runner": "v2", "watermark": {"x": 1}}, "integer"),
        (
            {"engine": "vllm", "runner": "v1", "ppw_mode": "ppw"},
            "needs the PPW",
        ),
        (
            {
                "engine": "vllm",
                "runner": "v1",
                "logits_processors": [PPW_FQCN],
                "ppw_mode": "bogus",
            },
            "ppw_mode must be",
        ),
        (
            {
                "engine": "vllm",
                "runner": "v1",
                "logits_processors": ["mod.Cls"],
            },
            "module:Class",
        ),
        ({"engine": "vllm", "runner": "v3"}, "runner must be"),
        ({"engine": "vllm", "runner": "v1", "chooser": "ppw"}, "no chooser"),
        (
            {"engine": "hf", "chooser": "ppw", "logits_processors": [PPW_FQCN]},
            "HF arms take no",
        ),
        ({"engine": "hf", "chooser": "greedy"}, "chooser must be"),
        ({"engine": "hf", "runner": "v1", "chooser": "plain"}, "runner 'hf'"),
        ({"engine": "sglang"}, "engine must be"),
        ({"engine": "vllm", "runner": "v1", "extra": 1}, "unknown fields"),
    ],
)
def test_build_arm_inconsistent_combination_raises(
    raw: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        pt.build_arm("arm", raw)


def test_abba_schedule_alternates_permutation_and_reverse() -> None:
    arms = sorted(ARMS)
    sched = pt.abba_schedule(arms, 4, seed=11)
    assert len(sched) == 4 * len(arms)
    per_rep = [[a for r, a in sched if r == k] for k in range(4)]
    assert all(sorted(order) == arms for order in per_rep)
    assert per_rep[1] == per_rep[0][::-1]
    assert per_rep[2] == per_rep[0] and per_rep[3] == per_rep[1]
    assert [r for r, _ in sched] == sorted(r for r, _ in sched)
    assert pt.abba_schedule(arms, 4, seed=11) == sched
    positions = {
        a: np.mean([i for i, (_, b) in enumerate(sched) if b == a])
        for a in arms
    }
    assert max(positions.values()) - min(positions.values()) == pytest.approx(
        0.0
    )


@pytest.mark.parametrize(
    ("arms", "repeats"), [([], 2), (["a", "a"], 2), (["a"], 0)]
)
def test_abba_schedule_bad_input_raises(arms: list, repeats: int) -> None:
    with pytest.raises(ValueError):
        pt.abba_schedule(arms, repeats, seed=0)


# --- nvidia-smi parsing ------------------------------------------------------


def test_parse_gpu_snapshot_splits_own_and_other_usage() -> None:
    gpu_csv = (
        f"1, GPU-aaa, {A100}, 550.163.01, 30000, 81920, 12, 1410, 1512, 45,"
        " [N/A]\n"
        "2, GPU-bbb, NVIDIA RTX 6000 Ada Generation, 550.163.01, 600, 49140,"
        " 0, 210, 405, 30, 20.5\n"
    )
    apps_csv = "GPU-aaa, 100, 20000\nGPU-aaa, 200, 9000\nGPU-ccc, 300, 5\n"
    a, b = pt.parse_gpu_snapshot(gpu_csv, apps_csv, own_pids={100})
    assert a.fields["name"] == A100 and a.fields["uuid"] == "GPU-aaa"
    assert a.fields["clocks.sm"] == 1410 and a.fields["power.draw"] is None
    assert (a.own_mib, a.other_mib, a.other_procs) == (20000, 10000, 1)
    assert b.fields["power.draw"] == 20.5
    assert (b.own_mib, b.other_mib, b.other_procs) == (0, 600, 0)


def test_parse_gpu_snapshot_malformed_line_raises() -> None:
    with pytest.raises(ValueError, match="unexpected nvidia-smi"):
        pt.parse_gpu_snapshot("1, GPU-aaa, name\n", "", own_pids=set())


# --- serve metrics -----------------------------------------------------------


def _gpu(other_procs: int = 0) -> dict:
    fields = dict.fromkeys(pt.SMI_GPU_FIELDS)
    fields.update(
        name=A100,
        uuid="GPU-aaa",
        driver_version="550.163.01",
        **{"clocks.sm": 1410, "utilization.gpu": 3},
    )
    return {
        "fields": fields,
        "own_mib": 0,
        "other_mib": 500,
        "other_procs": other_procs,
    }


def _serve_params() -> dict:
    return {
        "tp": 1,
        "batches": [1, 8],
        "input_len": 128,
        "output_len": 256,
        "comparisons": [["v1_ppw", "v1_none"], ["v1_ppw", "v2_none"]],
        "hbm_gb_per_s": {A100: 1935},
        "n_boot": 500,
        "seed": 3,
    }


def _records(slowdown: float, contended_rep: int = -1) -> list[dict]:
    rng = np.random.default_rng(0)
    recs = []
    for rep in range(3):
        base = {b: rng.uniform(1.0, 1.2, size=4) * b**0.3 for b in (1, 8)}
        for arm, factor in (("v1_none", 1.0), ("v1_ppw", slowdown)):
            recs.append(
                {
                    "spec": {
                        "session": f"{rep}_{arm}",
                        "arm": arm,
                        "repeat": rep,
                        "order_pos": 2 * rep + (arm == "v1_ppw"),
                        "key_idx": rep % 2 if arm == "v1_ppw" else None,
                        "tp": 1,
                    },
                    "child": {
                        "batches": [
                            {
                                "batch": b,
                                "warmup_s": [9.9],
                                "elapsed_s": (factor * base[b]).tolist(),
                                "proc_gpu_mib": 4000,
                            }
                            for b in (1, 8)
                        ],
                        "info": {"runner": "v1", "node": "tars"},
                    },
                    "gpu_before": [_gpu(int(rep == contended_rep))],
                    "gpu_after": [_gpu()],
                    "contended": rep == contended_rep,
                }
            )
    return recs


def test_throughput_rows_one_row_per_session_and_batch() -> None:
    entry = model_entry(ROOT / "configs/ppw/models.yaml", "qwen25_05b")
    rows = pt.throughput_rows(
        _records(1.1, contended_rep=1), entry, _serve_params()
    )
    assert len(rows) == 3 * 2 * 2
    r = next(r for r in rows if r["session"] == "1_v1_ppw" and r["batch"] == 8)
    np.testing.assert_allclose(
        r["tok_per_s"], 8 * 256 / np.asarray(r["elapsed_s"])
    )
    np.testing.assert_allclose(
        r["ms_per_token"], 1e3 * np.asarray(r["elapsed_s"]) / 256
    )
    assert r["warmup_s"] == [9.9] and r["key_idx"] == 1
    assert r["revision"] == entry.revision and r["gpu_names"] == [A100]
    assert r["other_procs"] == [[1], [0]] and r["contended"] is True
    assert r["clocks_sm_mhz"] == [[1410], [1410]]


def test_serve_metrics_matched_overhead_and_roofline() -> None:
    entry = model_entry(ROOT / "configs/ppw/models.yaml", "qwen25_05b")
    p = _serve_params()
    rows = pt.throughput_rows(_records(1.1, contended_rep=2), entry, p)
    m = pt.serve_metrics(
        rows, p, weight_bytes=10**9, kv=12288, gpu=_gpu()["fields"]
    )
    comp = {(c["treat"], c["control"], c["batch"]): c for c in m["comparisons"]}
    for b in (1, 8):
        c = comp["v1_ppw", "v1_none", b]
        assert c["n_pairs"] == 3
        assert c["overhead_pct"]["value"] == pytest.approx(10.0)
        assert c["overhead_pct"]["lo"] == pytest.approx(10.0)
        assert c["throughput_change_pct"]["value"] == pytest.approx(-100 / 11)
    assert comp["v1_ppw", "v2_none", 1] == {
        "treat": "v1_ppw",
        "control": "v2_none",
        "batch": 1,
        "n_pairs": 0,
    }
    roof1 = 1935e9 / (1e9 + 255.5 * 12288)
    assert m["roofline_tok_s"]["1"] == pytest.approx(roof1)
    s = m["arms"]["v1_none"]["1"]
    assert s["tok_per_s"]["unit"] == "session"
    assert s["tok_per_s"]["n"] == 12 and s["tok_per_s"]["n_units"] == 3
    assert s["roofline_fraction"] == pytest.approx(
        s["tok_per_s"]["median"]["value"] / roof1
    )
    assert m["arms"]["v1_ppw"]["8"]["n_contended_sessions"] == 1
    assert m["contended"] is True and m["n_sessions"] == 6
    summary = pt._wandb_summary(m)
    assert summary["overhead_pct/v1_ppw_vs_v1_none/B8"] == pytest.approx(10.0)


def test_serve_metrics_unknown_gpu_skips_roofline() -> None:
    entry = model_entry(ROOT / "configs/ppw/models.yaml", "qwen25_05b")
    p = _serve_params()
    rows = pt.throughput_rows(_records(1.0), entry, p)
    gpu = {**_gpu()["fields"], "name": "Unknown GPU"}
    m = pt.serve_metrics(rows, p, weight_bytes=10**9, kv=12288, gpu=gpu)
    assert m["roofline_tok_s"] == {} and m["hbm_gb_per_s"] is None
    assert m["arms"]["v1_none"]["1"]["roofline_fraction"] is None
    assert m["contended"] is False


# --- PPW HF chooser ----------------------------------------------------------


def test_ppw_states_deterministic_addresses_and_nonces() -> None:
    a = pt.ppw_states(7, 1, "recipient", 3, n=5, it=0)
    b = pt.ppw_states(7, 1, "recipient", 3, n=5, it=0)
    c = pt.ppw_states(7, 1, "recipient", 3, n=5, it=1)
    keys = keyset_keyring(pt._master_seed(7), 1, Role.RECIPIENT)
    tabs = feistel_tables(keys.K_R)
    assert [s.address for s in a] == [
        int(permute(tabs, i % 3)) for i in range(5)
    ]
    assert [(s.nu_P, s.nu_O) for s in a] == [(s.nu_P, s.nu_O) for s in b]
    assert [(s.nu_P, s.nu_O) for s in a] != [(s.nu_P, s.nu_O) for s in c]
    assert all(0 <= s.nu_P < 2**8 and 0 <= s.nu_O < 2**4 for s in a)


def _decode_state(n: int, step: int, active: bool = True) -> DecodeState:
    return DecodeState(
        step=step,
        prompt_ids=[[1]] * n,
        generated=[[]] * n,
        active=torch.tensor([active] * n),
        generators=[],
    )


def test_ppw_chooser_matches_numpy_sampler() -> None:
    mine = pt.ppw_states(5, 0, "recipient", 1000, n=3, it=0)
    ref = pt.ppw_states(5, 0, "recipient", 1000, n=3, it=0)
    chooser = pt.PPWChooser(mine)
    rng = np.random.default_rng(1)
    for step in range(8):
        p = rng.dirichlet(np.full(60, 0.3), size=3)
        got = chooser(torch.tensor(p), _decode_state(3, step))
        assert got.dtype == torch.long and got.shape == (3,)
        want = [sampler.sample_step(p[i], ref[i]) for i in range(3)]
        assert got.tolist() == want
    assert [s.layers for s in mine] == [s.layers for s in ref]
    assert any(layer for s in mine for layer in s.layers)


def test_ppw_chooser_inactive_row_raises() -> None:
    chooser = pt.PPWChooser(pt.ppw_states(5, 0, "recipient", 10, n=2, it=0))
    probs = torch.full((2, 4), 0.25, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="active"):
        chooser(probs, _decode_state(2, 0, active=False))


# --- verification latency ----------------------------------------------------


def _write_bank(bank_dir: Path, n_rows: int = 160, k: int = 70) -> None:
    rng = np.random.default_rng(0)
    vocab = 400
    top = np.zeros((n_rows, k), dtype=np.float32)
    tail, ent, sp2 = (np.zeros(n_rows) for _ in range(3))
    for i in range(n_rows):
        p = np.arange(1, vocab + 1.0) ** -rng.uniform(1.0, 1.6)
        p /= p.sum()
        top[i], tail[i] = p[:k], 1.0 - p[:k].sum()
        ent[i], sp2[i] = -(p * np.log(p)).sum(), (p * p).sum()
    arrays = {
        "topk_probs": top,
        "tail_mass": tail,
        "entropy": ent,
        "sum_p2": sp2,
        "prompt_index": (np.arange(n_rows) // 40).astype(np.int16),
        "step": (np.arange(n_rows) % 40).astype(np.int16),
    }
    bank_dir.mkdir(parents=True)
    for name, arr in arrays.items():
        np.save(bank_dir / f"{name}.npy", arr)
    meta = {
        "format_version": BANK_FORMAT_VERSION,
        "prompts": [
            {"index": j, "id": f"C{j % 2 + 1}-0{j}", "class": f"C{j % 2 + 1}"}
            for j in range(n_rows // 40)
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
    (bank_dir / BANK_META).write_text(json.dumps(meta))


@pytest.fixture(scope="module")
def bank_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("bank") / "bank"
    _write_bank(d)
    return d


def test_replay_bank_maps_classes_and_selects(bank_dir: Path) -> None:
    bank = pt.replay_bank(bank_dir, None)
    assert bank.n_rows == 160
    assert list(bank.content_class[:41:40]) == ["C1", "C2"]
    sub = pt.replay_bank(bank_dir, ["C2"])
    assert sub.n_rows == 80 and set(sub.content_class) == {"C2"}


def test_replay_messages_lengths_scoring_and_truth(bank_dir: Path) -> None:
    params = PPWParams()
    keys = keyset_keyring(pt._master_seed(0), 0, Role.RECIPIENT)
    bank = pt.replay_bank(bank_dir, None)
    wm = pt.replay_messages(
        bank, keys, params, 30, "watermarked", 2, 10, np.random.default_rng(0)
    )
    null = pt.replay_messages(
        bank, keys, params, 30, "null", 2, 10, np.random.default_rng(0)
    )
    tabs = feistel_tables(keys.K_R)
    truth = {int(permute(tabs, i)) for i in range(10)}
    for m in wm:
        assert len(m["tokens"]) == 32 and m["address"] in truth
        assert 0 <= m["nu_P"] < 2**params.k_P
        assert m["scoring"].top_ids.shape == (32, params.match_top)
    assert all(m["address"] is None and m["nu_P"] is None for m in null)
    with pytest.raises(ValueError):
        pt.replay_messages(
            bank, keys, params, 30, "human", 1, 10, np.random.default_rng(0)
        )


def _fake_result(status: Status, address: int | None, nonce: int) -> object:
    return SimpleNamespace(
        timings=(("evidence", 0.001), ("private", 0.002), ("total", 0.003)),
        n_slots=(3, 4, 5),
        private=SimpleNamespace(
            status=status,
            decision=SimpleNamespace(address=address, nonces=(nonce,)),
        ),
    )


@pytest.mark.parametrize(
    ("stat", "want"),
    [
        (Statistic.TEXT, None),
        (Statistic.LR, "p_obs"),
        (Statistic.MATCH, "full"),
        (Statistic.DUAL, "full"),
    ],
)
def test_time_verify_scoring_inputs_per_statistic(
    stat: Statistic, want: str | None
) -> None:
    full = SimpleNamespace(p_obs=np.array([0.5, 0.25]), top_ids=1, top_p=1)
    seen = []

    def verify(messages: list, s: Statistic, scoring: list | None) -> object:
        seen.append(scoring)
        return _fake_result(Status.ABSTAIN, None, 0)

    msgs = [{"tokens": [1, 2], "scoring": full, "address": 9, "nu_P": 1}] * 3
    out = pt.time_verify(msgs, stat, 1, verify)
    assert len(seen) == 3 and len(out["msg_ms"]) == 2
    if want is None:
        assert seen[0] is None
    elif want == "full":
        assert seen[0] == [full]
    else:
        (sc,) = seen[0]
        np.testing.assert_array_equal(sc.p_obs, full.p_obs)
        assert sc.top_ids is None


def test_time_verify_counts_correct_and_wrong_records() -> None:
    results = iter(
        [
            _fake_result(Status.AUTHENTICATED, 9, 1),  # warmup, not counted
            _fake_result(Status.AUTHENTICATED, 9, 1),  # correct
            _fake_result(Status.AUTHENTICATED, 9, 2),  # right record, bad nonce
            _fake_result(Status.AUTHENTICATED, 8, 1),  # wrong record
            _fake_result(Status.LIKELY, 8, 1),  # not accepted
            _fake_result(Status.ABSTAIN, None, 0),
        ]
    )
    msgs = [{"tokens": [1], "scoring": None, "address": 9, "nu_P": 1}] * 6
    out = pt.time_verify(msgs, Statistic.TEXT, 1, lambda *a: next(results))
    assert (out["n_correct"], out["n_wrong"]) == (1, 1)
    assert out["status_counts"] == {
        "abstain": 1,
        "authenticated": 3,
        "likely": 1,
    }
    assert out["n_slots"] == [[3, 4, 5]] * 5
    assert out["stage_ms"]["total"] == pytest.approx([3.0] * 5)


def test_time_verify_real_verifier_authenticates_watermarked(
    bank_dir: Path,
) -> None:
    params = PPWParams()
    keys = keyset_keyring(pt._master_seed(0), 0, Role.RECIPIENT)
    bank = pt.replay_bank(bank_dir, None)
    dix = decode_index(build_synthetic_index(keys, params, 1000)[0], params)

    def verify(messages: list, stat: Statistic, scoring: list | None) -> object:
        return verify_artifact(
            messages, keys, params, stat, scoring=scoring, index=dix
        )

    rng = np.random.default_rng(2)
    wm = pt.replay_messages(
        bank, keys, params, 120, "watermarked", 2, 1000, rng
    )
    null = pt.replay_messages(bank, keys, params, 120, "null", 2, 1000, rng)
    got_wm = pt.time_verify(wm, Statistic.LR, 0, verify)
    got_null = pt.time_verify(null, Statistic.LR, 0, verify)
    assert got_wm["n_correct"] == 2 and got_wm["n_wrong"] == 0
    assert got_null["n_wrong"] == 0
    assert all(sum(s) == 120 for s in got_wm["n_slots"])
    assert set(got_wm["stage_ms"]) >= {"evidence", "private", "total"}


def test_verify_metrics_summaries() -> None:
    rows = [
        {
            "threads": 1,
            "mode": "lr",
            "N": 1000,
            "L": 100,
            "kind": "watermarked",
            "msg_ms": [10.0, 20.0, 30.0],
            "stage_ms": {"total": [9.0, 19.0, 29.0]},
            "n_slots": [[25, 25, 50]] * 3,
            "status_counts": {"authenticated": 3},
            "n_correct": 3,
            "n_wrong": 0,
            "index_build_s": 0.1,
            "index_rss_bytes": 1,
        }
    ]
    m = pt.verify_metrics(rows, {"n_boot": 200, "seed": 0})
    (c,) = m["cells"]
    assert c["msg_ms"]["median"]["value"] == 20.0
    assert c["slot_ms_median"] == pytest.approx(0.2)
    assert c["stage_ms_median"] == {"total": 19.0}
    assert m["n_wrong_total"] == 0
    key = "msg_ms_p95/lr/N1000/L100/watermarked/t1"
    assert pt._wandb_summary(m) == {key: 30.0}


# --- cell contract -----------------------------------------------------------


def _cfg(tmp_path: Path, params: dict) -> CellConfig:
    return CellConfig(
        run_set_id="20261007_ppw-bench_smoke1",
        project="senior-design-ai-safety",
        stage="bench",
        cell_id="c0",
        code_sha="abc",
        params=params,
        paths=Paths(tmp_path / "nfs", None),
    )


@pytest.mark.parametrize("kind", [None, "train"])
def test_run_unknown_kind_raises(tmp_path: Path, kind: str | None) -> None:
    with pytest.raises(ConfigError, match="kind"):
        pt.run(_cfg(tmp_path, {"kind": kind}))


def test_run_serve_missing_params_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="missing"):
        pt.run(_cfg(tmp_path, {"kind": "serve", "tp": 1}))


def _verify_params(bank_dir: Path, **over: object) -> dict:
    p = {
        "kind": "verify",
        "bank_dir": str(bank_dir),
        "bank_meta_sha256": sha256_file(bank_dir / BANK_META),
        "classes": None,
        "threads": [1],
        "grid": [
            {"mode": "text", "N": [1000, 10000], "L": [40], "n_messages": 3},
            {"mode": "lr", "N": [1000], "L": [40, 80], "n_messages": 3},
        ],
        "n_warmup": 1,
        "n_true_records": 100,
        "seed": 4,
        "ppw": {"role": "recipient"},
        "scan": False,
        "org": True,
        "session_timeout_s": 600,
        "n_boot": 200,
    }
    p.update(over)
    return p


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"threads": [1.5]}, "threads"),
        (
            {
                "grid": [
                    {"mode": "text", "N": ["1e5"], "L": [4], "n_messages": 1}
                ]
            },
            "N",
        ),
        (
            {
                "grid": [
                    {"mode": "likelihood", "N": [1], "L": [4], "n_messages": 1}
                ]
            },
            "Statistic",
        ),
        ({"grid": [{"mode": "text", "N": [1], "L": [4]}]}, "keys"),
        ({"ppw": {"role": "boss"}}, "boss"),
        ({"bank_meta_sha256": "0" * 64}, "sha256"),
    ],
)
def test_run_verify_bad_params_raise(
    tmp_path: Path, bank_dir: Path, over: dict, match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        pt.run(_cfg(tmp_path, _verify_params(bank_dir, **over)))


def test_script_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(sys, "argv", ["ppw_throughput", "--help"])
    with pytest.raises(SystemExit) as exc:
        ppw_throughput_script.main()
    assert exc.value.code == 0
    assert "--cell" in capsys.readouterr().out


@pytest.mark.slow
def test_run_verify_cell_end_to_end_and_resume(
    tmp_path: Path, bank_dir: Path
) -> None:
    cfg = _cfg(tmp_path, _verify_params(bank_dir))
    pt.run(cfg)
    nfs = tmp_path / "nfs"
    rows = [
        json.loads(line)
        for line in (nfs / "bench_verify.jsonl").read_text().splitlines()
    ]
    cells = {(r["mode"], r["N"], r["L"], r["kind"]) for r in rows}
    assert cells == {
        ("text", 1000, 40, "watermarked"),
        ("text", 1000, 40, "null"),
        ("text", 10000, 40, "watermarked"),
        ("text", 10000, 40, "null"),
        ("lr", 1000, 40, "watermarked"),
        ("lr", 1000, 40, "null"),
        ("lr", 1000, 80, "watermarked"),
        ("lr", 1000, 80, "null"),
    }
    assert all(len(r["msg_ms"]) == 3 and r["n_wrong"] == 0 for r in rows)
    assert rows[0]["info"]["threads_env"]["OMP_NUM_THREADS"] == "1"
    metrics = json.loads((nfs / "metrics.json").read_text())
    assert metrics["n_wrong_total"] == 0 and len(metrics["cells"]) == 8
    manifest = json.loads((nfs / "manifest.json").read_text())
    assert manifest["run_identity"]["kind"] == "verify"
    (session,) = (nfs / "sessions").iterdir()
    assert (session / "000_threads1.json").exists()
    mtime = (nfs / "metrics.json").stat().st_mtime_ns
    pt.run(cfg)  # done cell with the same identity: skipped
    assert (nfs / "metrics.json").stat().st_mtime_ns == mtime


@pytest.mark.gpu
@pytest.mark.slow
def test_run_serve_cell_smoke_qwen25_05b(tmp_path: Path) -> None:
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.skip("needs CUDA_VISIBLE_DEVICES (one held or free GPU)")
    params = {
        "kind": "serve",
        "models_file": "configs/ppw/models.yaml",
        "model_key": "qwen25_05b",
        "tp": 1,
        "arms": ARMS,
        "comparisons": [
            ["v1_ppw", "v1_none"],
            ["v1_ppw", "v1_noop"],
            ["v2_gumbel", "v2_none"],
            ["hf_ppw", "hf_none"],
        ],
        "batches": [1, 4],
        "input_len": 16,
        "output_len": 8,
        "prompt_id_high": 10000,
        "iters": {
            "vllm": {"warmup": 1, "timed": 2},
            "hf": {"warmup": 1, "timed": 2},
        },
        "repeats": 2,
        "seed": 1,
        "ppw": {"n_keys": 2, "n_records": 1000, "role": "recipient"},
        "hbm_gb_per_s": {A100: 1935, "NVIDIA RTX 6000 Ada Generation": 960},
        "session_timeout_s": 900,
        "n_boot": 200,
        "gpu_mem_gb": 8,
    }
    pt.run(_cfg(tmp_path, params))
    m = json.loads((tmp_path / "nfs" / "metrics.json").read_text())
    assert set(m["arms"]) == set(ARMS) and m["n_sessions"] == 14
    rows = (
        (tmp_path / "nfs" / "bench_throughput.jsonl").read_text().splitlines()
    )
    runners = {json.loads(r)["arm"]: json.loads(r)["runner"] for r in rows}
    assert runners["v1_ppw"] == "v1" and runners["v2_gumbel"] == "v2"
    assert all(c["n_pairs"] == 2 for c in m["comparisons"])
