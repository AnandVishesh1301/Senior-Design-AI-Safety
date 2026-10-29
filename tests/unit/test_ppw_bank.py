from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import pipelines.ppw_bank as ppw_bank
import scripts.ppw_bank as ppw_bank_script
from senior_design_ai_safety import ppw_hf_io as io
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.utils.run_io import IdentityDriftError, sha256_file
from tests.unit.test_ppw_hf_io import (
    CHATML_PREFIX,
    PAD_ROWS,
    make_qwen2,
    make_tokenizer,
)

GATES = {
    "prose_classes": ["C1", "C2", "C3"],
    "prose_min_tokens": 3,
    "prose_min_fraction": 0.9,
    "max_mean_tail_mass": 1e-3,
    "openings_tokens": 2,
    "step_buckets": [[0, 2], [2, 4]],
    "median_entropy_classes": ["C6", "C7"],
    "median_entropy_range": [0.05, 0.5],
}


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _synthetic_bank() -> io.Bank:
    sample = {"seed": 0}
    meta = {
        "positions_per_prompt": 4,
        "prompts": [
            {"id": "C1-01", "class": "C1", "positions": 4},
            {"id": "C2-01", "class": "C2", "positions": 4},
            {"id": "C6-01", "class": "C6", "positions": 3},
        ],
        "samples": [
            {
                **sample,
                "prompt_id": "C1-01",
                "sample_index": 0,
                "n_tokens": 2,
                "hit_eos": True,
                "budget": 4,
            },
            {
                **sample,
                "prompt_id": "C1-01",
                "sample_index": 1,
                "n_tokens": 2,
                "hit_eos": False,
                "budget": 2,
            },
            {
                **sample,
                "prompt_id": "C2-01",
                "sample_index": 0,
                "n_tokens": 4,
                "hit_eos": False,
                "budget": 4,
            },
            {
                **sample,
                "prompt_id": "C6-01",
                "sample_index": 0,
                "n_tokens": 3,
                "hit_eos": True,
                "budget": 4,
            },
        ],
    }
    arrays = {
        "prompt_index": np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]),
        "step": np.array([0, 1, 0, 1, 0, 1, 2, 3, 0, 1, 2]),
        "entropy": np.array([1, 2, 3, 4, 2, 2, 2, 2, 0.1, 0.2, 0.3]),
        "sum_p2": np.array([0.5] * 8 + [0.9] * 3),
        "tail_mass": np.array([0.0] * 10 + [0.022]),
    }
    return io.Bank(meta=meta, arrays=arrays)


def test_bank_metrics_hand_computed() -> None:
    m = ppw_bank.bank_metrics(_synthetic_bank(), GATES)
    ent = m["entropy_nats"]
    assert ent["overall"] == pytest.approx(18.6 / 11)
    assert ent["prose"] == pytest.approx(2.25)
    assert ent["by_class"] == pytest.approx({"C1": 2.5, "C2": 2.0, "C6": 0.2})
    assert ent["openings"] == pytest.approx(14.3 / 8)
    assert ent["by_step"] == pytest.approx({"0-1": 14.3 / 8, "2-3": 4.3 / 3})
    ev = m["evidence_per_token"]
    assert ev["nats"]["prose"] == pytest.approx(1.75)
    assert ev["nats"]["by_class"]["C6"] == pytest.approx(0.1)
    assert ev["bits"]["prose"] == pytest.approx(1.75 / math.log(2))
    assert m["tail_mass"]["mean"] == pytest.approx(0.002)
    assert m["tail_mass"]["max"] == pytest.approx(0.022)
    assert m["per_prompt"]["C1-01"] == {"positions": 4, "samples_needed": 2}
    g = m["gates"]
    assert g["i_positions_reached"] == {"pass": False, "failing": ["C6-01"]}
    assert g["ii_prose_reach_min_tokens"] == {
        "pass": False,
        "fraction": 0.5,
        "n_samples": 2,
    }
    assert g["tail_mass_mean"]["pass"] is False
    assert g["iv_median_entropy_in_range"] == {
        "C6": {"median": pytest.approx(0.2), "in_range": True}
    }
    assert m["n_positions"] == 11


def test_bank_metrics_passing_gates() -> None:
    bank = _synthetic_bank()
    meta = {**bank.meta}
    meta["prompts"] = [{**p, "positions": 4} for p in meta["prompts"]]
    meta["samples"] = [s for s in meta["samples"] if s["prompt_id"] == "C2-01"]
    arrays = {**bank.arrays, "tail_mass": np.zeros(11)}
    m = ppw_bank.bank_metrics(io.Bank(meta=meta, arrays=arrays), GATES)
    assert m["gates"]["i_positions_reached"]["pass"] is True
    assert m["gates"]["ii_prose_reach_min_tokens"]["pass"] is True
    assert m["gates"]["tail_mass_mean"]["pass"] is True


@pytest.fixture
def setup(tmp_path, monkeypatch):
    tok = make_tokenizer()
    model = make_qwen2(len(tok))
    registry = tmp_path / "models.yaml"
    spec = {
        "hub_id": "local/tiny",
        "revision": "0123456789abcdef0123456789abcdef01234567",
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
    prompts = tmp_path / "prompts.jsonl"
    rows = [
        ("C1-01", "C1", "write a story about the sea", 600),
        ("C1-02", "C1", "the quick brown fox", 600),
        ("C6-01", "C6", "please respond", None),
        ("FOLLOWUP-1", "FOLLOWUP", "continue", None),
    ]
    prompts.write_text(
        "".join(
            json.dumps(
                {"id": i, "class": c, "prompt": p, "min_words": w, "notes": ""}
            )
            + "\n"
            for i, c, p, w in rows
        )
    )
    loads = []

    def fake_load_model(entry, device):
        loads.append(device)
        io.check_loaded(entry, model, tok)
        return model, tok

    monkeypatch.setattr(ppw_bank, "load_model", fake_load_model)
    params = {
        "model_key": "tiny",
        "models_file": str(registry),
        "prompts_file": str(prompts),
        "prompts_sha256": sha256_file(prompts),
        "classes": ["C1", "C6"],
        "positions_per_prompt": 6,
        "top_k_store": 8,
        "top_ids_store": 2,
        "max_new_tokens": 4,
        "max_samples_per_prompt": 3,
        "seed": 0,
        "batch_size": 2,
        "device": "cpu",
        "gates": GATES,
    }
    cfg = CellConfig(
        run_set_id="20261006_ppw-bank_smoke0",
        project="senior-design-ai-safety",
        stage="bank",
        cell_id="model-tiny",
        code_sha="deadbeef",
        params=params,
        paths=Paths(tmp_path / "nfs", tmp_path / "local"),
    )
    return cfg, loads


def test_run_end_to_end_writes_bank_metrics_manifest(setup) -> None:
    cfg, loads = setup
    ppw_bank.run(cfg)
    assert loads == ["cpu"]
    nfs, bank_dir = cfg.paths.cell_nfs, cfg.paths.cell_local / "bank"
    man = json.loads((nfs / "manifest.json").read_text())
    outs = {Path(o["path"]).name: o for o in man["outputs"]}
    assert set(outs) == {
        "metrics.json",
        io.BANK_META,
        *(f"{n}.npy" for n in io.bank_array_specs(1, 1)),
    }
    assert outs["topk_probs.npy"]["sha256"] == sha256_file(
        bank_dir / "topk_probs.npy"
    )
    assert (
        man["run_identity"]["model"]["revision"]
        == "0123456789abcdef0123456789abcdef01234567"
    )
    assert man["inputs"]["prompts_sha256"] == cfg.params["prompts_sha256"]
    bank = io.open_bank(bank_dir)
    assert [p["id"] for p in bank.meta["prompts"]] == [
        "C1-01",
        "C1-02",
        "C6-01",
    ]
    assert bank.meta["n_positions"] == 18
    assert bank.arrays["topk_probs"].shape == (18, 8)
    metrics = json.loads((nfs / "metrics.json").read_text())
    assert metrics["gates"]["i_positions_reached"]["pass"] is True
    assert metrics["gpu"] == "cpu" and metrics["n_positions"] == 18
    assert set(metrics["entropy_nats"]["by_class"]) == {"C1", "C6"}


def test_run_done_cell_skips_and_drift_raises(setup) -> None:
    cfg, loads = setup
    ppw_bank.run(cfg)
    ppw_bank.run(cfg)
    assert loads == ["cpu"]
    drifted = dataclasses.replace(cfg, params={**cfg.params, "seed": 1})
    with pytest.raises(IdentityDriftError, match="seed"):
        ppw_bank.run(drifted)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"prompts_sha256": "0" * 64}, "sha256"),
        ({"classes": ["C1", "C5"]}, "no prompts"),
        ({"model_key": "absent"}, "unknown model key"),
        ({"top_k_store": None}, "missing"),
        ({"gates": {}}, "gates.prose_classes"),
    ],
)
def test_run_contract_errors_raise(setup, change, match) -> None:
    cfg, loads = setup
    params = {**cfg.params, **change}
    params = {k: v for k, v in params.items() if v is not None}
    with pytest.raises(ConfigError, match=match):
        ppw_bank.run(dataclasses.replace(cfg, params=params))
    assert not loads


def test_run_without_heavy_dir_raises(setup) -> None:
    cfg, _ = setup
    cfg = dataclasses.replace(cfg, paths=Paths(cfg.paths.cell_nfs, None))
    with pytest.raises(ConfigError, match="heavy"):
        ppw_bank.run(cfg)


def test_script_help_exits_zero(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["ppw_bank", "--help"])
    with pytest.raises(SystemExit) as exc:
        ppw_bank_script.main()
    assert exc.value.code == 0


def test_script_contract_error_exits_2(tmp_path, monkeypatch) -> None:
    cell = tmp_path / "cell.yaml"
    cell.write_text(
        yaml.safe_dump(
            {
                "run_set_id": "20261006_ppw-bank_smoke0",
                "project": "senior-design-ai-safety",
                "stage": "bank",
                "cell_id": "c",
                "params": {"model_key": "qwen25_05b"},
            }
        )
    )
    monkeypatch.setenv("LAB_CELL_DIR_LOCAL", str(tmp_path / "local"))
    monkeypatch.delenv("LAB_CELL_DIR_NFS", raising=False)
    monkeypatch.setattr(sys, "argv", ["ppw_bank", "--cell", str(cell)])
    assert ppw_bank_script.main() == 2
