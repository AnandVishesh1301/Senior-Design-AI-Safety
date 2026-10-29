from __future__ import annotations

import dataclasses
import importlib.util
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
import pipelines.ppw_nullprep as nullprep
import pipelines.ppw_nullscore as nullscore
import scripts.ppw_nullscore as nullscore_cli
from senior_design_ai_safety import ppw_data_io as dio
from senior_design_ai_safety import ppw_hf_io as io
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.utils.run_io import (
    IdentityDriftError,
    sha256_file,
    write_manifest,
)
from tests.unit.test_ppw_data_io import _cell, _fake_corpus, _fake_hub
from tests.unit.test_ppw_hf_io import (
    CHATML_PREFIX,
    PAD_ROWS,
    SPECIALS,
    make_qwen2,
    make_tokenizer,
)

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs" / "ppw" / "models.yaml"
PROMPTS = ROOT / "configs" / "ppw" / "prompts" / "ppw_prompts_v1.jsonl"
RUNSETS = ROOT / "configs" / "runsets"
PROJECT = "senior-design-ai-safety"
RS = "20261007_ppw-prep_smoke0"
REV = "0123456789abcdef0123456789abcdef01234567"
GENERIC = "Please respond to my request."
GROUPS = {"N1": [(3, 5), (6, 3)], "N3": [(4, 5)]}  # study -> [(L, n)]


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


@pytest.fixture(scope="module")
def model(tok):
    return make_qwen2(len(tok))


def _registry(root: Path, tok, **over) -> Path:
    spec = {
        "hub_id": "local/tiny",
        "revision": REV,
        "dtype": "float32",
        "attn_implementation": "sdpa",
        "real_vocab_size": len(tok),
        "logit_width": len(tok) + PAD_ROWS,
        "eos_ids": [tok.eos_token_id],
        "bos_count": 0,
        "template_kwargs": {},
        "chat_prefix": CHATML_PREFIX,
        **over,
    }
    path = root / "models.yaml"
    path.write_text(
        yaml.safe_dump({"generic_user": GENERIC, "models": {"tiny": spec}})
    )
    return path


def _prep_cell(
    root: Path,
    vocab: int,
    *,
    seed: int = 0,
    revision: str = REV,
    high: int | None = None,
) -> Path:
    """A done nullprep cell of run-set RS with random passage tables."""
    rng = np.random.default_rng(seed)
    cell = root / RS / "nullprep" / "all"
    outs = []
    for study, specs in GROUPS.items():
        sets = [
            dio.PassageSet(
                study=study,
                length=length,
                files=("s0.json.gz",) * n,
                line_index=np.arange(n, dtype=np.int64),
                urls=tuple(f"https://x/{study}/{length}/{i}" for i in range(n)),
                token_ids=rng.integers(
                    len(SPECIALS), high or vocab, (n, length), dtype=np.int32
                ),
            )
            for length, n in specs
        ]
        outs.append(
            dio.write_passage_table(
                cell / "results" / f"null_passages_{study}.parquet", sets
            )
        )
    cfg = CellConfig(RS, PROJECT, "nullprep", "all", "abc")
    write_manifest(
        cell,
        cfg,
        {"corpus_config_sha256": "c" * 64, "seed": seed},
        outs,
        inputs={
            "tokenizer": {
                "repo_id": "local/tiny",
                "revision": revision,
                "vocab_size": vocab,
            }
        },
    )
    return cell


def _score_cfg(root: Path, registry: Path, shard: int = 0, **over):
    params = {
        "model_key": "tiny",
        "models_file": str(registry),
        "prep_cell": "nullprep/all",
        "studies": ["N1", "N3"],
        "topk_studies": ["N3"],
        "top_k": 4,
        "shard": shard,
        "num_shards": 2,
        "batch_size": 2,
        "device": "cpu",
        **over,
    }
    cid = f"shard-{shard}"
    return CellConfig(
        run_set_id=RS,
        project=PROJECT,
        stage="nullscore",
        cell_id=cid,
        code_sha="abc",
        params={k: v for k, v in params.items() if v is not None},
        paths=Paths(
            root / RS / "nullscore" / cid,
            root / "local" / RS / "nullscore" / cid,
        ),
    )


@pytest.fixture
def setup(tmp_path, monkeypatch, tok, model):
    registry = _registry(tmp_path, tok)
    _prep_cell(tmp_path, len(tok))
    loads: list[str] = []

    def fake_load_model(entry, device):
        loads.append(device)
        io.check_loaded(entry, model, tok)
        return model, tok

    monkeypatch.setattr(nullscore, "load_model", fake_load_model)
    return tmp_path, registry, loads


def _load(cfg: CellConfig, name: str) -> dict[str, np.ndarray]:
    gdir = cfg.paths.cell_local / "scores" / name
    return {p.stem: np.load(p) for p in sorted(gdir.glob("*.npy"))}


# --- pure helpers ------------------------------------------------------------


@pytest.mark.parametrize(("n", "k"), [(10, 4), (3, 4), (0, 2), (7, 1)])
def test_shard_rows_partition_contiguous_balanced(n, k) -> None:
    parts = [nullscore.shard_rows(n, s, k) for s in range(k)]
    assert [i for r in parts for i in r] == list(range(n))
    sizes = [len(r) for r in parts]
    assert max(sizes) - min(sizes) <= 1


def test_group_summary_hand_computed() -> None:
    arrays = {
        "row": np.array([2, 3]),
        "p_obs": np.array([[0.5, 0.25], [1.0, 0.5]]),
        "topk_ids": np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]),
        "topk_probs": np.array(
            [[[0.5, 0.2], [0.25, 0.25]], [[1.0, 0.0], [0.5, 0.1]]]
        ),
    }
    s = nullscore.group_summary(arrays, np.array([[1, 9], [6, 7]]), 0.7)
    assert s["rows"] == [2, 4] and s["n"] == 2 and s["tokens"] == 4
    assert s["mean_log_p_obs"] == pytest.approx(math.log(0.5))
    assert s["mean_entropy"] == 0.7
    assert s["obs_in_topk"] == pytest.approx(0.75)
    assert s["topk_mass_mean"] == pytest.approx(0.7)
    empty = {"row": np.zeros(0, np.int64), "p_obs": np.zeros((0, 3))}
    e = nullscore.group_summary(empty, np.zeros((0, 3), np.int32), None)
    assert e == {
        "rows": [0, 0],
        "n": 0,
        "tokens": 0,
        "mean_log_p_obs": None,
        "mean_entropy": None,
    }


def test_score_group_chunked_equals_single_call(
    monkeypatch, tok, model
) -> None:
    rng = np.random.default_rng(0)
    ids = rng.integers(len(SPECIALS), len(tok), (5, 4), dtype=np.int32)
    prefix = [3, 10, 11, 4]
    kw = {"top_k": 3, "keep_topk": True, "real_vocab_size": len(tok)}
    one, ent_one = nullscore.score_group(model, prefix, ids, batch_size=8, **kw)
    monkeypatch.setattr(nullscore, "CHUNK_BATCHES", 1)
    chunked, ent = nullscore.score_group(model, prefix, ids, batch_size=2, **kw)
    assert one.keys() == chunked.keys() == {"p_obs", "topk_ids", "topk_probs"}
    for k in one:
        np.testing.assert_allclose(chunked[k], one[k], rtol=1e-5)
    assert chunked["topk_ids"].dtype == np.int32
    assert ent == pytest.approx(ent_one, rel=1e-5)


def test_score_group_zero_p_hat_raises(monkeypatch) -> None:
    fake = io.TokenScores(
        p_obs=np.array([0.5, 0.0]),
        topk_ids=np.zeros((2, 1), dtype=np.int64),
        topk_probs=np.ones((2, 1)),
        entropy=np.zeros(2),
    )
    monkeypatch.setattr(nullscore, "score_texts", lambda *a, **k: [fake])
    with pytest.raises(FloatingPointError, match="p_hat"):
        nullscore.score_group(
            None,
            [1],
            np.zeros((1, 2), dtype=np.int32),
            top_k=1,
            keep_topk=False,
            real_vocab_size=5,
            batch_size=1,
        )


# --- pipeline ----------------------------------------------------------------


def test_run_two_shards_cover_rows_and_match_reference(
    setup, tok, model
) -> None:
    root, registry, loads = setup
    cfgs = [_score_cfg(root, registry, shard=s) for s in (0, 1)]
    for cfg in cfgs:
        nullscore.run(cfg)
    assert loads == ["cpu", "cpu"]
    entry = io.model_entry(registry, "tiny")
    prefix = io.render_prompt_ids(tok, entry, GENERIC)
    prep = root / RS / "nullprep" / "all"
    prep_man = json.loads((prep / "manifest.json").read_text())
    v = len(tok)
    for study in GROUPS:
        table = prep / "results" / f"null_passages_{study}.parquet"
        for g in dio.read_passage_table(table, None):
            name = f"{g.study}_L{g.length}"
            parts = [_load(cfg, name) for cfg in cfgs]
            rows = np.concatenate([p["row"] for p in parts])
            assert rows.tolist() == list(range(len(g.files)))
            p_obs = np.concatenate([p["p_obs"] for p in parts])
            assert p_obs.shape == g.token_ids.shape
            assert all(("topk_ids" in p) == (study == "N3") for p in parts)
            with torch.inference_mode():
                for i, obs in enumerate(g.token_ids.tolist()):
                    seq = torch.tensor([prefix + obs])
                    logits = model(input_ids=seq).logits[0, len(prefix) - 1 :]
                    probs = torch.softmax(logits[:-1, :v].double(), -1)
                    ref = probs[torch.arange(len(obs)), torch.tensor(obs)]
                    np.testing.assert_allclose(p_obs[i], ref, rtol=1e-5)
                    if study != "N3":
                        continue
                    part = parts[int(i >= len(parts[0]["row"]))]
                    j = i - int(part["row"][0])
                    assert part["topk_ids"].shape[1:] == (g.length, 4)
                    assert (part["topk_ids"][j, :, 0] == probs.argmax(-1)).all()
                    top = probs.topk(4, -1).values.numpy()
                    np.testing.assert_allclose(
                        part["topk_probs"][j], top, rtol=1e-5
                    )
    for cfg in cfgs:
        man = json.loads((cfg.paths.cell_nfs / "manifest.json").read_text())
        ident = man["run_identity"]
        assert ident["tables_sha256"] == {
            Path(o["path"]).stem.removeprefix("null_passages_"): o["sha256"]
            for o in prep_man["outputs"]
        }
        assert ident["prep_run_identity"] == prep_man["run_identity"]
        assert ident["model"]["generic_user"] == GENERIC
        assert man["inputs"]["prefix_ids"] == prefix
        names = {
            Path(o["path"]).relative_to(cfg.paths.cell_local).as_posix()
            for o in man["outputs"][1:]
        }
        assert names == {
            f"scores/{g}/{k}.npy"
            for g, keys in {
                "N1_L3": ("row", "p_obs"),
                "N1_L6": ("row", "p_obs"),
                "N3_L4": ("row", "p_obs", "topk_ids", "topk_probs"),
            }.items()
            for k in keys
        }
    metrics = [
        json.loads((c.paths.cell_nfs / "metrics.json").read_text())
        for c in cfgs
    ]
    assert [m["groups"]["N1_L3"]["rows"] for m in metrics] == [[0, 2], [2, 5]]
    assert sum(m["n_passages"] for m in metrics) == 13
    assert metrics[0]["prefix_ids"] == prefix and metrics[0]["gpu"] == "cpu"


def test_run_done_cell_skips_and_drift_raises(setup, tok) -> None:
    root, registry, loads = setup
    cfg = _score_cfg(root, registry)
    nullscore.run(cfg)
    nullscore.run(cfg)
    assert loads == ["cpu"]
    with pytest.raises(IdentityDriftError, match="top_k"):
        nullscore.run(
            dataclasses.replace(cfg, params={**cfg.params, "top_k": 3})
        )
    _prep_cell(root, len(tok), seed=1)
    with pytest.raises(IdentityDriftError, match="tables_sha256"):
        nullscore.run(cfg)
    assert loads == ["cpu"]


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"top_k": None}, ConfigError, "missing"),
        ({"studies": []}, ConfigError, "studies"),
        ({"topk_studies": ["E24"]}, ConfigError, "topk_studies"),
        ({"shard": 2}, ConfigError, "shard"),
        (
            {"studies": ["N1", "N2"], "topk_studies": []},
            ConfigError,
            "no passage table for N2",
        ),
        ({"model_key": "absent"}, ConfigError, "unknown model key"),
        ({"prep_cell": "nullprep/other"}, ConfigError, "not done"),
        ({"top_k": 10**6}, ConfigError, "top_k"),
    ],
)
def test_run_contract_errors_raise_before_loading(
    setup, change, error, match
) -> None:
    root, registry, loads = setup
    with pytest.raises(error, match=match):
        nullscore.run(_score_cfg(root, registry, **change))
    assert not loads


@pytest.mark.parametrize(
    ("prep_kw", "match"),
    [
        ({"revision": "f" * 40}, "tokenized by"),
        ({"high": 10**4}, "outside the real vocab"),
    ],
)
def test_run_prep_artifact_mismatch_raises(setup, tok, prep_kw, match) -> None:
    root, registry, loads = setup
    _prep_cell(root, len(tok), **prep_kw)
    with pytest.raises(dio.ArtifactMismatchError, match=match):
        nullscore.run(_score_cfg(root, registry))
    assert not loads


def test_run_other_run_set_prep_cell_raises(setup) -> None:
    root, registry, _ = setup
    cfg = dataclasses.replace(
        _score_cfg(root, registry), run_set_id="20261007_ppw-prep"
    )
    with pytest.raises(dio.ArtifactMismatchError, match="run_set_id"):
        nullscore.run(cfg)


def test_run_base_model_or_no_heavy_dir_raises(setup, tok) -> None:
    root, registry, loads = setup
    cfg = _score_cfg(root, registry)
    with pytest.raises(ConfigError, match="heavy"):
        nullscore.run(
            dataclasses.replace(cfg, paths=Paths(cfg.paths.cell_nfs, None))
        )
    base = _registry(root, tok, chat_prefix=None)
    with pytest.raises(ConfigError, match="chat model"):
        nullscore.run(_score_cfg(root, base))
    assert not loads


def test_script_contract_error_exits_2(tmp_path, monkeypatch) -> None:
    cell = tmp_path / "cell.yaml"
    cell.write_text(
        yaml.safe_dump(
            {
                "run_set_id": RS,
                "project": PROJECT,
                "stage": "nullscore",
                "cell_id": "shard-0",
                "params": {"model_key": "qwen25_05b"},
            }
        )
    )
    monkeypatch.setenv("LAB_CELL_DIR_LOCAL", str(tmp_path / "local"))
    monkeypatch.delenv("LAB_CELL_DIR_NFS", raising=False)
    monkeypatch.setattr(sys, "argv", ["ppw_nullscore", "--cell", str(cell)])
    assert nullscore_cli.main() == 2


# --- integration params of the sibling stages (smoke run-set) ----------------


def test_select_prompts_per_class_keeps_first_in_file_order() -> None:
    sha = sha256_file(PROMPTS)
    got = ppw_bank.select_prompts(PROMPTS, sha, ["C6", "C1"], per_class=2)
    assert [r.id for r in got] == ["C1-01", "C1-02", "C6-01", "C6-02"]
    assert len(ppw_bank.select_prompts(PROMPTS, sha, ["C1", "C6"])) == 20
    for bad in (0, True, "3"):
        with pytest.raises(ConfigError, match="per_class"):
            ppw_bank.select_prompts(PROMPTS, sha, ["C1"], per_class=bad)


def test_bank_run_identity_has_prompts_per_class_only_when_set() -> None:
    entry = io.model_entry(REGISTRY, "qwen25_05b")
    params = {k: 0 for k in ppw_bank.PARAMS}
    cfg = CellConfig(RS, PROJECT, "bank", "all", "abc", params=params)
    assert "prompts_per_class" not in ppw_bank.run_identity(cfg, entry)
    capped = dataclasses.replace(cfg, params={**params, "prompts_per_class": 3})
    assert ppw_bank.run_identity(capped, entry)["prompts_per_class"] == 3


def test_nullprep_max_per_group_caps_groups_and_enters_identity(
    tmp_path, monkeypatch
) -> None:
    corpus, tok_dir = _fake_corpus(tmp_path)
    _fake_hub(monkeypatch, tmp_path / "hub", tok_dir)
    base = _cell(tmp_path, corpus, seed=0)
    cfg = dataclasses.replace(base, params={**base.params, "max_per_group": 2})
    nullprep.run(cfg)
    cell = cfg.paths.cell_nfs
    man = json.loads((cell / "manifest.json").read_text())
    assert man["run_identity"] == {
        "corpus_config_sha256": sha256_file(corpus),
        "seed": 0,
        "max_per_group": 2,
    }
    outs = {Path(o["path"]).name: o["sha256"] for o in man["outputs"]}
    sets = [
        s
        for study in ("N1", "E24")
        for s in dio.read_passage_table(
            cell / "results" / f"null_passages_{study}.parquet",
            outs[f"null_passages_{study}.parquet"],
        )
    ]
    assert [(s.study, s.length, len(s.files)) for s in sets] == [
        ("N1", 3, 2),
        ("N1", 5, 2),
        ("E24", 4, 2),
    ]
    with pytest.raises(IdentityDriftError, match="max_per_group"):
        nullprep.run(base)


@pytest.mark.parametrize("cap", [0, True, "8"])
def test_nullprep_bad_max_per_group_raises(tmp_path, cap) -> None:
    corpus, _ = _fake_corpus(tmp_path)
    base = _cell(tmp_path, corpus, seed=0)
    cfg = dataclasses.replace(
        base, params={**base.params, "max_per_group": cap}
    )
    with pytest.raises(ConfigError, match="max_per_group"):
        nullprep.run(cfg)


# --- run-set specs -----------------------------------------------------------


@pytest.mark.parametrize(
    "run_set_id", ["20261007_ppw-prep_smoke1", "20261007_ppw-prep"]
)
def test_runset_spec_consistent_with_repo_configs(run_set_id) -> None:
    spec = yaml.safe_load((RUNSETS / f"{run_set_id}.yaml").read_text())
    assert spec["run_set_id"] == run_set_id and spec["project"] == PROJECT
    assert spec.get("smoke", False) == ("_smoke" in run_set_id)
    registry = io.load_registry(REGISTRY)
    stages = {s["name"]: s for s in spec["stages"]}
    bank_models: set[str] = set()
    for i, s in enumerate(spec["stages"]):
        assert importlib.util.find_spec(s["module"]) is not None
        earlier = {t["name"] for t in spec["stages"][:i]}
        assert set(s.get("after", [])) <= earlier
        p, grid, req = s["params"], s.get("grid", {}), s["requirements"]
        if req.get("gpus"):
            assert req["gpu_models"] == ["A100-80GB-PCIe"]
            assert req["use_held"] and req["hold_label"] == "probes"
            assert req["heavy"] and req["nodes"] == ["tars"]
        if s["module"] == "scripts.ppw_nullprep":
            corpus, _ = dio.load_null_corpus_config(ROOT / p["corpus_config"])
        elif s["module"] == "scripts.ppw_bank":
            assert set(ppw_bank.PARAMS) <= set(p)
            assert set(ppw_bank.GATE_PARAMS) <= set(p["gates"])
            ppw_bank.select_prompts(
                ROOT / p["prompts_file"],
                p["prompts_sha256"],
                p["classes"],
                p.get("prompts_per_class"),
            )
            keys = grid.get("model_key", [p["model_key"]])
            assert set(keys) <= set(registry)
            bank_models |= set(keys)
        elif s["module"] == "scripts.ppw_nullscore":
            assert set(nullscore.PARAMS) - {"shard"} <= set(p)
            assert grid["shard"] == list(range(p["num_shards"]))
            prep_stage, prep_cell = p["prep_cell"].split("/")
            assert prep_stage in s["after"] and prep_cell == "all"
            assert not stages[prep_stage].get("grid")
            assert set(p["topk_studies"]) <= set(p["studies"])
            assert set(p["studies"]) == set(corpus.studies)
            entry = registry[p["model_key"]]
            assert (entry.hub_id, entry.revision, entry.real_vocab_size) == (
                corpus.tokenizer.repo_id,
                corpus.tokenizer.revision,
                corpus.tokenizer.vocab_size,
            )
            assert entry.dtype == "float32"
    expected = {"qwen25_05b"}
    if "_smoke" not in run_set_id:
        expected |= {"gemma2_2b", "qwen3_4b_nothink", "qwen3_4b_2507"}
    assert bank_models == expected


# --- GPU smoke ---------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
def test_run_real_qwen25_scores_passage(tmp_path) -> None:
    """Real pinned scorer on two short passages (Hub or warm HF cache)."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from transformers import AutoTokenizer

    entry = io.model_entry(REGISTRY, "qwen25_05b")
    tok = AutoTokenizer.from_pretrained(io.snapshot_dir(entry))
    texts = [
        "The city council met on Tuesday to discuss the budget for next "
        "year, including new funding for parks and public libraries.",
        "Scientists said the new telescope will begin observations in the "
        "spring after engineers finish testing its cooling system.",
    ]
    ids = np.array(
        [tok(t, add_special_tokens=False)["input_ids"][:16] for t in texts],
        dtype=np.int32,
    )
    cell = tmp_path / RS / "nullprep" / "all"
    table = dio.write_passage_table(
        cell / "results" / "null_passages_N3.parquet",
        [dio.PassageSet("N3", 16, ("a", "b"), np.arange(2), ("u0", "u1"), ids)],
    )
    write_manifest(
        cell,
        CellConfig(RS, PROJECT, "nullprep", "all", ""),
        {"seed": 0},
        [table],
        inputs={
            "tokenizer": {
                "repo_id": entry.hub_id,
                "revision": entry.revision,
                "vocab_size": entry.real_vocab_size,
            }
        },
    )
    cfg = CellConfig(
        run_set_id=RS,
        project=PROJECT,
        stage="nullscore",
        cell_id="shard-0",
        code_sha="",
        params={
            "model_key": "qwen25_05b",
            "models_file": "configs/ppw/models.yaml",
            "prep_cell": "nullprep/all",
            "studies": ["N3"],
            "topk_studies": ["N3"],
            "top_k": 64,
            "shard": 0,
            "num_shards": 1,
            "batch_size": 2,
        },
        paths=Paths(tmp_path / RS / "nullscore" / "shard-0", tmp_path / "loc"),
    )
    nullscore.run(cfg)
    m = json.loads((cfg.paths.cell_nfs / "metrics.json").read_text())
    g = m["groups"]["N3_L16"]
    assert g["n"] == 2 and g["obs_in_topk"] > 0.5
    assert -8.0 < g["mean_log_p_obs"] < 0.0
    assert m["prefix_ids"] == io.generic_prefix_ids(tok, entry)
