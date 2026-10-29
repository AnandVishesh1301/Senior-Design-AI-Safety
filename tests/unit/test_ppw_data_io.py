from __future__ import annotations

import copy
import dataclasses
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import pipelines.ppw_nullprep as nullprep
import scripts.ppw_nullprep as nullprep_cli
from senior_design_ai_safety import ppw_data_io as dio
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.utils.run_io import (
    IdentityDriftError,
    cell_is_done,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[2]
REAL_CONFIG = ROOT / "configs" / "ppw" / "null_corpus.yaml"
DS_REV = "a" * 40
TOK_REV = "b" * 40
N_WORDS = 50


def _tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"[UNK]": 0, **{f"w{i}": i + 1 for i in range(N_WORDS)}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]")


def _ids(text: str) -> list[int]:
    return [int(w[1:]) + 1 for w in text.split()]


def _text(rng: np.random.Generator, n_words: int) -> str:
    return " ".join(f"w{i}" for i in rng.integers(0, N_WORDS, n_words))


def _shard(path: Path, lengths: list[int], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = [
        {"text": _text(rng, n), "url": f"https://x/{path.stem}/{i}", "ts": ""}
        for i, n in enumerate(lengths)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    return rows


def _rows(path: Path) -> list[tuple[int, tuple[str, str]]]:
    return [(i, (u, t)) for i, u, t in dio.iter_documents(path)]


def _raw_config(**overrides: object) -> dict:
    raw = yaml.safe_load(REAL_CONFIG.read_text())
    raw.update(overrides)
    return raw


def test_null_corpus_repo_config_matches_protocol_totals() -> None:
    cfg, sha = dio.load_null_corpus_config(REAL_CONFIG)
    assert sha == sha256_file(REAL_CONFIG)
    per_study = {
        s: sum(g.count for g in cfg.groups if g.study == s) for s in cfg.studies
    }
    assert per_study == {"N1": 23000, "N2": 62000, "N3": 4020, "E24": 8040}
    assert sum(per_study.values()) == 97060
    lengths = {
        s: [g.length for g in cfg.groups if g.study == s] for s in cfg.studies
    }
    assert lengths == {
        "N1": [50, 100, 150, 200, 300],
        "N2": [100, 200],
        "N3": [100],
        "E24": [100],
    }
    src = cfg.source
    assert (src.repo_id, src.subdir) == ("allenai/c4", "realnewslike")
    assert src.revision == "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
    assert list(src.passage_files) == [
        f"c4-train.{i:05d}-of-00512.json.gz" for i in range(7)
    ]
    assert list(src.unigram_files) == ["c4-train.00007-of-00512.json.gz"]
    assert cfg.min_tokens == 360 and cfg.max_length == 300
    assert cfg.tokenizer.repo_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg.tokenizer.revision.startswith("7ae5576")
    assert cfg.tokenizer.vocab_size == 151665


def _mutate(raw: dict, case: str) -> dict:
    raw = copy.deepcopy(raw)
    if case == "short_revision":
        raw["source"]["revision"] = "1588ec4"
    elif case == "tokenizer_branch":
        raw["tokenizer"]["revision"] = "main"
    elif case == "bad_sha":
        name = next(iter(raw["source"]["passage_files"]))
        raw["source"]["passage_files"][name] = "abc"
    elif case == "overlap":
        raw["source"]["unigram_files"] = dict(raw["source"]["passage_files"])
    elif case == "length_over_min":
        raw["studies"][0]["passages"][400] = 1
        raw["total_passages"] += 1
    elif case == "total_mismatch":
        raw["total_passages"] += 1
    elif case == "duplicate_study":
        raw["studies"].append(copy.deepcopy(raw["studies"][-1]))
        raw["total_passages"] += 8040
    elif case == "missing_key":
        del raw["min_tokens"]
    return raw


@pytest.mark.parametrize(
    "case",
    [
        "short_revision",
        "tokenizer_branch",
        "bad_sha",
        "overlap",
        "length_over_min",
        "total_mismatch",
        "duplicate_study",
        "missing_key",
    ],
)
def test_parse_null_corpus_invalid_raises(case: str) -> None:
    with pytest.raises(ConfigError):
        dio.parse_null_corpus(_mutate(_raw_config(), case))


def test_assign_passages_disjoint_deterministic_and_seeded() -> None:
    counts = [3, 5, 2]
    a = dio.assign_passages(20, counts, seed=7)
    assert [len(x) for x in a] == counts
    flat = np.concatenate(a)
    assert len(set(flat.tolist())) == 10 and flat.max() < 20
    b = dio.assign_passages(20, counts, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    c = dio.assign_passages(20, counts, seed=8)
    assert not np.array_equal(np.concatenate(c), flat)


def test_assign_passages_exact_capacity_uses_every_document() -> None:
    blocks = dio.assign_passages(6, [2, 4], seed=0)
    assert sorted(np.concatenate(blocks).tolist()) == list(range(6))


def test_assign_passages_too_few_documents_raises() -> None:
    with pytest.raises(ConfigError, match="need 11"):
        dio.assign_passages(10, [5, 6], seed=0)


def test_scan_eligible_drops_short_docs_and_keeps_prefix(
    tmp_path: Path,
) -> None:
    lengths0 = [3, 8, 6, 5, 12, 0, 7]
    lengths1 = [9, 2, 6]
    rows0 = _shard(tmp_path / "s0.json.gz", lengths0, seed=0)
    rows1 = _shard(tmp_path / "s1.json.gz", lengths1, seed=1)
    docs = dio.scan_eligible(
        {
            "s0.json.gz": tmp_path / "s0.json.gz",
            "s1.json.gz": tmp_path / "s1.json.gz",
        },
        _tokenizer(),
        min_tokens=6,
        keep=4,
    )
    assert docs.scanned == {"s0.json.gz": 7, "s1.json.gz": 3}
    assert docs.eligible == {"s0.json.gz": 4, "s1.json.gz": 2}
    assert docs.files == ("s0.json.gz",) * 4 + ("s1.json.gz",) * 2
    assert docs.line_index.tolist() == [1, 2, 4, 6, 0, 2]
    expected_rows = [rows0[i] for i in (1, 2, 4, 6)] + [rows1[0], rows1[2]]
    assert docs.urls == tuple(r["url"] for r in expected_rows)
    assert docs.token_ids.dtype == np.int32
    assert docs.token_ids.tolist() == [
        _ids(r["text"])[:4] for r in expected_rows
    ]


def test_scan_eligible_batches_across_tokenize_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dio, "TOKENIZE_BATCH", 2)
    _shard(tmp_path / "s.json.gz", [6, 1, 6, 6, 1], seed=3)
    docs = dio.scan_eligible(
        {"s.json.gz": tmp_path / "s.json.gz"}, _tokenizer(), 6, 6
    )
    assert docs.line_index.tolist() == [0, 2, 3]


def test_scan_eligible_keep_above_min_tokens_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        dio.scan_eligible({}, _tokenizer(), min_tokens=5, keep=6)


def test_iter_documents_missing_field_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(json.dumps({"text": "w1"}) + "\n")
    with pytest.raises(dio.ArtifactMismatchError, match="url"):
        list(dio.iter_documents(path))


def _docs(n: int, keep: int) -> dio.EligibleDocs:
    tokens = np.arange(n * keep, dtype=np.int32).reshape(n, keep)
    return dio.EligibleDocs(
        files=tuple(f"f{i % 2}" for i in range(n)),
        line_index=np.arange(n, dtype=np.int64) * 10,
        urls=tuple(f"u{i}" for i in range(n)),
        token_ids=tokens,
        scanned={"f0": n},
        eligible={"f0": n},
    )


def test_select_passages_cuts_first_l_tokens_of_assigned_docs() -> None:
    docs = _docs(12, keep=6)
    groups = [
        dio.PassageGroup("A", 2, 3),
        dio.PassageGroup("A", 6, 2),
        dio.PassageGroup("B", 4, 4),
    ]
    sets = dio.select_passages(docs, groups, seed=5)
    blocks = dio.assign_passages(12, [3, 2, 4], seed=5)
    for s, g, idx in zip(sets, groups, blocks, strict=True):
        assert (s.study, s.length) == (g.study, g.length)
        assert s.token_ids.shape == (g.count, g.length)
        np.testing.assert_array_equal(
            s.token_ids, docs.token_ids[idx, : g.length]
        )
        assert s.urls == tuple(f"u{i}" for i in idx)
        assert s.line_index.tolist() == (idx * 10).tolist()
    used = [u for s in sets for u in s.urls]
    assert len(used) == len(set(used)) == 9


def test_select_passages_length_above_kept_tokens_raises() -> None:
    with pytest.raises(ConfigError):
        dio.select_passages(_docs(4, 3), [dio.PassageGroup("A", 4, 1)], 0)


def test_passage_table_roundtrip_and_sha_check(tmp_path: Path) -> None:
    sets = dio.select_passages(
        _docs(10, 5),
        [dio.PassageGroup("N1", 3, 4), dio.PassageGroup("N1", 5, 2)],
        seed=1,
    )
    path = dio.write_passage_table(tmp_path / "t.parquet", sets)
    back = dio.read_passage_table(path, sha256_file(path))
    assert [(s.study, s.length) for s in back] == [("N1", 3), ("N1", 5)]
    for a, b in zip(sets, back, strict=True):
        assert (a.files, a.urls) == (b.files, b.urls)
        assert b.token_ids.dtype == np.int32
        np.testing.assert_array_equal(a.token_ids, b.token_ids)
        np.testing.assert_array_equal(a.line_index, b.line_index)
    with pytest.raises(dio.ArtifactMismatchError):
        dio.read_passage_table(path, "0" * 64)


def test_read_passage_table_split_group_raises(tmp_path: Path) -> None:
    docs = _docs(6, 2)
    g = [dio.PassageGroup("A", 2, 2)]
    a = dio.select_passages(docs, g, seed=0)[0]
    b = dio.select_passages(docs, [dio.PassageGroup("B", 2, 1)], seed=1)[0]
    path = dio.write_passage_table(tmp_path / "t.parquet", [a, b, a])
    with pytest.raises(dio.ArtifactMismatchError, match="split"):
        dio.read_passage_table(path, None)


def test_count_unigrams_sorted_and_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "u.json.gz"
    with gzip.open(path, "wt") as fh:
        for text in ("b a  a\nc", "a b"):
            fh.write(json.dumps({"text": text, "url": "u"}) + "\n")
    uni = dio.count_unigrams([path])
    assert uni.words == ("a", "b", "c")
    assert uni.counts.tolist() == [3, 2, 1]
    out = dio.write_unigram_table(tmp_path / "u.parquet", uni)
    back = dio.read_unigram_table(out, sha256_file(out))
    assert back.words == uni.words
    assert back.counts.tolist() == [3, 2, 1]


def test_place_outputs_light_heavy_and_no_local(tmp_path: Path) -> None:
    def staged(name: str) -> list[Path]:
        p = tmp_path / "stage" / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x" * 10)
        return [p]

    light, heavy = tmp_path / "light", tmp_path / "heavy"
    out = dio.place_outputs(staged("a"), light, heavy, limit_bytes=11)
    assert out == [light / "a"] and out[0].read_bytes() == b"x" * 10
    out = dio.place_outputs(staged("b"), light, heavy, limit_bytes=10)
    assert out == [heavy / "b"]
    with pytest.raises(ConfigError):
        dio.place_outputs(staged("c"), light, None, limit_bytes=10)


def _fake_hub(
    monkeypatch: pytest.MonkeyPatch, shard_dir: Path, tok_dir: Path
) -> list[str]:
    calls: list[str] = []

    def hub_download(
        repo_id: str, filename: str, repo_type: str, revision: str
    ) -> str:
        assert (repo_type, revision) == ("dataset", DS_REV)
        calls.append(filename)
        return str(shard_dir / Path(filename).name)

    def snap_download(
        repo_id: str, revision: str, allow_patterns: list[str]
    ) -> str:
        assert revision == TOK_REV and "tokenizer*" in allow_patterns
        return str(tok_dir)

    monkeypatch.setattr(dio, "hf_hub_download", hub_download)
    monkeypatch.setattr(dio, "snapshot_download", snap_download)
    return calls


def _source(files: dict[str, str]) -> dio.ShardSource:
    return dio.ShardSource("fake/c4", DS_REV, "realnewslike", files, {})


def test_download_shards_verifies_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shard(tmp_path / "s0.json.gz", [3], seed=0)
    calls = _fake_hub(monkeypatch, tmp_path, tmp_path)
    good = {"s0.json.gz": sha256_file(tmp_path / "s0.json.gz")}
    got = dio.download_shards(_source(good), good)
    assert got == {"s0.json.gz": tmp_path / "s0.json.gz"}
    assert calls == ["realnewslike/s0.json.gz"]
    with pytest.raises(dio.ArtifactMismatchError, match="pinned"):
        dio.download_shards(_source(good), {"s0.json.gz": "f" * 64})


def _saved_tokenizer(root: Path) -> tuple[Path, dio.TokenizerPin]:
    tok_dir = root / TOK_REV
    tok = _tokenizer()
    tok.save_pretrained(tok_dir)
    pin = dio.TokenizerPin(
        "fake/tok", TOK_REV, len(tok), sha256_file(tok_dir / "tokenizer.json")
    )
    return tok_dir, pin


def test_load_tokenizer_checks_revision_hash_and_vocab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_dir, pin = _saved_tokenizer(tmp_path)
    _fake_hub(monkeypatch, tmp_path, tok_dir)
    tok, hashes = dio.load_tokenizer(pin)
    assert len(tok) == N_WORDS + 1
    assert tok("w3 w0", add_special_tokens=False)["input_ids"] == [4, 1]
    assert hashes["tokenizer.json"] == pin.tokenizer_json_sha256
    for bad in (
        dataclasses.replace(pin, vocab_size=151665),
        dataclasses.replace(pin, tokenizer_json_sha256="0" * 64),
    ):
        with pytest.raises(dio.ArtifactMismatchError):
            dio.load_tokenizer(bad)


def test_load_tokenizer_wrong_snapshot_revision_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_dir, pin = _saved_tokenizer(tmp_path)
    other = tmp_path / ("c" * 40)
    tok_dir.rename(other)
    _fake_hub(monkeypatch, tmp_path, other)
    with pytest.raises(dio.ArtifactMismatchError, match="revision"):
        dio.load_tokenizer(pin)


def test_save_load_npy_memmap_roundtrip(tmp_path: Path) -> None:
    arr = np.arange(12, dtype=np.float64).reshape(4, 3)
    sha = dio.save_npy(tmp_path / "p.npy", arr)
    assert sha == sha256_file(tmp_path / "p.npy")
    got = dio.load_npy(tmp_path / "p.npy", sha)
    assert isinstance(got, np.memmap) and not got.flags.writeable
    np.testing.assert_array_equal(got, arr)
    eager = dio.load_npy(tmp_path / "p.npy", sha, mmap=False)
    assert not isinstance(eager, np.memmap)
    with pytest.raises(dio.ArtifactMismatchError):
        dio.load_npy(tmp_path / "p.npy", "0" * 64)


def test_load_bank_verifies_hashes_and_lengths(tmp_path: Path) -> None:
    probs = np.full((5, 4), 0.25, dtype=np.float32)
    entropy = np.log(np.full(5, 4.0))
    files = {
        "probs": (
            tmp_path / "probs.npy",
            dio.save_npy(tmp_path / "probs.npy", probs),
        ),
        "H": (tmp_path / "H.npy", dio.save_npy(tmp_path / "H.npy", entropy)),
    }
    bank = dio.load_bank(files)
    np.testing.assert_array_equal(bank["probs"], probs)
    np.testing.assert_allclose(bank["H"], np.log(4.0))
    short = dio.save_npy(tmp_path / "short.npy", entropy[:3])
    with pytest.raises(dio.ArtifactMismatchError, match="length"):
        dio.load_bank({**files, "short": (tmp_path / "short.npy", short)})
    with pytest.raises(dio.ArtifactMismatchError):
        dio.load_bank({"probs": (files["probs"][0], files["H"][1])})


def test_load_npz_roundtrip_and_sha_check(tmp_path: Path) -> None:
    path = tmp_path / "b.npz"
    np.savez(path, ids=np.arange(3, dtype=np.uint32), tail=np.zeros(3))
    got = dio.load_npz(path, sha256_file(path))
    assert sorted(got) == ["ids", "tail"]
    assert got["ids"].tolist() == [0, 1, 2]
    with pytest.raises(dio.ArtifactMismatchError):
        dio.load_npz(path, "0" * 64)


def _fake_corpus(tmp_path: Path) -> tuple[Path, Path]:
    shard_dir = tmp_path / "hub"
    _shard(shard_dir / "s0.json.gz", [7, 2, 9, 6, 6, 3, 8, 10], seed=0)
    _shard(shard_dir / "s1.json.gz", [6, 6, 1, 12, 7, 6], seed=1)
    _shard(shard_dir / "s2.json.gz", [4, 5], seed=2)
    tok_dir, pin = _saved_tokenizer(tmp_path / "tok")
    sha = {
        f: sha256_file(shard_dir / f)
        for f in ("s0.json.gz", "s1.json.gz", "s2.json.gz")
    }
    raw = {
        "version": 1,
        "source": {
            "repo_id": "fake/c4",
            "revision": DS_REV,
            "subdir": "realnewslike",
            "passage_files": {
                "s0.json.gz": sha["s0.json.gz"],
                "s1.json.gz": sha["s1.json.gz"],
            },
            "unigram_files": {"s2.json.gz": sha["s2.json.gz"]},
        },
        "tokenizer": {
            "repo_id": pin.repo_id,
            "revision": pin.revision,
            "vocab_size": pin.vocab_size,
            "tokenizer_json_sha256": pin.tokenizer_json_sha256,
        },
        "min_tokens": 6,
        "total_passages": 10,
        "studies": [
            {"name": "N1", "passages": {5: 2, 3: 3}},
            {"name": "E24", "passages": {4: 5}},
        ],
    }
    cfg_path = tmp_path / "null_corpus.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return cfg_path, tok_dir


def _cell(tmp_path: Path, corpus: Path, seed: int) -> CellConfig:
    return CellConfig(
        run_set_id="20261006_ppw-nullprep_smoke1",
        project="senior-design-ai-safety",
        stage="prep",
        cell_id="seed-0",
        code_sha="abc",
        params={"corpus_config": str(corpus), "seed": seed},
        paths=Paths(tmp_path / "cell", None),
    )


def test_nullprep_run_writes_disjoint_tables_and_gates_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus, tok_dir = _fake_corpus(tmp_path)
    _fake_hub(monkeypatch, tmp_path / "hub", tok_dir)
    cfg = _cell(tmp_path, corpus, seed=0)
    nullprep.run(cfg)
    cell = cfg.paths.cell_nfs
    assert cell_is_done(cell)
    man = json.loads((cell / "manifest.json").read_text())
    assert man["run_identity"] == {
        "corpus_config_sha256": sha256_file(corpus),
        "seed": 0,
    }
    assert set(man["inputs"]["dataset"]["files"]) == {
        "realnewslike/s0.json.gz",
        "realnewslike/s1.json.gz",
        "realnewslike/s2.json.gz",
    }
    outs = {Path(o["path"]).name: o["sha256"] for o in man["outputs"]}
    assert set(outs) == {
        "null_passages_N1.parquet",
        "null_passages_E24.parquet",
        "unigram_words.parquet",
        "metrics.json",
    }
    results = cell / "results"
    n1 = dio.read_passage_table(
        results / "null_passages_N1.parquet", outs["null_passages_N1.parquet"]
    )
    e24 = dio.read_passage_table(
        results / "null_passages_E24.parquet", outs["null_passages_E24.parquet"]
    )
    assert [(s.study, s.length, len(s.files)) for s in n1 + e24] == [
        ("N1", 3, 3),
        ("N1", 5, 2),
        ("E24", 4, 5),
    ]
    keys = [
        (f, i)
        for s in n1 + e24
        for f, i in zip(s.files, s.line_index, strict=True)
    ]
    assert len(set(keys)) == 10
    src = {
        name: [row for _, row in _rows(tmp_path / "hub" / name)]
        for name in ("s0.json.gz", "s1.json.gz")
    }
    for s in n1 + e24:
        for f, i, url, ids in zip(
            s.files, s.line_index, s.urls, s.token_ids, strict=True
        ):
            url_, text = src[f][i]
            assert url == url_ and len(_ids(text)) >= 6
            assert ids.tolist() == _ids(text)[: s.length]
    metrics = json.loads((cell / "metrics.json").read_text())
    assert metrics["eligible"] == {"s0.json.gz": 6, "s1.json.gz": 5}
    assert metrics["passages_total"] == 10
    assert metrics["eligible_unassigned"] == 1
    uni = dio.read_unigram_table(
        results / "unigram_words.parquet", outs["unigram_words.parquet"]
    )
    assert int(uni.counts.sum()) == 9
    assert not [p for p in cell.iterdir() if p.name.startswith(".staging")]

    def no_network(**_: object) -> str:
        raise AssertionError("done cell must not download")

    monkeypatch.setattr(dio, "hf_hub_download", no_network)
    nullprep.run(cfg)
    with pytest.raises(IdentityDriftError):
        nullprep.run(_cell(tmp_path, corpus, seed=1))


def test_nullprep_run_is_deterministic_per_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus, tok_dir = _fake_corpus(tmp_path)
    _fake_hub(monkeypatch, tmp_path / "hub", tok_dir)
    hashes = []
    for k in range(2):
        cfg = _cell(tmp_path / f"r{k}", corpus, seed=3)
        nullprep.run(cfg)
        hashes.append(
            sha256_file(
                cfg.paths.cell_nfs / "results" / "null_passages_E24.parquet"
            )
        )
    assert hashes[0] == hashes[1]


def test_nullprep_too_few_eligible_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus, tok_dir = _fake_corpus(tmp_path)
    raw = yaml.safe_load(corpus.read_text())
    raw["studies"][1]["passages"] = {4: 7}
    raw["total_passages"] = 12
    corpus.write_text(yaml.safe_dump(raw, sort_keys=False))
    _fake_hub(monkeypatch, tmp_path / "hub", tok_dir)
    with pytest.raises(ConfigError, match="eligible"):
        nullprep.run(_cell(tmp_path, corpus, seed=0))


def test_nullprep_script_help() -> None:
    env = {"PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PATH": "/usr/bin:/bin"}
    r = subprocess.run(
        [sys.executable, "-m", "scripts.ppw_nullprep", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr


def test_nullprep_script_missing_param_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell = tmp_path / "cell.yaml"
    cell.write_text(
        yaml.safe_dump(
            {
                "run_set_id": "20261006_x",
                "project": "p",
                "stage": "prep",
                "cell_id": "c",
                "params": {"seed": 0},
            }
        )
    )
    monkeypatch.delenv("LAB_CELL_DIR_NFS", raising=False)
    monkeypatch.setattr(sys, "argv", ["ppw_nullprep", "--cell", str(cell)])
    assert nullprep_cli.main() == 2


@pytest.mark.slow
def test_nullprep_real_corpus_smoke(tmp_path: Path) -> None:
    """Real pinned shards + Qwen2.5 tokenizer (Hub or HF cache; minutes)."""
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        pytest.skip("needs the Hub or a warm HF cache")
    cfg = CellConfig(
        run_set_id="20261006_ppw-nullprep_smoke1",
        project="senior-design-ai-safety",
        stage="prep",
        cell_id="seed-0",
        code_sha="",
        params={"corpus_config": "configs/ppw/null_corpus.yaml", "seed": 0},
        paths=Paths(tmp_path / "nfs", tmp_path / "local"),
    )
    nullprep.run(cfg)
    metrics = json.loads((cfg.paths.cell_nfs / "metrics.json").read_text())
    assert metrics["passages_total"] == 97060
    assert metrics["eligible_unassigned"] >= 0
    assert cell_is_done(cfg.paths.cell_nfs)
