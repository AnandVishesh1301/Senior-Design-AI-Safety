"""PPW data IO: pinned C4 null passages, word unigrams, verified array banks.

Null corpus (workspace notes `20261006_ppw_experiments.md` §3.2, E15, E24;
all choices [novel]): pinned `allenai/c4` realnewslike shards are downloaded
into the HF cache and checked against the sha256 pinned in
`configs/ppw/null_corpus.yaml`. Documents are streamed in file order and
tokenized with the verifier tokenizer (`add_special_tokens=False`);
documents shorter than `min_tokens` are dropped; the eligible documents are
split into disjoint (study, L) groups by one seeded permutation, and each
passage is the first L tokens of one document. Held-out shards give the
unigram distribution for real word-level edits (`text.split()` words).

Banks (top-k distributions from the recording stage) are plain `.npy`
arrays memory-mapped after a sha256 check.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download, snapshot_download
from loguru import logger
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.utils.run_io import sha256_file

LIGHT_MAX_BYTES = 50 * 10**6  # light-tree budget per cell (DATA_LAYOUT)
TOKENIZE_BATCH = 1024
TOKENIZER_FILES = (
    "tokenizer*",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "config.json",
)
PASSAGE_SCHEMA = pa.schema(
    [
        ("study", pa.string()),
        ("file", pa.string()),
        ("line_index", pa.int64()),
        ("url", pa.string()),
        ("L", pa.int32()),
        ("token_ids", pa.list_(pa.int32())),
    ]
)
UNIGRAM_SCHEMA = pa.schema([("word", pa.string()), ("count", pa.int64())])
_SHA1_HEX = re.compile(r"[0-9a-f]{40}")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class ArtifactMismatchError(ConfigError):
    """A loaded artifact disagrees with its pin (sha256, revision, vocab)."""


@dataclass(frozen=True)
class ShardSource:
    """Pinned dataset files.

    Attributes:
        repo_id: Hub dataset id.
        revision: Full commit SHA.
        subdir: Folder of the files inside the repo.
        passage_files: File name -> sha256, the passage pool.
        unigram_files: File name -> sha256, held out for word unigrams.
    """

    repo_id: str
    revision: str
    subdir: str
    passage_files: Mapping[str, str]
    unigram_files: Mapping[str, str]


@dataclass(frozen=True)
class TokenizerPin:
    """Pinned verifier tokenizer.

    Attributes:
        repo_id: Hub model id.
        revision: Full commit SHA.
        vocab_size: Expected `len(tokenizer)` (real ids, no padded rows).
        tokenizer_json_sha256: sha256 of `tokenizer.json` at the revision.
    """

    repo_id: str
    revision: str
    vocab_size: int
    tokenizer_json_sha256: str


@dataclass(frozen=True)
class PassageGroup:
    """`count` passages of `length` tokens for one study."""

    study: str
    length: int
    count: int


@dataclass(frozen=True)
class NullCorpusConfig:
    """Parsed `configs/ppw/null_corpus.yaml`.

    Attributes:
        source: Pinned shard files.
        tokenizer: Pinned verifier tokenizer.
        min_tokens: Documents with fewer tokens are dropped.
        groups: (study, L, count) in assignment order.
    """

    source: ShardSource
    tokenizer: TokenizerPin
    min_tokens: int
    groups: tuple[PassageGroup, ...]

    @property
    def studies(self) -> tuple[str, ...]:
        """Study names in assignment order."""
        return tuple(dict.fromkeys(g.study for g in self.groups))

    @property
    def max_length(self) -> int:
        """Longest passage length over all groups."""
        return max(g.length for g in self.groups)


@dataclass(frozen=True, eq=False)
class EligibleDocs:
    """Documents with at least `min_tokens` tokens, in file order.

    Attributes:
        files: Shard file name per document.
        line_index: 0-based line of the document in its file, int64 [n].
        urls: Source URL per document.
        token_ids: First `keep` token ids per document, int32 [n, keep].
        scanned: File name -> documents read.
        eligible: File name -> documents kept.
    """

    files: tuple[str, ...]
    line_index: np.ndarray
    urls: tuple[str, ...]
    token_ids: np.ndarray
    scanned: Mapping[str, int]
    eligible: Mapping[str, int]


@dataclass(frozen=True, eq=False)
class PassageSet:
    """Passages of one (study, L) group; row i is trial i of the group.

    Attributes:
        study: Study name.
        length: Tokens per passage (L).
        files: Shard file name per passage.
        line_index: Line of the source document, int64 [n].
        urls: Source URL per passage.
        token_ids: First L verifier-tokenizer ids, int32 [n, L].
    """

    study: str
    length: int
    files: tuple[str, ...]
    line_index: np.ndarray
    urls: tuple[str, ...]
    token_ids: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.files)
        if self.token_ids.shape != (n, self.length) or not (
            len(self.urls) == len(self.line_index) == n
        ):
            raise ValueError(
                f"{self.study}/L={self.length}: inconsistent shapes "
                f"{self.token_ids.shape}, {len(self.urls)} urls, {n} files"
            )


@dataclass(frozen=True, eq=False)
class UnigramCounts:
    """Whitespace-word counts, sorted by count desc then word."""

    words: tuple[str, ...]
    counts: np.ndarray


def _pinned_sha(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _SHA1_HEX.fullmatch(value):
        raise ConfigError(f"{what} must be a full 40-hex commit, got {value!r}")
    return value


def _file_pins(raw: Any, what: str) -> dict[str, str]:
    if not isinstance(raw, Mapping) or not raw:
        raise ConfigError(f"{what} must be a non-empty name -> sha256 map")
    for name, sha in raw.items():
        if not isinstance(sha, str) or not _SHA256_HEX.fullmatch(sha):
            raise ConfigError(f"{what}[{name}]: bad sha256 {sha!r}")
    return dict(raw)


def parse_null_corpus(raw: Mapping[str, Any]) -> NullCorpusConfig:
    """Validate a null-corpus config mapping.

    Args:
        raw: The YAML document as a mapping.

    Returns:
        The frozen config; groups in assignment order (studies as listed,
        lengths ascending).

    Raises:
        ConfigError: Unpinned revision, bad sha256, overlapping file sets,
            duplicate study, a length above `min_tokens`, or a
            `total_passages` that does not match the groups.
    """
    try:
        src, tok = raw["source"], raw["tokenizer"]
        source = ShardSource(
            repo_id=src["repo_id"],
            revision=_pinned_sha(src["revision"], "source.revision"),
            subdir=src["subdir"],
            passage_files=_file_pins(src["passage_files"], "passage_files"),
            unigram_files=_file_pins(src["unigram_files"], "unigram_files"),
        )
        pin = TokenizerPin(
            repo_id=tok["repo_id"],
            revision=_pinned_sha(tok["revision"], "tokenizer.revision"),
            vocab_size=int(tok["vocab_size"]),
            tokenizer_json_sha256=tok["tokenizer_json_sha256"],
        )
        min_tokens = int(raw["min_tokens"])
        studies = raw["studies"]
        groups = tuple(
            PassageGroup(s["name"], int(length), int(count))
            for s in studies
            for length, count in sorted(s["passages"].items())
        )
        total = int(raw["total_passages"])
    except (KeyError, TypeError, AttributeError) as err:
        raise ConfigError(f"null-corpus config: bad or missing {err}") from err
    if not _SHA256_HEX.fullmatch(pin.tokenizer_json_sha256):
        raise ConfigError("tokenizer.tokenizer_json_sha256 must be 64-hex")
    overlap = set(source.passage_files) & set(source.unigram_files)
    if overlap:
        raise ConfigError(f"files both passage and unigram source: {overlap}")
    names = [s["name"] for s in studies]
    if len(set(names)) != len(names):
        raise ConfigError(f"duplicate study names: {names}")
    bad = [g for g in groups if not 0 < g.length <= min_tokens or g.count < 1]
    if bad:
        raise ConfigError(f"need 0 < L <= min_tokens and count >= 1: {bad}")
    if sum(g.count for g in groups) != total:
        raise ConfigError(
            f"total_passages {total} != sum of groups "
            f"{sum(g.count for g in groups)}"
        )
    return NullCorpusConfig(source, pin, min_tokens, groups)


def load_null_corpus_config(path: Path) -> tuple[NullCorpusConfig, str]:
    """Read and validate a null-corpus YAML file.

    Returns:
        The parsed config and the sha256 of the file bytes.
    """
    cfg = parse_null_corpus(yaml.safe_load(path.read_bytes()))
    return cfg, sha256_file(path)


def assign_passages(
    n_eligible: int, counts: Sequence[int], seed: int
) -> list[np.ndarray]:
    """Split eligible documents into disjoint groups by a seeded permutation.

    Args:
        n_eligible: Number of eligible documents.
        counts: Passages per group, in assignment order.
        seed: Seed of `numpy.random.Generator(PCG64(seed))`.

    Returns:
        One int64 index array per group: consecutive blocks of the
        permutation, so groups are disjoint and in permutation order.

    Raises:
        ConfigError: Fewer eligible documents than requested passages.
    """
    need = sum(counts)
    if need > n_eligible:
        raise ConfigError(
            f"need {need} passages but only {n_eligible} eligible documents"
        )
    perm = np.random.Generator(np.random.PCG64(seed)).permutation(n_eligible)
    bounds = np.cumsum([0, *counts])
    return [perm[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def select_passages(
    docs: EligibleDocs, groups: Sequence[PassageGroup], seed: int
) -> list[PassageSet]:
    """Cut the first L tokens of each assigned document, per group."""
    if docs.token_ids.shape[1] < max(g.length for g in groups):
        raise ConfigError("kept tokens per document shorter than max L")
    blocks = assign_passages(len(docs.files), [g.count for g in groups], seed)
    return [
        PassageSet(
            study=g.study,
            length=g.length,
            files=tuple(docs.files[i] for i in idx),
            line_index=docs.line_index[idx],
            urls=tuple(docs.urls[i] for i in idx),
            token_ids=np.ascontiguousarray(docs.token_ids[idx, : g.length]),
        )
        for g, idx in zip(groups, blocks, strict=True)
    ]


def verify_sha256(path: Path, expected: str) -> None:
    """Raise ArtifactMismatchError unless the file hashes to `expected`."""
    got = sha256_file(path)
    if got != expected:
        raise ArtifactMismatchError(
            f"{path}: sha256 {got} != pinned {expected}"
        )


def download_shards(
    source: ShardSource, files: Mapping[str, str]
) -> dict[str, Path]:
    """Download pinned dataset files into the HF cache and verify sha256.

    Args:
        source: Repo, revision and subdir.
        files: File name -> pinned sha256.

    Returns:
        File name -> local cache path, in the order given.

    Raises:
        ArtifactMismatchError: A downloaded file's sha256 differs.
    """
    out = {}
    for name, sha in files.items():
        path = Path(
            hf_hub_download(
                repo_id=source.repo_id,
                filename=f"{source.subdir}/{name}",
                repo_type="dataset",
                revision=source.revision,
            )
        )
        verify_sha256(path, sha)
        out[name] = path
    return out


def load_tokenizer(
    pin: TokenizerPin,
) -> tuple[PreTrainedTokenizerBase, dict[str, str]]:
    """Load the pinned tokenizer and check it against the pin.

    Returns:
        The tokenizer and the sha256 of every file in its snapshot.

    Raises:
        ArtifactMismatchError: Snapshot is not the pinned revision,
            `tokenizer.json` differs, `len(tokenizer)` differs from
            `vocab_size`, or truncation is not right-sided.
    """
    snap = Path(
        snapshot_download(
            pin.repo_id,
            revision=pin.revision,
            allow_patterns=list(TOKENIZER_FILES),
        )
    )
    if snap.name != pin.revision:
        raise ArtifactMismatchError(f"{snap} is not revision {pin.revision}")
    verify_sha256(snap / "tokenizer.json", pin.tokenizer_json_sha256)
    tok = AutoTokenizer.from_pretrained(snap)
    if len(tok) != pin.vocab_size:
        raise ArtifactMismatchError(
            f"{pin.repo_id}@{pin.revision}: len(tokenizer) {len(tok)} "
            f"!= vocab_size {pin.vocab_size}"
        )
    if tok.truncation_side != "right":
        raise ArtifactMismatchError("tokenizer must truncate on the right")
    hashes = {p.name: sha256_file(p) for p in sorted(snap.iterdir())}
    return tok, hashes


def iter_documents(path: Path) -> Iterator[tuple[int, str, str]]:
    """Yield `(line_index, url, text)` from a C4 `.json.gz` file.

    Raises:
        ArtifactMismatchError: A line lacks `url` or `text`.
    """
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            row = json.loads(line)
            try:
                doc = (i, row["url"], row["text"])
            except KeyError as err:
                raise ArtifactMismatchError(
                    f"{path}:{i} missing {err}"
                ) from err
            yield doc


def scan_eligible(
    paths: Mapping[str, Path],
    tok: PreTrainedTokenizerBase,
    min_tokens: int,
    keep: int,
) -> EligibleDocs:
    """Tokenize documents and keep those with at least `min_tokens` tokens.

    Tokenizes with `add_special_tokens=False` and right truncation at
    `min_tokens` (a prefix of the full tokenization), so a document is
    eligible iff its truncated length equals `min_tokens`.

    Args:
        paths: File name -> local `.json.gz`, scanned in this order.
        tok: Verifier tokenizer.
        min_tokens: Eligibility threshold.
        keep: Leading tokens stored per eligible document (<= min_tokens).
    """
    if not 0 < keep <= min_tokens:
        raise ConfigError(f"need 0 < keep ({keep}) <= min_tokens")
    files: list[str] = []
    lines: list[int] = []
    urls: list[str] = []
    ids: list[np.ndarray] = []
    scanned: dict[str, int] = {}
    eligible: dict[str, int] = {}

    def flush(name: str, batch: list[tuple[int, str, str]]) -> None:
        enc = tok(
            [text for _, _, text in batch],
            add_special_tokens=False,
            truncation=True,
            max_length=min_tokens,
        )["input_ids"]
        for (i, url, _), row in zip(batch, enc, strict=True):
            if len(row) == min_tokens:
                files.append(name)
                lines.append(i)
                urls.append(url)
                ids.append(np.asarray(row[:keep], dtype=np.int32))
        batch.clear()

    for name, path in paths.items():
        before = len(files)
        batch: list[tuple[int, str, str]] = []
        n = 0
        for doc in iter_documents(path):
            batch.append(doc)
            n += 1
            if len(batch) == TOKENIZE_BATCH:
                flush(name, batch)
        if batch:
            flush(name, batch)
        scanned[name], eligible[name] = n, len(files) - before
        logger.info("{}: {} of {} documents eligible", name, eligible[name], n)
    return EligibleDocs(
        files=tuple(files),
        line_index=np.asarray(lines, dtype=np.int64),
        urls=tuple(urls),
        token_ids=(
            np.stack(ids) if ids else np.empty((0, keep), dtype=np.int32)
        ),
        scanned=scanned,
        eligible=eligible,
    )


def count_unigrams(paths: Iterable[Path]) -> UnigramCounts:
    """Count `text.split()` words over every document of the files."""
    counter: Counter[str] = Counter()
    for path in paths:
        for _, _, text in iter_documents(path):
            counter.update(text.split())
    items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    return UnigramCounts(
        words=tuple(w for w, _ in items),
        counts=np.asarray([c for _, c in items], dtype=np.int64),
    )


def _atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    """Write via `write(tmp)` in the target dir, then fsync + os.replace.

    The temp name keeps the target suffix (`np.save` appends `.npy`
    otherwise).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.stem}.", suffix=f".tmp{path.suffix}"
    )
    os.close(fd)
    try:
        write(Path(tmp))
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_passage_table(path: Path, sets: Sequence[PassageSet]) -> Path:
    """Write passage groups as one parquet table (rows in group order)."""
    cols: dict[str, list[Any]] = {name: [] for name in PASSAGE_SCHEMA.names}
    for s in sets:
        n = len(s.files)
        cols["study"] += [s.study] * n
        cols["file"] += list(s.files)
        cols["line_index"] += s.line_index.tolist()
        cols["url"] += list(s.urls)
        cols["L"] += [s.length] * n
        cols["token_ids"] += list(s.token_ids)
    table = pa.Table.from_pydict(cols, schema=PASSAGE_SCHEMA)
    _atomic_write(
        path, lambda tmp: pq.write_table(table, tmp, compression="zstd")
    )
    return path


def read_passage_table(path: Path, sha256: str | None) -> list[PassageSet]:
    """Read a passage table back into one PassageSet per (study, L) run.

    Args:
        path: Parquet file from `write_passage_table`.
        sha256: Expected file hash (from the producing manifest), or None
            to skip the check.

    Raises:
        ArtifactMismatchError: Hash differs, a (study, L) group appears in
            two separate runs, or a row's token count differs from L.
    """
    if sha256 is not None:
        verify_sha256(path, sha256)
    table = pq.read_table(path, schema=PASSAGE_SCHEMA)
    study = table.column("study").to_pylist()
    length = table.column("L").to_numpy()
    tokens = table.column("token_ids").combine_chunks()
    sizes = np.diff(tokens.offsets.to_numpy())
    if np.any(sizes != length):
        raise ArtifactMismatchError(f"{path}: token count != L in some rows")
    flat = tokens.flatten().to_numpy(zero_copy_only=False)
    starts = tokens.offsets.to_numpy()[:-1]
    files = table.column("file").to_pylist()
    urls = table.column("url").to_pylist()
    lines = table.column("line_index").to_numpy()
    out: list[PassageSet] = []
    a = 0
    for b in range(1, len(study) + 1):
        if b < len(study) and (study[b], length[b]) == (study[a], length[a]):
            continue
        key = (study[a], int(length[a]))
        if any((s.study, s.length) == key for s in out):
            raise ArtifactMismatchError(f"{path}: group {key} is split")
        L = key[1]
        out.append(
            PassageSet(
                study=key[0],
                length=L,
                files=tuple(files[a:b]),
                line_index=lines[a:b].copy(),
                urls=tuple(urls[a:b]),
                token_ids=flat[starts[a] : starts[a] + (b - a) * L]
                .reshape(b - a, L)
                .astype(np.int32),
            )
        )
        a = b
    return out


def write_unigram_table(path: Path, unigrams: UnigramCounts) -> Path:
    """Write word counts as parquet."""
    table = pa.Table.from_pydict(
        {"word": list(unigrams.words), "count": unigrams.counts},
        schema=UNIGRAM_SCHEMA,
    )
    _atomic_write(
        path, lambda tmp: pq.write_table(table, tmp, compression="zstd")
    )
    return path


def read_unigram_table(path: Path, sha256: str | None) -> UnigramCounts:
    """Read word counts (optionally verifying the file hash)."""
    if sha256 is not None:
        verify_sha256(path, sha256)
    table = pq.read_table(path, schema=UNIGRAM_SCHEMA)
    return UnigramCounts(
        words=tuple(table.column("word").to_pylist()),
        counts=table.column("count").to_numpy(),
    )


def place_outputs(
    staged: Sequence[Path],
    light_dir: Path,
    heavy_dir: Path | None,
    limit_bytes: int = LIGHT_MAX_BYTES,
) -> list[Path]:
    """Move staged files to the light dir if they fit the budget, else heavy.

    Raises:
        ConfigError: Over budget and the node has no heavy (local) dir.
    """
    total = sum(p.stat().st_size for p in staged)
    if total < limit_bytes:
        dest = light_dir
    elif heavy_dir is not None:
        dest = heavy_dir
    else:
        raise ConfigError(
            f"outputs {total} B exceed the light budget and no local dir"
        )
    dest.mkdir(parents=True, exist_ok=True)
    logger.info("placing {} B of outputs in {}", total, dest)
    return [Path(shutil.move(p, dest / p.name)) for p in staged]


def save_npy(path: Path, array: np.ndarray) -> str:
    """Atomically write one `.npy` array; return its sha256."""
    _atomic_write(path, lambda tmp: np.save(tmp, array, allow_pickle=False))
    return sha256_file(path)


def load_npy(path: Path, sha256: str, mmap: bool = True) -> np.ndarray:
    """Verify a `.npy` file's hash, then load it (read-only memmap)."""
    verify_sha256(path, sha256)
    return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)


def load_npz(path: Path, sha256: str) -> dict[str, np.ndarray]:
    """Verify a `.npz` file's hash, then load every member eagerly."""
    verify_sha256(path, sha256)
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_bank(
    files: Mapping[str, tuple[Path, str]], mmap: bool = True
) -> dict[str, np.ndarray]:
    """Load a bank: named `.npy` arrays sharing their leading (position) axis.

    Args:
        files: Array name -> (path, sha256), e.g. from the bank manifest.
        mmap: Memory-map (read-only) instead of reading into RAM.

    Raises:
        ArtifactMismatchError: A hash differs or leading lengths disagree.
    """
    arrays = {
        name: load_npy(path, sha, mmap) for name, (path, sha) in files.items()
    }
    lengths = {name: a.shape[0] if a.ndim else -1 for name, a in arrays.items()}
    if len(set(lengths.values())) > 1:
        raise ArtifactMismatchError(f"bank arrays differ in length: {lengths}")
    return arrays
