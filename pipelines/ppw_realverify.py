"""PPW S7 real verification: per-trial decisions on real generated texts.

CPU stage after `ppw_score`. A cell is (experiment, shard): the shard's
trials of the experiment's generations (realgen cells of this run-set,
`generations` = source experiment) are verified under the recipient keys
of their key set (owner DB of N synthetic records `pi(i)`, shared-key
org R, one epoch) with every verifier, scoring prefix and edit condition
of the experiment config (`ppw.realeval.RealExperiment`):

- PPW and plain texts: `ppw.decode.verify_artifact` on the retokenized ids
  and scorer arrays of the score cells; dialogues (E14) are verified as
  one artifact per nonce scope (session: one nonce; message: joint test
  over the messages' nonces), each message scored alone.
- Tournament texts: binomial detectors and DB-constrained decoding.
- Analyses: general-layer match wins (E06), generator entropy (E05b,
  E13), regeneration pairs (E12, E21) and relationship resolution (E25).

Word-edited texts are re-derived from the score cell's pre-edit text with
the stage-independent edit seed and must hash to the scored text.
Records go to `trials.jsonl`, then `trials.parquet`; the manifest is
written last. Experiments notes §4-5, E03-E14, E21, E23, E25.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import socket
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from loguru import logger
from threadpoolctl import threadpool_limits

from pipelines.ppw_scale_verify import ScoreCell, load_score_cell, write_jsonl
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw import realeval as RE
from senior_design_ai_safety.ppw.codeword import build_synthetic_index
from senior_design_ai_safety.ppw.decode import (
    MAX_ACCUMULATED,
    OrgVerifier,
    extract_evidence,
    org_verifier,
    verify_artifact,
)
from senior_design_ai_safety.ppw.decode_private import DecodeIndex, decode_index
from senior_design_ai_safety.ppw.edits import Unigram, unigram_from_counts
from senior_design_ai_safety.ppw.experiments import master_secret
from senior_design_ai_safety.ppw.keys import (
    ROLE_ORG,
    KeyRing,
    OrgMode,
    Role,
    keyset_keyring,
    keyset_org_root,
)
from senior_design_ai_safety.ppw.scaling import IDENTITY, strip_trailing
from senior_design_ai_safety.ppw.slots import layer_of
from senior_design_ai_safety.ppw_data_io import (
    ArtifactMismatchError,
    read_unigram_table,
)
from senior_design_ai_safety.ppw_experiments_io import load_real_experiment
from senior_design_ai_safety.ppw_hf_io import load_registry
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    cell_is_done,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
TRIALS = "trials.jsonl"
TRIALS_PARQUET = "trials.parquet"
GEN_FILE = "generations.jsonl"
UNIGRAM_FILE = "unigram_words.parquet"
DEFAULTS = {
    "experiments_dir": "configs/ppw/experiments",
    "realgen_stage": "realgen",
    "score_stage": "score",
    "gen_file": GEN_FILE,
    "unigram_cell": "nullprep/all",
}
PARAMS = (
    "experiment",
    "shard",
    "num_shards",
    "models_file",
    "threads",
    "decode_method",
)
PREP_PARAMS = ("prep_run_set", "prep_tree")


def param(p: Mapping[str, Any], key: str) -> Any:
    """Return a cell param, falling back to `DEFAULTS`."""
    return p.get(key, DEFAULTS.get(key))


def load_experiment(path: Path) -> tuple[RE.RealExperiment, str]:
    """Read a real-regime experiment config and its sha256.

    Raises:
        ConfigError: Missing file, invalid config, or an id that is not
            the file stem.
    """
    exp, _, sha = load_real_experiment(path)
    return exp, sha


def stage_cells(
    run_dir: Path, stage: str | Sequence[str], experiment: str
) -> list[Path]:
    """Return the cell dirs of `stage` whose `experiment` param matches.

    Args:
        run_dir: The run-set's light dir.
        stage: A stage name, or a list of them.
        experiment: Experiment id.

    Raises:
        ConfigError: No such cell.
    """
    out = []
    for name in [stage] if isinstance(stage, str) else stage:
        root = run_dir / name
        for d in sorted(root.iterdir()) if root.is_dir() else ():
            cell_yaml = d / "cell.yaml"
            if not cell_yaml.is_file():
                continue
            raw = yaml.safe_load(cell_yaml.read_text()) or {}
            if (raw.get("params") or {}).get("experiment") == experiment:
                out.append(d)
    if not out:
        raise ConfigError(f"no {stage} cell of {experiment} under {run_dir}")
    return out


def manifest_output(cell_dir: Path, name: str) -> tuple[Path, str]:
    """Return (path, sha256) of a done cell's output named `name`.

    Raises:
        ConfigError: The cell is not done, lacks the output, or the output
            is not readable on this node.
    """
    if not cell_is_done(cell_dir):
        raise ConfigError(f"{cell_dir}: cell is not done")
    outs = json.loads((cell_dir / MANIFEST).read_text())["outputs"]
    hits = [o for o in outs if Path(o["path"]).name == name]
    if len(hits) != 1:
        raise ConfigError(f"{cell_dir}: {len(hits)} outputs named {name}")
    path = Path(hits[0]["path"])
    if not path.exists():
        raise ConfigError(f"{path} ({hits[0]['location']}) not readable here")
    return path, hits[0]["sha256"]


def load_generations(
    cell_dirs: Sequence[Path], gen_file: str
) -> tuple[list[RE.RealGeneration], dict[str, str]]:
    """Read hash-checked generations of done realgen cells.

    Returns:
        The rows and the sha256 of each cell's generations file.

    Raises:
        ConfigError: A cell is not done, a file does not match its
            manifest, a row is invalid, or a generation id repeats.
    """
    rows: list[RE.RealGeneration] = []
    hashes: dict[str, str] = {}
    for d in cell_dirs:
        path, sha = manifest_output(d, gen_file)
        if sha256_file(path) != sha:
            raise ConfigError(f"{path} is not the manifest's {gen_file}")
        hashes[str(d)] = sha
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(RE.parse_generation(json.loads(line)))
            except (TypeError, ValueError) as err:
                raise ConfigError(f"{path}:{n}: {err}") from err
    if len({r.gen_id for r in rows}) != len(rows):
        raise ConfigError("generation ids repeat across realgen cells")
    return rows, hashes


def shard_generations(
    gens: Sequence[RE.RealGeneration], shard: int, num_shards: int
) -> list[RE.RealGeneration]:
    """Return the generations of this shard's trials, in input order."""
    try:
        keep = set(RE.shard_trials((g.trial for g in gens), shard, num_shards))
    except ValueError as err:
        raise ConfigError(str(err)) from err
    return [g for g in gens if g.trial in keep]


def load_unigram(
    project: str, p: Mapping[str, Any]
) -> tuple[Unigram, dict[str, str]]:
    """Load the word-edit unigrams of the prep run-set's nullprep cell.

    The cell is `~/labdata/<project>/<prep_tree>/<prep_run_set>/
    <unigram_cell>`; the table is hash-checked against its manifest.

    Returns:
        The unigram distribution (words sorted) and its provenance.

    Raises:
        ConfigError: Missing params, cell or table.
    """
    missing = [k for k in PREP_PARAMS if not p.get(k)]
    if missing:
        raise ConfigError(f"word edits need params {missing}")
    if p["prep_tree"] not in ("runs", "smoke"):
        raise ConfigError(f"prep_tree={p['prep_tree']!r} not runs|smoke")
    cell = (
        Path.home()
        / "labdata"
        / project
        / p["prep_tree"]
        / p["prep_run_set"]
        / param(p, "unigram_cell")
    )
    path, sha = manifest_output(cell, UNIGRAM_FILE)
    counts = read_unigram_table(path, sha)
    unigram = unigram_from_counts(
        dict(zip(counts.words, counts.counts.tolist(), strict=True))
    )
    return unigram, {"cell": str(cell), "path": str(path), "sha256": sha}


def write_parquet(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write records as one struct-typed parquet table, atomically."""
    table = pa.Table.from_struct_array(pa.array(list(rows)))
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp")
    os.close(fd)
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ScoredRow:
    """One score-cell condition row with the cell it lives in.

    Attributes:
        cell: Index into the loaded score cells.
        row: The condition row.
    """

    cell: int
    row: Mapping[str, Any]


def index_score_rows(
    cells: Sequence[ScoreCell],
) -> dict[tuple[str, int, str, str], ScoredRow]:
    """Map (gen_id, n, edit label, prefix) to its score row.

    Raises:
        ConfigError: A key appears twice.
    """
    out: dict[tuple[str, int, str, str], ScoredRow] = {}
    for ci, cell in enumerate(cells):
        for r in cell.conditions:
            key = (r["gen_id"], int(r["n"]), r["edit"], r["prefix"])
            if key in out:
                raise ConfigError(f"score condition {key} appears twice")
            out[key] = ScoredRow(ci, r)
    return out


def check_score_cells(
    cells: Sequence[ScoreCell], gen_hashes: Mapping[str, str]
) -> None:
    """Raise unless every score cell scored these exact generations.

    Raises:
        ConfigError: A cell's `generations_sha256` differs.
    """
    for c in cells:
        ident = json.loads((c.path / MANIFEST).read_text())["run_identity"]
        if ident.get("generations_sha256") != dict(gen_hashes):
            raise ConfigError(f"{c.path}: scored other generations")


def check_edits(
    rows: Sequence[Mapping[str, Any]],
    unigram: Unigram,
    run_set_id: str,
    experiment: str,
) -> int:
    """Re-derive every edited text from its pre-edit text and check it.

    Returns:
        The number of edited rows checked.

    Raises:
        ArtifactMismatchError: A re-derived text differs from the scored
            one (the stages did not edit identically).
    """
    n = 0
    for r in rows:
        if r["edit"] == IDENTITY:
            continue
        rate = float(r["edit_rate"])
        seed = RE.edit_seed(run_set_id, experiment, r["gen_id"], r["n"], rate)
        text = RE.edit_text(r["base_text"], rate, unigram, seed).text
        if RE.text_sha256(text) != r["text_sha256"]:
            raise ArtifactMismatchError(
                f"{r['gen_id']} n={r['n']} q={rate}: edited text differs "
                "from the scored text"
            )
        n += 1
    return n


@dataclass(frozen=True, eq=False)
class KeysetSetup:
    """The recipient's verification material of one key set.

    Attributes:
        keys: Recipient key ring.
        org: Shared-key org verifier of org R.
        index: Decode index of the recipient DB.
        addresses: (N,) recipient DB addresses (row i = pi(i)).
    """

    keys: KeyRing
    org: OrgVerifier
    index: DecodeIndex
    addresses: np.ndarray


def keyset_setup(
    master: bytes, keyset: int, exp: RE.RealExperiment
) -> KeysetSetup:
    """Derive the recipient's keys, org verifier and synthetic DB."""
    p = exp.params
    keys = keyset_keyring(master, keyset, Role.RECIPIENT)
    org = org_verifier(
        OrgMode.SHARED,
        keyset_org_root(master, keyset, ROLE_ORG[Role.RECIPIENT]),
        list(range(p.epochs_searched)),
    )
    idx, _ = build_synthetic_index(keys, p, exp.N)
    return KeysetSetup(keys, org, decode_index(idx, p), idx.addresses)


def _cell(
    exp: RE.RealExperiment, g: RE.RealGeneration, **over: Any
) -> dict[str, Any]:
    cell = {
        "n": None,
        "verifier": None,
        "prefix": None,
        "edit_rate": None,
        "scope": None,
        "codeword": exp.codeword,
        "h": exp.h,
        "model": g.model_key,
        "sampler": g.sampler,
        "condition": g.condition,
    }
    return {**cell, **over}


def _base(
    exp: RE.RealExperiment, msgs: Sequence[RE.RealGeneration], cell: dict
) -> dict[str, Any]:
    g = msgs[0]
    one = len(msgs) == 1 and g.session_id is None
    return {
        "experiment": exp.experiment,
        "regime": RE.REGIME,
        "cell": cell,
        "trial": g.trial,
        "unit": g.unit,
        "gen_ids": [m.gen_id for m in msgs],
        "keyset": g.keyset,
        "sender": g.sender,
        "sampler": g.sampler,
        "condition": g.condition,
        "prompt_id": g.prompt_id,
        "content_class": g.content_class,
        "model": g.model_key,
        "true_record": g.true_record,
        "nonce_P": g.nonce_P if one else [m.nonce_P for m in msgs],
        "nonce_O": g.nonce_O if one else [m.nonce_O for m in msgs],
    }


def regeneration_records(
    exp: RE.RealExperiment,
    gens: Sequence[RE.RealGeneration],
    master: bytes,
) -> list[dict[str, Any]]:
    """Pair records of a regeneration study (E12, E21).

    A pair is the two members of one (trial, condition). With a recorded
    prompt tail, `first_ctx_layer` is the layer `K_L` assigns to the first
    generated position's context (prompt-skip diagnostic).

    Raises:
        ConfigError: A (trial, condition) does not have members 0 and 1.
    """
    groups: dict[tuple[int, str | None], list[RE.RealGeneration]] = defaultdict(
        list
    )
    for g in gens:
        groups[(g.trial, g.condition)].append(g)
    p = exp.params
    out = []
    for (trial, cond), members in sorted(
        groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))
    ):
        members = sorted(members, key=lambda m: m.member)
        if [m.member for m in members] != [0, 1]:
            raise ConfigError(f"trial {trial} {cond}: need members 0 and 1")
        a, b = members
        layer = None
        if a.prompt_tail is not None and len(a.prompt_tail) >= p.h:
            k_l = keyset_keyring(master, a.keyset, Role.RECIPIENT).K_L
            layer = layer_of(k_l, a.prompt_tail[-p.h :], p.shares)
        out.append(
            {
                **_base(exp, [a], _cell(exp, a, verifier="regeneration")),
                "gen_ids": [a.gen_id, b.gen_id],
                "senders": [a.sender, b.sender],
                "n_tokens": len(a.gen_token_ids) + len(b.gen_token_ids),
                "first_ctx_layer": layer,
                **RE.pair_fields(a.gen_token_ids, b.gen_token_ids, p.h),
            }
        )
    return out


def entropy_records(
    exp: RE.RealExperiment,
    gens: Sequence[RE.RealGeneration],
    eos: Mapping[str, frozenset[int]],
) -> list[dict[str, Any]]:
    """Generator-entropy records, one per generation (E05b, E13).

    Raises:
        ConfigError: A generation has no recorded entropy.
    """
    out = []
    for g in gens:
        if g.entropy is None:
            raise ConfigError(f"{g.gen_id}: no generator entropy recorded")
        n = len(strip_trailing(g.gen_token_ids, eos[g.model_key]))
        out.append(
            {
                **_base(exp, [g], _cell(exp, g, verifier="entropy")),
                "n_tokens": n,
                **RE.entropy_fields(g.entropy, exp.openings),
            }
        )
    return out


def _units(
    gens: Sequence[RE.RealGeneration],
) -> list[list[RE.RealGeneration]]:
    by: dict[str, list[RE.RealGeneration]] = defaultdict(list)
    for g in gens:
        by[g.unit].append(g)
    units = []
    for msgs in by.values():
        msgs = sorted(msgs, key=lambda m: m.turn_idx)
        fields = ("keyset", "sender", "sampler", "true_record", "trial")
        for f in fields:
            if len({getattr(m, f) for m in msgs}) != 1:
                raise ConfigError(f"unit {msgs[0].unit}: {f} differs")
        units.append(msgs)
    return sorted(units, key=lambda u: (u[0].trial, u[0].unit))


@dataclass(frozen=True)
class Shard:
    """Everything one verification cell reads.

    Attributes:
        exp: Experiment.
        cells: Score cells of the experiment.
        rows: Score rows by (gen_id, n, edit label, prefix).
        eos: Model key -> EOS ids (never scored).
    """

    exp: RE.RealExperiment
    cells: Sequence[ScoreCell]
    rows: Mapping[tuple[str, int, str, str], ScoredRow]
    eos: Mapping[str, frozenset[int]]


def _row(sh: Shard, gen_id: str, n: int, label: str, prefix: str) -> ScoredRow:
    key = (gen_id, n, label, prefix)
    if key not in sh.rows:
        raise ConfigError(f"no score row for {key}")
    return sh.rows[key]


def _inputs(
    sh: Shard,
    msgs: Sequence[RE.RealGeneration],
    ns: Sequence[int],
    label: str,
    prefix: str,
    verifier: str,
) -> tuple[list[list[int]], list | None, list[ScoredRow]]:
    toks, scoring, rows = [], [], []
    for m, n in zip(msgs, ns, strict=True):
        sr = _row(sh, m.gen_id, n, label, prefix)
        if sr.row["scorer"] != f"{m.model_key}@{m.model_revision}":
            raise ConfigError(
                f"{m.gen_id}: scorer {sr.row['scorer']} unmatched"
            )
        try:
            ids, si = RE.verifier_inputs(
                sh.cells[sr.cell].arrays,
                int(sr.row["seq"]),
                int(sr.row["n_observed"]),
                verifier,
            )
        except ValueError as err:
            raise ConfigError(f"{m.gen_id} n={n}: {err}") from err
        toks.append(ids)
        scoring.append(si)
        rows.append(sr)
    return toks, None if verifier == "text" else scoring, rows


def _unit_conditions(
    sh: Shard, msgs: Sequence[RE.RealGeneration]
) -> list[tuple[list[int], str, float | None]]:
    exp = sh.exp
    lens = [
        len(strip_trailing(m.gen_token_ids, sh.eos[m.model_key])) for m in msgs
    ]
    if len(msgs) > 1:
        if exp.lengths or exp.edit_rates:
            raise ConfigError("dialogues are verified whole and unedited")
        if len(msgs) > MAX_ACCUMULATED and "message" in exp.scopes:
            raise ConfigError(
                f"{msgs[0].unit}: message scope joins at most "
                f"{MAX_ACCUMULATED} messages"
            )
        return [(lens, IDENTITY, None)]
    rates = [None, *exp.edit_rates]
    return [
        ([n], RE.edit_label(q), q)
        for n in RE.generated_lengths(lens[0], exp.lengths)
        for q in rates
    ]


@dataclass(frozen=True)
class _Unit:
    """One verification unit and its decision context."""

    msgs: Sequence[RE.RealGeneration]
    ks: KeysetSetup
    single: bool
    relationship: bool


def _record(
    sh: Shard,
    u: _Unit,
    ns: Sequence[int],
    label: str,
    cell: dict[str, Any],
    rows: Sequence[ScoredRow],
    fields: dict[str, Any],
) -> dict[str, Any]:
    rec = {
        **_base(sh.exp, u.msgs, cell),
        "n_tokens": int(sum(ns)),
        "n_observed": int(sum(r.row["n_observed"] for r in rows)),
        "roundtrip_ok": None
        if label != IDENTITY
        else all(r.row["roundtrip"] for r in rows),
        "scan": sh.exp.scan and u.single,
        **fields,
    }
    if u.relationship:
        res = RE.resolve_decision(fields, u.ks.addresses)
        rec.update(RE.resolution_fields(res, u.msgs[0].condition))
    return rec


def _verify_condition(
    sh: Shard,
    u: _Unit,
    ns: Sequence[int],
    label: str,
    rate: float | None,
    method: str,
) -> list[dict[str, Any]]:
    exp, g = sh.exp, u.msgs[0]
    p0 = exp.params
    special = sh.eos[g.model_key]
    n_cell = ns[0] if u.single else None
    ids_prefix = exp.score_prefixes[0]
    out = []
    if g.sampler == "tournament" and exp.tournament is None:
        raise ConfigError("tournament texts need a `tournament` config")
    if exp.tournament is not None and g.sampler != "ppw" and u.single:
        toks, _, rows = _inputs(sh, u.msgs, ns, label, ids_prefix, "text")
        fields = RE.tournament_fields(
            toks[0],
            u.ks.keys,
            p0,
            exp.tournament,
            u.ks.addresses,
            g.sender,
            g.true_record,
            special_ids=special,
        )
        cell = _cell(
            exp, g, n=n_cell, verifier=RE.TOURNAMENT_VERIFIER, edit_rate=rate
        )
        out.append(_record(sh, u, ns, label, cell, rows, fields))
    for verifier in exp.verifiers if g.sampler != "tournament" else ():
        for prefix in [None] if verifier == "text" else exp.prefixes:
            toks, scoring, rows = _inputs(
                sh, u.msgs, ns, label, prefix or ids_prefix, verifier
            )
            for scope in [None] if u.single else exp.scopes:
                p = p0
                if scope is not None:
                    p = dataclasses.replace(p0, nonce_scope=scope)
                res = verify_artifact(
                    toks,
                    u.ks.keys,
                    p,
                    verifier,
                    scoring=scoring,
                    index=u.ks.index,
                    org=u.ks.org,
                    scan=exp.scan and u.single,
                    special_ids=special,
                    method=method,
                )
                cell = _cell(
                    exp,
                    g,
                    n=n_cell,
                    verifier=verifier,
                    prefix=prefix,
                    edit_rate=rate,
                    scope=scope,
                )
                fields = RE.ppw_fields(res, g.sender, g.true_record, p.K)
                out.append(_record(sh, u, ns, label, cell, rows, fields))
    if "match_win" in exp.analyses and u.single and g.sampler == "ppw":
        for prefix in exp.prefixes:
            toks, scoring, rows = _inputs(
                sh, u.msgs, ns, label, prefix, "match"
            )
            ev = extract_evidence(
                toks[0], u.ks.keys, p0, scoring[0], None, special
            )
            mw = RE.match_win(ev, u.ks.keys, p0)
            cell = _cell(
                exp,
                g,
                n=n_cell,
                verifier="match_win",
                prefix=prefix,
                edit_rate=rate,
            )
            out.append(
                {
                    **_base(exp, u.msgs, cell),
                    "n_tokens": int(sum(ns)),
                    "n_observed": int(rows[0].row["n_observed"]),
                    "mw_slots": mw["slots"],
                    "mw_wins": mw["wins"],
                    "mw_null_sum": mw["null_sum"],
                }
            )
    return out


def verify_shard(
    sh: Shard,
    gens: Sequence[RE.RealGeneration],
    master: bytes,
    method: str,
) -> list[dict[str, Any]]:
    """Verify every unit of the shard under its key set's recipient keys.

    Raises:
        ConfigError: A key set or true record outside the experiment, or
            a missing score row.
    """
    exp = sh.exp
    by_ks: dict[int, list[list[RE.RealGeneration]]] = defaultdict(list)
    for msgs in _units(gens):
        by_ks[msgs[0].keyset].append(msgs)
    records: list[dict[str, Any]] = []
    for ks in sorted(by_ks):
        if not 0 <= ks < exp.keysets:
            raise ConfigError(f"keyset {ks} outside [0, {exp.keysets})")
        setup = keyset_setup(master, ks, exp)
        for msgs in by_ks[ks]:
            g = msgs[0]
            if g.true_record is not None and g.true_record >= exp.N:
                raise ConfigError(f"true record {g.true_record} >= N={exp.N}")
            u = _Unit(
                msgs,
                setup,
                len(msgs) == 1 and g.session_id is None,
                "relationship" in exp.analyses and g.condition is not None,
            )
            for ns, label, rate in _unit_conditions(sh, msgs):
                records += _verify_condition(sh, u, ns, label, rate, method)
        logger.info("keyset {}: {} records so far", ks, len(records))
    return records


def _n_short(
    gens: Sequence[RE.RealGeneration],
    lengths: Sequence[int],
    eos: Mapping[str, frozenset[int]],
) -> dict[str, int]:
    lens = [
        len(strip_trailing(g.gen_token_ids, eos[g.model_key])) for g in gens
    ]
    return {str(n): sum(L < n for L in lens) for n in lengths}


def metrics_summary(
    exp: RE.RealExperiment,
    records: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    n_short: Mapping[str, int],
) -> dict[str, Any]:
    """Light cell summary: counts, round-trip rate, regeneration AUCs.

    Rates of the decisions are computed in the aggregate stage.
    """
    clean = [r["roundtrip"] for r in rows if r["edit"] == IDENTITY]
    out: dict[str, Any] = {
        "n_records": len(records),
        "records_by_verifier": dict(
            Counter(r["cell"]["verifier"] for r in records)
        ),
        "misattributions": sum(bool(r.get("misattribution")) for r in records),
        "roundtrip_conditions": len(clean),
        "roundtrip_rate": sum(clean) / len(clean) if clean else None,
        "n_short": dict(n_short),
    }
    if "regeneration" in exp.analyses:
        cpl: dict[str, dict[str, float]] = defaultdict(dict)
        for r in records:
            if r["cell"]["verifier"] == "regeneration":
                key = f"{r['keyset']}/{r['prompt_id']}"
                cpl[str(r["condition"])][key] = r["common_prefix"]
        auc = {}
        neg = cpl.get(RE.SenderClass.UNWATERMARKED.value)
        for cond, pos in cpl.items():
            if neg is None or cond == RE.SenderClass.UNWATERMARKED.value:
                continue
            try:
                est = RE.linkability_auc(pos, neg, seed=exp.seed)
            except ValueError as err:
                logger.warning("no AUC for {}: {}", cond, err)
                continue
            auc[cond] = dataclasses.asdict(est)
        out["regeneration_auc_vs_unwatermarked"] = auc
    return out


def run_identity(
    exp_sha: str,
    gen_hashes: Mapping[str, str],
    cells: Sequence[ScoreCell],
    unigram: Mapping[str, str] | None,
    p: Mapping[str, Any],
    key_seed: int,
) -> dict[str, Any]:
    """Everything that changes this cell's records."""
    return {
        "experiment_sha256": exp_sha,
        "generations_sha256": dict(gen_hashes),
        "score_cells": [
            {
                "dir": str(c.path),
                "identity_sha256": c.identity_sha256,
                "outputs": c.outputs,
            }
            for c in cells
        ],
        "unigram_sha256": None if unigram is None else unigram["sha256"],
        "key_seed": key_seed,
        **{k: p[k] for k in PARAMS},
    }


def run(cfg: CellConfig) -> None:
    """Verify one shard of an experiment's real texts; manifest last.

    Cell params: `PARAMS` (`decode_method` 'ta' or 'bruteforce'),
    optional `DEFAULTS` overrides, and `prep_run_set` + `prep_tree` for
    word-edit experiments. Keys derive from
    `ppw.experiments.master_secret(seed)` of the experiment that generated
    the texts (`generations`), as in realgen.

    Raises:
        ConfigError: Missing or invalid params, configs or inputs.
        ArtifactMismatchError: Edited texts differ between the stages.
    """
    if cfg.paths is None:
        raise ConfigError("cell has no output paths")
    p = cfg.params
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_realverify params missing {missing}")
    exp_dir = ROOT / param(p, "experiments_dir")
    exp, exp_sha = load_experiment(exp_dir / f"{p['experiment']}.yaml")
    key_seed = exp.seed
    if exp.generations != exp.experiment:
        key_seed = load_experiment(exp_dir / f"{exp.generations}.yaml")[0].seed
    master = master_secret(key_seed)
    nfs = cfg.paths.cell_nfs
    run_dir = nfs.parents[1]
    gen_cells = stage_cells(run_dir, param(p, "realgen_stage"), exp.generations)
    gens, gen_hashes = load_generations(gen_cells, param(p, "gen_file"))
    gens = shard_generations(gens, p["shard"], p["num_shards"])
    unknown = {g.model_key for g in gens} - set(exp.models)
    if unknown:
        raise ConfigError(f"generations of {sorted(unknown)} not in models")
    needs_ids = (
        bool(exp.verifiers)
        or exp.tournament is not None
        or "match_win" in exp.analyses
    ) and "regeneration" not in exp.analyses
    cells: list[ScoreCell] = []
    if needs_ids:
        cells = [
            load_score_cell(d)
            for d in stage_cells(
                run_dir, param(p, "score_stage"), exp.experiment
            )
        ]
        check_score_cells(cells, gen_hashes)
    unigram = uni_info = None
    if exp.edit_rates and needs_ids:
        unigram, uni_info = load_unigram(cfg.project, p)
    ident = run_identity(exp_sha, gen_hashes, cells, uni_info, p, key_seed)
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    registry = load_registry(ROOT / p["models_file"])
    missing_models = set(exp.models) - set(registry)
    if missing_models:
        raise ConfigError(f"models {sorted(missing_models)} not in registry")
    eos = {k: frozenset(registry[k].eos_ids) for k in exp.models}
    sh = Shard(exp, cells, index_score_rows(cells), eos)
    mine = {g.gen_id for g in gens}
    rows = [sr.row for key, sr in sh.rows.items() if key[0] in mine]
    n_edits = 0
    if unigram is not None:
        n_edits = check_edits(rows, unigram, cfg.run_set_id, exp.experiment)
    t0 = time.monotonic()
    load0 = os.getloadavg()
    with threadpool_limits(limits=int(p["threads"])):
        records = []
        if needs_ids:
            records = verify_shard(sh, gens, master, p["decode_method"])
        if "regeneration" in exp.analyses:
            records += regeneration_records(exp, gens, master)
        if "entropy" in exp.analyses:
            records += entropy_records(exp, gens, eos)
    elapsed = time.monotonic() - t0
    nfs.mkdir(parents=True, exist_ok=True)
    trials_path = nfs / TRIALS
    write_jsonl(trials_path, records)
    outputs = [trials_path]
    if records:
        parquet_path = nfs / TRIALS_PARQUET
        write_parquet(parquet_path, records)
        outputs.append(parquet_path)
    metrics = {
        "experiment": exp.experiment,
        "generations": exp.generations,
        "shard": p["shard"],
        "num_shards": p["num_shards"],
        "n_generations": len(gens),
        "n_trials": len({g.trial for g in gens}),
        "edits_checked": n_edits,
        **metrics_summary(exp, records, rows, _n_short(gens, exp.lengths, eos)),
        "elapsed_s": round(elapsed, 2),
        "threads": p["threads"],
        "decode_method": p["decode_method"],
        "loadavg_start": load0,
        "loadavg_end": os.getloadavg(),
        "cpu_count": os.cpu_count(),
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [*outputs, metrics_path],
        inputs={
            "experiment_config": {
                "path": str(
                    Path(param(p, "experiments_dir")) / f"{exp.experiment}.yaml"
                ),
                "sha256": exp_sha,
            },
            "generations": dict(gen_hashes),
            "score_cells": {str(c.path): c.outputs for c in cells},
            "unigram": uni_info,
        },
    )
    logger.info(
        "cell {} done: {} generations, {} records, {} misattributions",
        cfg.cell_id,
        len(gens),
        len(records),
        metrics["misattributions"],
    )
