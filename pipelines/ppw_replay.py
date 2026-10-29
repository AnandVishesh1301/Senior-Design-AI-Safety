"""PPW stage S3 `replay`: per-trial records of the replay experiments (CPU).

A cell is (experiment, shard): `configs/ppw/experiments/<E>.yaml` (regime
`replay`, `ppw.experiments`) and the shard's trial range of every arm.
The replay bank of the prep run-set (`bank_run_set`, `bank_stage`,
`bank_cell`; model `bank_model_key`) is resolved through its cell manifest
and sha256-checked; the arm's classes select a sub-bank (prose for the
appendix tables, per-class banks for E22). Workspace notes
`20261006_ppw_experiments.md` §4-5, §9 (E01-E24), critic decisions #6, #7.

Per trial and generation unit, one text is drawn with `ppw.replay` (PPW
writers, `splice`) or the tournament / tilt sampler on relabeled bank
rows (`reweighted_message`), then verified in every decision cell of the
unit: `decode.verify_artifact` with p_hat := the recorded distribution
(E10 adds the HMM span authority of `ppw.localize`), or the tournament
binomial detectors (`tournament.decode_db` / `decode_blind`). Records are
JSONL and parquet in the light dir. Trials run in a spawn process pool
(`os.sched_getaffinity`); every result depends only on (run_set_id,
experiment, cell, trial), so records do not depend on the worker count.
Finished trials are appended to a partial file, and a restarted cell with
the same identity resumes from it.

[novel] Keys and DBs: key set `trial mod keysets`; the recipient's DB is
`N` synthetic records `pi(i)`, the true record a uniform row; colleague
and external addresses are uniform 32-bit values. Anonymous-token org
tokens are issued per trial with RFC 9497 VOPRF and verified by a fresh
service per verification (E=1, at most 64 claims). Tournament senders
use the shared-key org; tilt lambda solves a replay perplexity ratio
(`calibrate_tilt`, plan R4); weighted rounds use per-depth match rates
of a separate calibration split (E19, A22).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from scipy.optimize import brentq
from scipy.special import logsumexp, xlogy

from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw import experiments as X
from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import localize as L
from senior_design_ai_safety.ppw import replay as R
from senior_design_ai_safety.ppw import tilt as TL
from senior_design_ai_safety.ppw import tournament as T
from senior_design_ai_safety.ppw.codeword import (
    build_index,
    feistel_tables,
    synthetic_addresses,
)
from senior_design_ai_safety.ppw.decode import (
    OrgVerifier,
    ScoringInputs,
    VerificationResult,
    org_verifier,
    verify_artifact,
)
from senior_design_ai_safety.ppw.decode_private import (
    DecodeIndex,
    Status,
    decode_index,
)
from senior_design_ai_safety.ppw.org_token import (
    VerificationService,
    VerificationStatus,
    issue_token,
    issuer_key_pair,
)
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.sampler import PLAIN
from senior_design_ai_safety.ppw.slots import plan_slots
from senior_design_ai_safety.ppw_experiments_io import load_experiment
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
FORMAT_VERSION = 1
BANK_FORMAT = 1
PARAMS = (
    "experiment",
    "shard",
    "num_shards",
    "bank_run_set",
    "bank_stage",
    "bank_cell",
    "bank_model_key",
)
EXPERIMENTS_DIR = "configs/ppw/experiments"
BANK_ARRAYS = (
    "topk_probs",
    "tail_mass",
    "entropy",
    "sum_p2",
    "prompt_index",
    "step",
)
BANK_META = "bank_meta.json"
RECORDS_JSONL = "records.jsonl"
RECORDS_PARQUET = "records.parquet"
PARTIAL = "records.partial.jsonl"
ORG_IDS = {"R": b"ppw-org-R", "X": b"ppw-org-X"}
ROLES = {"O": K.Role.RECIPIENT, "C": K.Role.COLLEAGUE, "E": K.Role.EXTERNAL}
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
TILT_MAX_LAMBDA = 1e3
_SMOKE_ID = re.compile(r".*_smoke\d+")
_STATE: dict[str, _Context] = {}


# --- config and bank resolution (parent) ---


@dataclass(frozen=True)
class BankSource:
    """A recorded replay bank resolved through its cell manifest.

    Attributes:
        cell: `<run_set_id>/<stage>/<cell_id>` of the bank cell.
        arrays: (name, path, sha256) of every array used.
        meta_path: The bank's `bank_meta.json`.
        meta_sha256: Its sha256.
        prompt_classes: Content class of each prompt index.
        hub_id: Bank model.
        revision: Bank model revision.
    """

    cell: str
    arrays: tuple[tuple[str, str, str], ...]
    meta_path: str
    meta_sha256: str
    prompt_classes: tuple[str, ...]
    hub_id: str
    revision: str

    @property
    def sha256(self) -> dict[str, str]:
        """Array name -> sha256 (with the meta file)."""
        out = {name: sha for name, _, sha in self.arrays}
        return {**out, BANK_META: self.meta_sha256}


def run_set_dir(labdata: Path, run_set_id: str) -> Path:
    """Return a run-set's light dir: `<labdata>/{runs,smoke}/<id>`."""
    kind = "smoke" if _SMOKE_ID.fullmatch(run_set_id) else "runs"
    return labdata / kind / run_set_id


def resolve_bank(
    labdata: Path, run_set_id: str, stage: str, cell: str, model_key: str
) -> BankSource:
    """Resolve the bank cell's arrays and meta through its manifest.

    Args:
        labdata: Project light root (`~/labdata/<project>`).
        run_set_id: Bank run-set.
        stage: Bank stage.
        cell: Bank cell id.
        model_key: Expected bank model key.

    Returns:
        The bank source (meta sha256-checked; arrays checked later by
        `verify_bank`).

    Raises:
        ConfigError: The cell is not done, a file is missing or not
            readable on this node, the manifest names another cell, or
            the meta disagrees (sha256, format, model).
    """
    cell_dir = run_set_dir(labdata, run_set_id) / stage / cell
    man_path = cell_dir / MANIFEST
    if not man_path.is_file():
        raise ConfigError(f"{cell_dir}: bank cell is not done (no manifest)")
    man = json.loads(man_path.read_text())
    got = (man.get("run_set_id"), man.get("stage"), man.get("cell_id"))
    if got != (run_set_id, stage, cell):
        raise ConfigError(f"{man_path}: manifest is for {got}")
    outs = {Path(o["path"]).name: o for o in man["outputs"]}
    files = {}
    for name in [f"{a}.npy" for a in BANK_ARRAYS] + [BANK_META]:
        out = outs.get(name)
        if out is None:
            raise ConfigError(f"{man_path}: no output {name}")
        path = Path(out["path"])
        if not path.is_file():
            raise ConfigError(
                f"{path} ({out['location']}) is not readable here; run the "
                "replay stage on the node that holds the bank"
            )
        files[name] = (path, out["sha256"])
    meta_path, meta_sha = files[BANK_META]
    if sha256_file(meta_path) != meta_sha:
        raise ConfigError(f"{meta_path}: sha256 differs from the manifest")
    meta = json.loads(meta_path.read_text())
    model = meta.get("model", {})
    if meta.get("format_version") != BANK_FORMAT:
        raise ConfigError(f"{meta_path}: unknown bank format")
    if model.get("key") != model_key:
        raise ConfigError(
            f"{meta_path}: model {model.get('key')} != {model_key}"
        )
    prompts = sorted(meta["prompts"], key=lambda q: q["index"])
    if [q["index"] for q in prompts] != list(range(len(prompts))):
        raise ConfigError(f"{meta_path}: prompt indices are not 0..n-1")
    return BankSource(
        cell=f"{run_set_id}/{stage}/{cell}",
        arrays=tuple(
            (a, str(files[f"{a}.npy"][0]), files[f"{a}.npy"][1])
            for a in BANK_ARRAYS
        ),
        meta_path=str(meta_path),
        meta_sha256=meta_sha,
        prompt_classes=tuple(q["class"] for q in prompts),
        hub_id=model["hub_id"],
        revision=model["revision"],
    )


def verify_bank(src: BankSource) -> dict[str, np.ndarray]:
    """Check every bank array's sha256, format, dtype and shape; open them.

    Raises:
        ConfigError: A hash, dtype, shape or length disagrees
            (`ppw_data_io.ArtifactMismatchError` is a ConfigError).
    """
    from senior_design_ai_safety import ppw_data_io as dio
    from senior_design_ai_safety.ppw_hf_io import (
        ArtifactMismatchError,
        open_bank,
    )

    try:
        open_bank(Path(src.meta_path).parent)
    except ArtifactMismatchError as err:
        raise ConfigError(str(err)) from err
    return dio.load_bank(
        {name: (Path(path), sha) for name, path, sha in src.arrays}
    )


def open_replay_bank(
    src: BankSource, classes: Sequence[str] | None = None
) -> R.ReplayBank:
    """Open the bank memory-mapped as a `ReplayBank` (optionally a sub-bank).

    Rows of the requested classes are a slice view when contiguous (the
    bank stores prompts in class order), else a copy.

    Args:
        src: Bank source (arrays already verified by the parent).
        classes: Content classes to keep; None keeps every row.

    Returns:
        The validated replay bank.

    Raises:
        ConfigError: No rows of the classes, or the arrays fail
            `ReplayBank` validation.
    """
    arr = {
        name: np.load(path, mmap_mode="r", allow_pickle=False)
        for name, path, _ in src.arrays
    }
    pidx = np.asarray(arr["prompt_index"], dtype=np.int64)
    cls = np.asarray(src.prompt_classes)[pidx]
    sel: slice | np.ndarray = slice(None)
    if classes is not None:
        rows = np.flatnonzero(np.isin(cls, list(classes)))
        if not rows.size:
            raise ConfigError(f"bank {src.cell} has no rows of {classes}")
        if rows[-1] - rows[0] + 1 == rows.size:
            sel = slice(int(rows[0]), int(rows[-1]) + 1)
        else:
            sel = rows
    try:
        return R.ReplayBank(
            probs=arr["topk_probs"][sel],
            tail=np.asarray(arr["tail_mass"][sel]),
            entropy=np.asarray(arr["entropy"][sel]),
            sum_p2=np.asarray(arr["sum_p2"][sel]),
            content_class=cls[sel],
            prompt_index=pidx[sel],
            step=np.asarray(arr["step"][sel]),
        )
    except ValueError as err:
        raise ConfigError(f"bank {src.cell} invalid: {err}") from err


# --- calibration math ---


def tilt_log_ratio(
    A: np.ndarray, B: np.ndarray, n_rounds: int, lam: float
) -> float:
    """Return the log replay-perplexity ratio of the tilt at strength lam.

    Position t's candidates are grouped by k = number of 1-bits among the
    L round bits (score `s = 2k - L`): `B[t, k]` is their probability and
    `A[t, k]` their `sum p (-log p)`. The tilted NLL of position t is
    `sum_k e^{lam s_k} A[t, k] / sum_k e^{lam s_k} B[t, k]`; the result is
    the mean tilted NLL minus the mean untilted one (log PPL ratio).

    Args:
        A: (T, L + 1) entropy contributions per bit count.
        B: (T, L + 1) probability per bit count.
        n_rounds: L.
        lam: Tilt strength (>= 0).

    Returns:
        log(PPL_tilt / PPL_plain).
    """
    s = 2.0 * np.arange(n_rounds + 1) - n_rounds
    a = np.broadcast_to(lam * s, A.shape)
    tilted = np.exp(logsumexp(a, b=A, axis=1) - logsumexp(a, b=B, axis=1))
    plain = A.sum(axis=1) / B.sum(axis=1)
    return float(tilted.mean() - plain.mean())


def calibrate_tilt(
    A: np.ndarray, B: np.ndarray, n_rounds: int, target: float
) -> float:
    """Return the lam whose replay perplexity ratio equals `target` (R4).

    Args:
        A: (T, L + 1) entropy contributions per bit count.
        B: (T, L + 1) probability per bit count.
        n_rounds: L.
        target: Perplexity ratio > 1.

    Returns:
        lam >= 0 (Brent's root on [0, hi], hi doubled until bracketing).

    Raises:
        ConfigError: The ratio is not reached below `TILT_MAX_LAMBDA`.
    """
    goal = math.log(target)

    def gap(lam: float) -> float:
        return tilt_log_ratio(A, B, n_rounds, lam) - goal

    hi = 0.01
    while gap(hi) < 0.0:
        hi *= 2.0
        if hi > TILT_MAX_LAMBDA:
            raise ConfigError(f"tilt ratio {target} unreachable on the bank")
    return float(brentq(gap, 0.0, hi, xtol=1e-12))


# --- worker context ---


@dataclass(frozen=True)
class _Spec:
    run_set_id: str
    exp: X.ExperimentConfig
    bank: BankSource


class _Context:
    """Per-process caches of banks, key rings, DBs and decode indexes."""

    def __init__(self, spec: _Spec) -> None:
        self.spec = spec
        self.exp = spec.exp
        self.master = X.master_secret(spec.exp.seed)
        self.units = X.generation_units(spec.exp)
        self._banks: dict[Any, R.ReplayBank] = {}
        self._keys: dict[Any, K.KeyRing] = {}
        self._addr: dict[int, np.ndarray] = {}
        self._dix: dict[Any, DecodeIndex] = {}
        self._issuers: dict[Any, tuple[bytes, bytes]] = {}

    def bank(self, classes: Sequence[str] | None) -> R.ReplayBank:
        key = None if classes is None else tuple(classes)
        if key not in self._banks:
            self._banks[key] = open_replay_bank(self.spec.bank, classes)
        return self._banks[key]

    def keyring(self, ks: int, role: K.Role, mode: str) -> K.KeyRing:
        key = (ks, role, mode)
        if key not in self._keys:
            self._keys[key] = K.keyset_keyring(
                self.master, ks, role, K.OrgMode(mode)
            )
        return self._keys[key]

    def addresses(self, ks: int) -> np.ndarray:
        if ks not in self._addr:
            k_r = self.keyring(ks, K.Role.RECIPIENT, "shared").K_R
            self._addr[ks] = synthetic_addresses(
                feistel_tables(k_r), self.exp.N
            )
        return self._addr[ks]

    def index(self, ks: int, p: PPWParams) -> DecodeIndex:
        key = (ks, p.K, p.width, p.k_P)
        if key not in self._dix:
            keys = self.keyring(ks, K.Role.RECIPIENT, "shared")
            self._dix[key] = decode_index(
                build_index(self.addresses(ks), keys, p), p
            )
        return self._dix[key]

    def issuer(self, ks: int, org: str) -> tuple[bytes, bytes]:
        if (ks, org) not in self._issuers:
            root = K.keyset_org_root(self.master, ks, org)
            self._issuers[(ks, org)] = issuer_key_pair(root, ORG_IDS[org], 0)
        return self._issuers[(ks, org)]

    def org(self, ks: int, mode: str) -> OrgVerifier:
        root = K.keyset_org_root(self.master, ks, "R")
        if mode == "shared":
            return org_verifier(K.OrgMode.SHARED, root, [0])
        service = VerificationService(
            ORG_IDS["R"], {0: self.issuer(ks, "R")[0]}
        )
        return org_verifier(K.OrgMode.TOKEN, root, [0], service=service)


def _init_worker(spec: _Spec) -> None:
    _STATE["ctx"] = _Context(spec)


# --- text generation ---


def reweighted_message(
    bank: R.ReplayBank,
    n: int,
    label: str,
    keys: K.KeyRing,
    address: int,
    p: PPWParams,
    cfg: T.TournamentConfig,
    rng: np.random.Generator,
    lam: float | None = None,
) -> R.ReplayText:
    """Draw a tournament (lam None) or tilt replay message of n tokens.

    Same draw order as `replay.replay_message`: rows, a seed for the
    sampling RNG, then per position the relabeled ids.

    Args:
        bank: Recorded bank.
        n: Tokens.
        label: Writer label.
        keys: Sender key ring (shared-key org).
        address: Sender record address (fixed representation).
        p: Parameters (`h`, `prf`).
        cfg: Round allocation.
        rng: Trial random generator.
        lam: Tilt strength; None runs the tournament.

    Returns:
        The message (layer '' at every token).
    """
    rows = rng.integers(0, bank.n_rows, size=int(n))
    rng_plain = np.random.default_rng(int(rng.integers(0, 2**63)))
    state = T.TournamentState(keys, p, cfg, int(address), rng_plain)
    ids_l, probs_l, obs = [], [], []
    for row in rows:
        pr = bank.row_probs(int(row))
        ids = R.relabel_ids(rng, pr.size)
        if lam is None:
            tok = T.sample_step(pr, state, ids)
        else:
            tok = TL.sample_step(pr, state, lam, ids)
        ids_l.append(ids)
        probs_l.append(pr)
        obs.append(int(np.flatnonzero(ids == tok)[0]))
    sizes = [a.size for a in ids_l]
    return R.ReplayText(
        ptr=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        ids=np.concatenate(ids_l),
        probs=np.concatenate(probs_l),
        obs=np.array(obs, dtype=np.int64),
        source=np.zeros(len(obs), dtype=np.int64),
        layer=np.full(len(obs), PLAIN, dtype="<U1"),
        edit=np.zeros(len(obs), dtype=np.int8),
        segments=(R.Segment(label, int(n), address=int(address)),),
    )


@dataclass(frozen=True)
class _Senders:
    row: int
    addresses: dict[str, int]
    token_ids: dict[str, int]


def _draw_senders(rng: np.random.Generator, ctx: _Context, ks: int) -> _Senders:
    row = int(rng.integers(0, ctx.exp.N))
    other = rng.integers(0, 2**32, size=2)
    tok = rng.integers(0, 2**24, size=3)
    return _Senders(
        row=row,
        addresses={
            "O": int(ctx.addresses(ks)[row]),
            "C": int(other[0]),
            "E": int(other[1]),
        },
        token_ids={c: int(t) for c, t in zip("OCE", tok, strict=True)},
    )


def _ppw_writers(
    ctx: _Context, ks: int, s: _Senders, mode: str, codes: set[str]
) -> dict[str, R.Writer]:
    out = {}
    for code in codes:
        label = X.WRITERS[code]
        if code not in ROLES:
            out[code] = R.Writer(label)
            continue
        payload = None
        if mode == "token":
            org = K.ROLE_ORG[ROLES[code]]
            sk, pk = ctx.issuer(ks, org)
            tok = issue_token(sk, pk, ORG_IDS[org], 0, s.token_ids[code])
            payload = tok.payload
        keys = ctx.keyring(ks, ROLES[code], mode)
        out[code] = R.Writer(label, keys, s.addresses[code], payload)
    return out


# --- records ---


def _base_record(
    ctx: _Context,
    trial: int,
    ks: int,
    seed: int,
    s: _Senders,
    text: R.ReplayText,
    gen_ms: float,
) -> dict[str, Any]:
    segs = text.segments
    owner = [g for g in segs if g.label == "owner"]
    marked = owner or [g for g in segs if g.address is not None]
    has_owner = bool(owner)
    return {
        "experiment": ctx.exp.experiment,
        "regime": ctx.exp.regime,
        "trial": trial,
        "keyset": ks,
        "seed": f"{seed:016x}",
        "true_record": s.row if has_owner else None,
        "nonce_P": marked[0].nu_P if marked else None,
        "nonce_O": marked[0].nu_O if marked else None,
        "n_tokens": int(sum(g.n for g in segs)),
        "gen_ms": gen_ms,
    }


def _private_fields(
    status: Status | None,
    row: int | None,
    true_row: int | None,
    log_fa: float | None,
    log_conf: float | None,
) -> dict[str, Any]:
    if status is None:
        return {
            "priv_status": None,
            "priv_record": None,
            "priv_correct": None,
            "misattribution": None,
            "log_B_FA": None,
            "log_B_conf": None,
        }
    auth = status is Status.AUTHENTICATED
    return {
        "priv_status": status.value,
        "priv_record": row,
        "priv_correct": auth and true_row is not None and row == true_row,
        "misattribution": auth and (true_row is None or row != true_row),
        "log_B_FA": log_fa,
        "log_B_conf": log_conf,
    }


def _ms(res: VerificationResult) -> dict[str, float]:
    return {k: round(v * 1e3, 3) for k, v in res.timings}


def _splice_fields(text: R.ReplayText, trusted: np.ndarray) -> dict[str, Any]:
    sa = L.splice_authority(text.labels == "owner", trusted)
    return {
        "foreign_mean": sa.foreign_fraction,
        "foreign_any": (sa.foreign_trusted > 0) if sa.n_foreign else None,
        "owner_retained": sa.owner_fraction,
        "n_owner": sa.n_owner,
        "n_foreign": sa.n_foreign,
        "owner_trusted": sa.owner_trusted,
        "foreign_trusted": sa.foreign_trusted,
    }


def _trusted(
    res: VerificationResult,
    text: R.ReplayText,
    keys: K.KeyRing,
    p: PPWParams,
    p_obs: np.ndarray,
    mode: str,
) -> np.ndarray:
    pr = res.private
    if pr is None or pr.status is not Status.AUTHENTICATED:
        return np.zeros(text.n, dtype=bool)
    if mode == "whole":
        return np.ones(text.n, dtype=bool)
    d = pr.decision
    tokens = text.tokens
    plan = plan_slots(tokens, keys, p)
    ell = L.private_llr(tokens, plan, keys, p, d.address, d.nonces[0], p_obs)
    return np.asarray(L.localize(ell, p).retained)


def _ppw_cell_record(
    res: VerificationResult,
    text: R.ReplayText,
    true_row: int | None,
    mode: str,
    token_id: int | None,
) -> dict[str, Any]:
    pr = res.private
    d = None if pr is None else pr.decision
    rec: dict[str, Any] = {
        "n_observed": text.n,
        "scored_A": res.n_slots[0],
        "scored_O": res.n_slots[1],
        "scored_P": res.n_slots[2],
        "ai_logp": res.general.log_p,
        "ai_detect": res.general.accepted,
        "org_logp": None if res.org is None else res.org.log_p,
        "org_detect": None if res.org is None else res.org.accepted,
    }
    tok = res.org_token
    if tok is not None:
        member = tok.status is VerificationStatus.MEMBER
        rec["org_detect"] = member
        rec["org_token"] = {
            "status": tok.status.name,
            "correct": member and tok.candidate.token_id == token_id,
            "n_claims": tok.n_claims,
            "n_checked": tok.n_checked,
            "bound": tok.bound,
        }
    rec.update(
        _private_fields(
            None if pr is None else pr.status,
            None if d is None else d.row,
            true_row,
            None if d is None else d.log_weight + d.log_b_fa,
            None if d is None else d.log_weight + d.log_b_conf,
        )
    )
    rec["priv_conflict"] = None if pr is None else pr.conflict
    rec["priv_statistic"] = None if d is None else d.statistic.value
    rec["scan"] = None
    if mode == "scan" and pr is not None:
        rec["scan"] = {
            "n_windows": pr.n_windows,
            "window": None if d is None or d.window is None else list(d.window),
            "log_weight": None if d is None else d.log_weight,
        }
    return rec


def _ppw_trial(
    ctx: _Context, unit: X.GenerationUnit, trial: int
) -> list[dict[str, Any]]:
    """Run one trial; paired codeword/h cells regenerate from the same seed.

    A paired codeword or h changes the watermarked text, so each (codeword,
    h) group gets its own text drawn with an identically seeded generator:
    bank rows, relabelings, records and nonces stay paired across groups.
    """
    gen = unit.gen_dict
    groups: dict[tuple[Any, Any], list[X.Cell]] = {}
    for cell in unit.cells:
        f = cell.factors
        key = (f.get("codeword", gen.get("codeword")), f.get("h", gen.get("h")))
        groups.setdefault(key, []).append(cell)
    out: list[dict[str, Any]] = []
    for (codeword, h), cells in groups.items():
        out += _ppw_trial_group(ctx, unit, trial, codeword, h, cells)
    return out


def _ppw_trial_group(
    ctx: _Context,
    unit: X.GenerationUnit,
    trial: int,
    codeword: Any,
    h: Any,
    cells: list[X.Cell],
) -> list[dict[str, Any]]:
    exp, spec = ctx.exp, ctx.spec
    arm, gen = exp.arm(unit.arm), unit.gen_dict
    t0 = time.perf_counter()
    seed = X.trial_seed(spec.run_set_id, exp.experiment, gen, trial)
    rng = np.random.Generator(np.random.PCG64(seed))
    ks = X.keyset_of(trial, exp.keysets)
    p = X.params_for(arm, codeword, h)
    parts = X.parse_composition(gen["composition"])
    senders = _draw_senders(rng, ctx, ks)
    writers = _ppw_writers(
        ctx, ks, senders, arm.org_mode, {c for c, _ in parts}
    )
    bank = ctx.bank(arm.classes_of(gen.get("bank_class")))
    text = R.splice(bank, [(writers[c], n) for c, n in parts], p, rng)
    base = _base_record(ctx, trial, ks, seed, senders, text, _since(t0))
    token_id = next(
        (senders.token_ids[c] for c, _ in parts if c in ROLES), None
    )
    recipient = ctx.keyring(ks, K.Role.RECIPIENT, "shared")
    index = ctx.index(ks, p) if arm.private else None
    edited: dict[Any, tuple[R.ReplayText, ScoringInputs]] = {}
    out = []
    for cell in cells:
        f = cell.factors
        q = f.get("edit_rate")
        if q not in edited:
            txt = text
            if q is not None:
                erng = X.trial_rng(
                    spec.run_set_id,
                    exp.experiment,
                    {**gen, "edit_rate": q},
                    trial,
                )
                txt = R.edit_tokens(text, q, bank, erng)
            edited[q] = (txt, R.verifier_inputs(txt, p.match_top))
        txt, full = edited[q]
        stat = f["verifier"]
        scoring = None
        if stat in ("match", "dual"):
            scoring = [full]
        elif stat == "lr":
            scoring = [ScoringInputs(full.p_obs)]
        res = verify_artifact(
            [txt.tokens.tolist()],
            recipient,
            p,
            stat,
            scoring=scoring,
            index=index,
            org=ctx.org(ks, arm.org_mode),
            scan=f["mode"] == "scan",
        )
        rec = {**base, "cell": f}
        rec.update(
            _ppw_cell_record(res, txt, base["true_record"], f["mode"], token_id)
        )
        if arm.hmm:
            trusted = _trusted(res, txt, recipient, p, full.p_obs, f["mode"])
            rec.update(_splice_fields(txt, trusted))
        rec["timings_ms"] = _ms(res)
        out.append(rec)
    return out


def _tournament_trial(
    ctx: _Context, unit: X.GenerationUnit, trial: int, extras: Mapping
) -> list[dict[str, Any]]:
    exp, spec = ctx.exp, ctx.spec
    arm, gen = exp.arm(unit.arm), unit.gen_dict
    t0 = time.perf_counter()
    seed = X.trial_seed(spec.run_set_id, exp.experiment, gen, trial)
    rng = np.random.Generator(np.random.PCG64(seed))
    ks = X.keyset_of(trial, exp.keysets)
    p = X.params_for(arm, None, gen["h"])
    cfg = T.TournamentConfig(*arm.rounds)
    senders = _draw_senders(rng, ctx, ks)
    bank = ctx.bank(arm.classes_of(gen.get("bank_class")))
    lam = extras.get("lam")
    texts = []
    for code, n in X.parse_composition(gen["composition"]):
        label = X.WRITERS[code]
        if code in ROLES:
            keys = ctx.keyring(ks, ROLES[code], "shared")
            addr = senders.addresses[code]
            texts.append(
                reweighted_message(bank, n, label, keys, addr, p, cfg, rng, lam)
            )
        else:
            texts.append(R.replay_message(bank, n, R.Writer(label), p, rng))
    text = R.concat_texts(texts)
    base = _base_record(ctx, trial, ks, seed, senders, text, _since(t0))
    recipient = ctx.keyring(ks, K.Role.RECIPIENT, "shared")
    addresses = ctx.addresses(ks)
    evs: dict[Any, tuple[R.ReplayText, T.TournamentEvidence]] = {}
    out = []
    for cell in unit.cells:
        f = cell.factors
        q = f.get("edit_rate")
        if q not in evs:
            txt = text
            if q is not None:
                erng = X.trial_rng(
                    spec.run_set_id,
                    exp.experiment,
                    {**gen, "edit_rate": q},
                    trial,
                )
                txt = R.edit_tokens(text, q, bank, erng)
            evs[q] = (txt, T.tournament_evidence(txt.tokens, recipient, p, cfg))
        txt, ev = evs[q]
        t1 = time.perf_counter()
        if f.get("weighting") == "weighted":
            weights = tuple(extras["weights"])
            ev = dataclasses.replace(
                ev, cfg=dataclasses.replace(cfg, weights=weights)
            )
        ai = T.layer_log_p(ev, "A") if cfg.n_A else None
        org = T.layer_log_p(ev, "O") if cfg.n_O else None
        dec = None
        if cfg.n_P:
            blind = f["verifier"] == "binomial_blind"
            decode = T.decode_blind if blind else T.decode_db
            dec = decode(ev, addresses, p)
        rec = {**base, "cell": f, "n_observed": txt.n}
        rec.update(
            {
                "lam": lam,
                "scored_A": ev.n if cfg.n_A else 0,
                "scored_O": ev.n if cfg.n_O else 0,
                "scored_P": ev.n if cfg.n_P else 0,
                "ai_logp": ai,
                "ai_detect": None if ai is None else ai <= math.log(p.alpha_A),
                "org_logp": org,
                "org_detect": None
                if org is None
                else org <= math.log(p.alpha_O),
            }
        )
        rec.update(
            _private_fields(
                None if dec is None else dec.status,
                None if dec is None else dec.row,
                base["true_record"],
                None if dec is None else dec.log_fa,
                None if dec is None else dec.log_conf,
            )
        )
        rec["timings_ms"] = {"verify": _since(t1)}
        out.append(rec)
    return out


def _since(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1e3, 3)


# --- calibration tasks ---


def _calibration_setup(
    ctx: _Context, arm_name: str, kind: str, i: int
) -> tuple[X.Arm, np.random.Generator, int, PPWParams, T.TournamentConfig]:
    exp = ctx.exp
    arm = exp.arm(arm_name)
    rng = X.trial_rng(
        ctx.spec.run_set_id,
        exp.experiment,
        {"arm": arm_name, "calibration": kind},
        i,
    )
    ks = X.keyset_of(i, exp.keysets)
    return (
        arm,
        rng,
        ks,
        X.params_for(arm, None, arm.hs[0]),
        T.TournamentConfig(*arm.rounds),
    )


def _calibrate_rounds(ctx: _Context, arm_name: str, i: int) -> list[float]:
    arm, rng, ks, p, cfg = _calibration_setup(ctx, arm_name, "weights", i)
    row = int(rng.integers(0, ctx.exp.N))
    addr = int(ctx.addresses(ks)[row])
    keys = ctx.keyring(ks, K.Role.RECIPIENT, "shared")
    text = reweighted_message(
        ctx.bank(arm.bank_classes),
        ctx.exp.calibration.n,
        "owner",
        keys,
        addr,
        p,
        cfg,
        rng,
    )
    ev = T.tournament_evidence(text.tokens, keys, p, cfg)
    bits = T.round_matches(ev, addr)
    return [float(ev.n), *bits.sum(axis=0, dtype=np.int64).tolist()]


def _calibrate_tilt(
    ctx: _Context, arm_name: str, i: int
) -> tuple[list[list[float]], list[list[float]]]:
    arm, rng, ks, p, cfg = _calibration_setup(ctx, arm_name, "tilt", i)
    row = int(rng.integers(0, ctx.exp.N))
    addr = int(ctx.addresses(ks)[row])
    keys = ctx.keyring(ks, K.Role.RECIPIENT, "shared")
    bank = ctx.bank(arm.bank_classes)
    text = R.replay_message(
        bank, ctx.exp.calibration.n, R.Writer("calibration"), p, rng
    )
    tokens = text.tokens
    seen: set[tuple[int, ...]] = set()
    rows_a, rows_b = [], []
    for t in range(p.h, text.n):
        c = tuple(int(v) for v in tokens[t - p.h : t])
        if c in seen:
            continue
        seen.add(c)
        ids, pr = text.block(t)
        sup = pr > 0
        g = T.round_bits(keys, p, cfg, c, ids[sup], addr)
        k = g.sum(axis=0, dtype=np.int64)
        size = cfg.n_rounds + 1
        rows_a.append(
            np.bincount(k, -xlogy(pr[sup], pr[sup]), minlength=size).tolist()
        )
        rows_b.append(np.bincount(k, pr[sup], minlength=size).tolist())
    return rows_a, rows_b


def _run_task(task: tuple) -> tuple[tuple, Any]:
    ctx = _STATE["ctx"]
    kind = task[0]
    if kind == "trial":
        _, u, trial, extras = task
        unit = ctx.units[u]
        if ctx.exp.arm(unit.arm).sampler == "ppw":
            return task[:3], _ppw_trial(ctx, unit, trial)
        return task[:3], _tournament_trial(ctx, unit, trial, extras)
    if kind == "rounds":
        return task, _calibrate_rounds(ctx, task[1], task[2])
    if kind == "tilt":
        return task, _calibrate_tilt(ctx, task[1], task[2])
    raise ValueError(f"unknown task {task!r}")


# --- execution ---


@contextmanager
def _single_threaded_env() -> Iterator[None]:
    old = {k: os.environ.get(k) for k in THREAD_ENV}
    os.environ.update({k: "1" for k in THREAD_ENV})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def execute(
    spec: _Spec, tasks: Sequence[tuple], workers: int
) -> Iterator[tuple[tuple, Any]]:
    """Run tasks in order, in-process (1 worker) or in a spawn pool.

    Pool workers are single-threaded (BLAS/OpenMP env); a worker that dies
    raises `BrokenProcessPool` instead of stalling the cell.

    Args:
        spec: Worker spec (pickled once per worker).
        tasks: Task tuples.
        workers: Processes.

    Yields:
        (task key, result) in task order.
    """
    if not tasks:
        return
    if workers <= 1:
        _init_worker(spec)
        try:
            for task in tasks:
                yield _run_task(task)
        finally:
            _STATE.clear()
        return
    pool = ProcessPoolExecutor(
        min(workers, len(tasks)),
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(spec,),
    )
    try:
        with _single_threaded_env():
            results = pool.map(_run_task, tasks)
        yield from results
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def calibrate(
    spec: _Spec, workers: int
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Compute each arm's calibrated extras (weights, tilt lambdas).

    Returns:
        (arm -> tilt name or 'weights' -> value, metrics).
    """
    exp = spec.exp
    tasks = []
    for arm in exp.arms:
        kinds = ["rounds"] if "weighted" in arm.weightings else []
        kinds += ["tilt"] if arm.sampler == "tilt" else []
        if kinds and len(arm.hs) != 1:
            raise ConfigError(f"arm {arm.name}: calibration needs one h")
        for kind in kinds:
            trials = range(exp.calibration.trials)
            tasks += [(kind, arm.name, i) for i in trials]
    rounds: dict[str, list[list[float]]] = {}
    tilt: dict[str, tuple[list, list]] = {}
    for key, res in execute(spec, tasks, workers):
        if key[0] == "rounds":
            rounds.setdefault(key[1], []).append(res)
        else:
            a, b = tilt.setdefault(key[1], ([], []))
            a.extend(res[0])
            b.extend(res[1])
    extras: dict[str, dict[str, Any]] = {a.name: {} for a in exp.arms}
    metrics: dict[str, Any] = {}
    for name, rows in rounds.items():
        tot = np.sum(rows, axis=0)
        q = tot[1:] / tot[0]
        w = T.quantized_round_weights(q)
        extras[name]["weights"] = list(w)
        metrics[name] = {"match_rates": q.tolist(), "weights": list(w)}
    targets = dict(exp.tilt_targets)
    for name, (a_rows, b_rows) in tilt.items():
        A, B = np.array(a_rows), np.array(b_rows)
        L_ = T.TournamentConfig(*exp.arm(name).rounds).n_rounds
        lams = {k: calibrate_tilt(A, B, L_, v) for k, v in targets.items()}
        if exp.tilt_strong_factor is not None:
            lams["strong"] = exp.tilt_strong_factor * lams["default"]
        extras[name]["lams"] = lams
        metrics[name] = {
            "positions": int(A.shape[0]),
            "lambda": lams,
            "ppl_ratio": {
                k: math.exp(tilt_log_ratio(A, B, L_, v))
                for k, v in lams.items()
            },
        }
    return extras, metrics


def trial_tasks(
    exp: X.ExperimentConfig,
    shard: int,
    num_shards: int,
    extras: Mapping[str, Mapping[str, Any]],
) -> list[tuple]:
    """Return the shard's trial tasks, ordered by (key set, unit, trial).

    Args:
        exp: Experiment config.
        shard: Shard index.
        num_shards: Shards of the stage.
        extras: Calibrated extras per arm.

    Returns:
        ('trial', unit index, trial, extras) tuples.
    """
    tasks = []
    for u, unit in enumerate(X.generation_units(exp)):
        arm = exp.arm(unit.arm)
        extra = {}
        if "weights" in extras.get(arm.name, {}):
            extra["weights"] = extras[arm.name]["weights"]
        if arm.sampler == "tilt":
            extra["lam"] = extras[arm.name]["lams"][unit.gen_dict["tilt"]]
        for trial in X.shard_range(arm.trials_per_cell, shard, num_shards):
            tasks.append(("trial", u, trial, extra))
    return sorted(
        tasks, key=lambda t: (X.keyset_of(t[2], exp.keysets), t[1], t[2])
    )


# --- outputs ---


def _flatten(rec: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in rec.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(_flatten(v, f"{key}."))
        elif isinstance(v, list | tuple):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def _atomic(path: Path, write: Callable[[Path], None]) -> Path:
    tmp = path.with_name(f".{path.name}.tmp")
    write(tmp)
    os.replace(tmp, path)
    return path


def write_records(
    light: Path, records: Sequence[Mapping[str, Any]]
) -> list[Path]:
    """Write records as JSONL and as parquet (nested dicts flattened).

    Args:
        light: Light cell dir.
        records: Per-trial decision records, in final order.

    Returns:
        [jsonl path, parquet path].
    """
    lines = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    jsonl = _atomic(light / RECORDS_JSONL, lambda t: t.write_text(lines))
    flat = [_flatten(r) for r in records]
    cols = list(dict.fromkeys(k for r in flat for k in r))
    table = pa.table({c: [r.get(c) for r in flat] for c in cols})
    parquet = _atomic(
        light / RECORDS_PARQUET,
        lambda t: pq.write_table(table, t, compression="zstd"),
    )
    return [jsonl, parquet]


def _cell_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {}
    for r in records:
        key = json.dumps(r["cell"], sort_keys=True)
        c = counts.setdefault(
            key,
            {
                "n": 0,
                "ai_detect": 0,
                "org_detect": 0,
                "priv_correct": 0,
                "authenticated": 0,
                "likely": 0,
                "misattribution": 0,
            },
        )
        c["n"] += 1
        for k in ("ai_detect", "org_detect", "priv_correct", "misattribution"):
            c[k] += bool(r.get(k))
        c["authenticated"] += r.get("priv_status") == Status.AUTHENTICATED
        c["likely"] += r.get("priv_status") == Status.LIKELY
    return counts


def _entropy_stats(
    arrays: Mapping[str, np.ndarray], src: BankSource, exp: X.ExperimentConfig
) -> dict[str, Any]:
    cls = np.asarray(src.prompt_classes)[
        np.asarray(arrays["prompt_index"], dtype=np.int64)
    ]
    ent = np.asarray(arrays["entropy"])
    groups: dict[str, tuple[str, ...] | None] = {}
    for arm in exp.arms:
        groups[",".join(arm.bank_classes or ("all",))] = arm.bank_classes
        for name, classes in arm.class_banks:
            groups[name] = classes
    out = {}
    for name, classes in groups.items():
        e = ent if classes is None else ent[np.isin(cls, list(classes))]
        out[name] = {
            "rows": int(e.size),
            "mean": float(e.mean()),
            "median": float(np.median(e)),
        }
    return out


def _identity_sha(ident: Mapping[str, Any]) -> str:
    blob = json.dumps(ident, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _load_partial(path: Path, ident_sha: str) -> dict[tuple, list[dict]]:
    """Return finished trials of a partial file with this identity."""
    if not path.is_file():
        return {}
    lines = path.read_text().splitlines()
    try:
        header = json.loads(lines[0]) if lines else {}
    except json.JSONDecodeError:
        header = {}
    if header.get("identity_sha256") != ident_sha:
        logger.warning("{}: other identity; restarting the cell", path)
        path.unlink()
        return {}
    done = {}
    for line in lines[1:]:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            break
        done[tuple(item["task"])] = item["records"]
    keep = [lines[0]] + [
        json.dumps({"task": list(k), "records": v}) for k, v in done.items()
    ]
    _atomic(path, lambda t: t.write_text("\n".join(keep) + "\n"))
    return done


def run_identity(
    cfg: CellConfig,
    exp: X.ExperimentConfig,
    exp_sha: str,
    bank: BankSource,
) -> dict[str, Any]:
    """Everything that changes this cell's records."""
    p = cfg.params
    return {
        "format": FORMAT_VERSION,
        "run_set_id": cfg.run_set_id,
        "experiment": X.to_dict(exp),
        "experiment_sha256": exp_sha,
        "bank_cell": bank.cell,
        "bank_sha256": bank.sha256,
        "shard": p["shard"],
        "num_shards": p["num_shards"],
    }


def _validate(p: Mapping[str, Any]) -> None:
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_replay params missing {missing}")
    for k in ("shard", "num_shards"):
        if isinstance(p[k], bool) or not isinstance(p[k], int):
            raise ConfigError(f"{k} must be an int, got {p[k]!r}")
    if not 0 <= p["shard"] < p["num_shards"]:
        raise ConfigError(f"need 0 <= shard < num_shards, got {p['shard']}")
    w = p.get("workers")
    if w is not None and (
        isinstance(w, bool) or not isinstance(w, int) or w < 1
    ):
        raise ConfigError(f"workers must be an int >= 1, got {w!r}")


def run(cfg: CellConfig) -> None:
    """Run one (experiment, shard) replay cell; records and metrics light.

    Cell params: `PARAMS` plus optional `experiments_dir`
    (`configs/ppw/experiments`) and `workers` (default: the CPUs in this
    process's affinity mask). The bank run-set is looked up next to this
    run-set (`<labdata>/{runs,smoke}/<bank_run_set>/<stage>/<cell>`).

    Raises:
        ConfigError: Bad params or experiment config, a non-replay
            experiment, or a missing, unfinished or inconsistent bank.
    """
    if cfg.paths is None:
        raise ConfigError("ppw_replay needs cell paths")
    p = cfg.params
    _validate(p)
    exp_dir = ROOT / p.get("experiments_dir", EXPERIMENTS_DIR)
    exp, exp_sha = load_experiment(exp_dir / f"{p['experiment']}.yaml")
    if exp.regime != "replay":
        raise ConfigError(f"{exp.experiment} is a {exp.regime} experiment")
    nfs = cfg.paths.cell_nfs
    bank = resolve_bank(
        nfs.parents[3],
        p["bank_run_set"],
        p["bank_stage"],
        p["bank_cell"],
        p["bank_model_key"],
    )
    ident = run_identity(cfg, exp, exp_sha, bank)
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    t0 = time.monotonic()
    arrays = verify_bank(bank)
    logger.info(
        "bank {} verified in {:.1f} s", bank.cell, time.monotonic() - t0
    )
    spec = _Spec(cfg.run_set_id, exp, bank)
    workers = p.get("workers") or len(os.sched_getaffinity(0))
    extras, cal_metrics = calibrate(spec, workers)
    tasks = trial_tasks(exp, p["shard"], p["num_shards"], extras)
    nfs.mkdir(parents=True, exist_ok=True)
    partial = nfs / PARTIAL
    ident_sha = _identity_sha(ident)
    done = _load_partial(partial, ident_sha)
    if not partial.is_file():
        partial.write_text(json.dumps({"identity_sha256": ident_sha}) + "\n")
    todo = [t for t in tasks if t[:3] not in done]
    logger.info(
        "{} shard {}/{}: {} trial tasks ({} resumed), {} workers",
        exp.experiment,
        p["shard"],
        p["num_shards"],
        len(tasks),
        len(tasks) - len(todo),
        workers,
    )
    step = max(1, len(todo) // 20)
    with partial.open("a") as fh:
        for i, (key, recs) in enumerate(execute(spec, todo, workers), 1):
            done[key] = recs
            fh.write(json.dumps({"task": list(key), "records": recs}) + "\n")
            fh.flush()
            if i % step == 0 or i == len(todo):
                logger.info("{} / {} tasks", i, len(todo))
    records = [
        r for t in sorted(done, key=lambda k: (k[1], k[2])) for r in done[t]
    ]
    outputs = write_records(nfs, records)
    counts = _cell_counts(records)
    metrics = {
        "experiment": exp.experiment,
        "table": exp.table,
        "shard": p["shard"],
        "num_shards": p["num_shards"],
        "n_trial_tasks": len(tasks),
        "n_records": len(records),
        "misattributions": sum(bool(r.get("misattribution")) for r in records),
        "cells": counts,
        "calibration": cal_metrics,
        "bank": {
            "cell": bank.cell,
            "hub_id": bank.hub_id,
            "revision": bank.revision,
            "entropy": _entropy_stats(arrays, bank, exp),
        },
        "workers": workers,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [metrics_path, *outputs],
        inputs={
            "experiment_config": str(exp_dir / f"{exp.experiment}.yaml"),
            "experiment_sha256": exp_sha,
            "bank_cell": bank.cell,
            "bank_files": {
                name: {"path": path, "sha256": sha}
                for name, path, sha in bank.arrays
            },
            "bank_meta": {"path": bank.meta_path, "sha256": bank.meta_sha256},
            "model": bank.hub_id,
            "revision": bank.revision,
        },
    )
    partial.unlink()
    logger.info(
        "cell {} done: {} records, {} misattributions",
        cfg.cell_id,
        len(records),
        metrics["misattributions"],
    )
