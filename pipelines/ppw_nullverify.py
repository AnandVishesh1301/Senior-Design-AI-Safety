"""PPW S8 null verification: human-text passages under every null study.

A cell is (experiment, shard): E15 (arms n1-n3 = the draft's PPW null
studies N1-N3) or E24 (tournament null), optionally one `arm`. Passages
are the C4 tables of the prep run-set's nullprep cell (study =
`options.studies[arm]`), their scorer p_hat (and top-64 for match/dual)
the nullscore cells of the same run-set, all resolved through manifests
and sha256-checked. Row i of a (study, L) group is trial i; the shard
takes a contiguous trial range (`experiments.shard_range`) of every
length. Each passage is verified under the recipient owner of key set
`i mod keysets` (`experiments.master_secret(seed)`; shared-key org R,
E = epochs_searched; N synthetic records `pi(i)`) with every verifier of
the arm: `decode.verify_artifact` (PPW) or `realeval.tournament_fields`
(E24). Records follow the shared schema (`scaling.decision_fields`) plus
`invalid` (A29: NaN or positive log bound, a record outside the DB, or
brute force != threshold algorithm) and the brute-force `audit` of a
seeded subsample of `options.audit[arm]` passages per study. A private
authentication on human text is recorded, never raised. Finished
passages go to a partial file; a restarted cell with the same identity
resumes. Workspace notes `20261006_ppw_experiments.md` §3.2, §9 E15, E24,
A28, A29.
"""

from __future__ import annotations

import json
import math
import os
import socket
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from threadpoolctl import threadpool_limits

from pipelines.ppw_nullscore import check_scorer_tokenizer, prep_tables
from pipelines.ppw_replay import (
    _identity_sha,
    _load_partial,
    run_set_dir,
    write_records,
)
from senior_design_ai_safety import ppw_data_io as dio
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw import experiments as X
from senior_design_ai_safety.ppw.codeword import build_synthetic_index
from senior_design_ai_safety.ppw.decode import (
    ScoringInputs,
    org_verifier,
    verify_artifact,
)
from senior_design_ai_safety.ppw.decode_private import (
    DecodeIndex,
    Statistic,
    decode_index,
)
from senior_design_ai_safety.ppw.keys import (
    ROLE_ORG,
    KeyRing,
    OrgMode,
    Role,
    keyset_keyring,
    keyset_org_root,
)
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.realeval import tournament_fields
from senior_design_ai_safety.ppw.scaling import decision_fields
from senior_design_ai_safety.ppw.tournament import TournamentConfig
from senior_design_ai_safety.ppw_experiments_io import load_experiment
from senior_design_ai_safety.ppw_hf_io import ModelEntry, model_entry
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    cell_is_done,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
REGIME = "null"
PARAMS = ("experiment", "shard", "num_shards", "prep_run_set", "model_key")
DEFAULTS: Mapping[str, Any] = {
    "experiments_dir": "configs/ppw/experiments",
    "models_file": "configs/ppw/models.yaml",
    "nullprep_cell": "nullprep/all",
    "nullscore_stage": "nullscore",
    "arm": None,
    "max_trials": None,
    "threads": 1,
    "decode_method": "ta",
}
PARTIAL = "trials.partial.jsonl"
LOG_FIELDS = ("ai_logp", "org_logp", "log_B_FA", "log_B_conf")
LOG_TOL = 1e-9
ALPHAS = (1e-1, 1e-2, 1e-3, 1e-4)


def param(p: Mapping[str, Any], key: str) -> Any:
    """Return a cell param or its default."""
    return p.get(key, DEFAULTS.get(key))


@dataclass(frozen=True)
class ScoreGroup:
    """Scorer arrays of one (study, L) group, indexed by passage row.

    Attributes:
        p_obs: (n, L) p_hat of the observed tokens.
        topk_ids: (n, L, k) candidate ids, or None.
        topk_probs: (n, L, k) their probabilities, or None.
        sources: Score cell dir -> output sha256s used.
    """

    p_obs: np.ndarray
    topk_ids: np.ndarray | None
    topk_probs: np.ndarray | None
    sources: Mapping[str, Mapping[str, str]]


def _outputs(cell_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    man = json.loads((cell_dir / MANIFEST).read_text())
    rel = {}
    for o in man["outputs"]:
        path = Path(o["path"])
        key = f"{path.parent.name}/{path.name}"
        rel[key] = o
    return man, rel


def score_group(
    score_dirs: Sequence[Path],
    study: str,
    length: int,
    table_sha: str,
    n_rows: int,
    topk: bool,
    entry: ModelEntry,
) -> ScoreGroup:
    """Assemble one group's scorer arrays from every done nullscore cell.

    Args:
        score_dirs: Nullscore cell dirs of the prep run-set.
        study: Study name (N1, ..., E24).
        length: Passage length L.
        table_sha: sha256 of the study's passage table.
        n_rows: Rows needed (0..n_rows-1).
        topk: Whether top-k candidates are needed.
        entry: Expected scorer.

    Returns:
        The group arrays (rows in order).

    Raises:
        ConfigError: A row is missing, scored twice, or a needed array
            is absent or unreadable here.
        ArtifactMismatchError: A score cell used another passage table
            or another scorer.
    """
    name = f"{study}_L{length}"
    arrays: dict[str, list[np.ndarray]] = defaultdict(list)
    sources: dict[str, dict[str, str]] = {}
    for d in score_dirs:
        man, outs = _outputs(d)
        ident = man["run_identity"]
        if study not in ident.get("studies", ()):
            continue
        if ident["tables_sha256"].get(study) != table_sha:
            raise dio.ArtifactMismatchError(
                f"{d}: scored another {study} passage table"
            )
        model = ident["model"]
        if (model["hub_id"], model["revision"]) != (
            entry.hub_id,
            entry.revision,
        ):
            raise dio.ArtifactMismatchError(f"{d}: scorer {model['hub_id']}")
        keys = ["row", "p_obs"] + (["topk_ids", "topk_probs"] if topk else [])
        used = {}
        for key in keys:
            out = outs.get(f"{name}/{key}.npy")
            if out is None:
                raise ConfigError(f"{d}: no {name}/{key}.npy")
            path = Path(out["path"])
            if not path.is_file():
                raise ConfigError(f"{path} ({out['location']}) not readable")
            arrays[key].append(dio.load_npy(path, out["sha256"]))
            used[key] = out["sha256"]
        sources[str(d)] = used
    if not arrays["row"]:
        raise ConfigError(f"no nullscore cell scored {name}")
    rows = np.concatenate([np.asarray(r) for r in arrays["row"]])
    order = np.argsort(rows, kind="stable")
    if not np.array_equal(rows[order][:n_rows], np.arange(n_rows)) or (
        np.unique(rows).size != rows.size
    ):
        raise ConfigError(f"{name}: scored rows do not cover 0..{n_rows - 1}")

    def cat(key: str) -> np.ndarray | None:
        if key not in arrays:
            return None
        return np.concatenate([np.asarray(a) for a in arrays[key]])[order]

    p_obs = cat("p_obs")
    if p_obs.shape[1] != length:
        raise dio.ArtifactMismatchError(f"{name}: p_obs width != {length}")
    return ScoreGroup(p_obs, cat("topk_ids"), cat("topk_probs"), sources)


def audit_set(
    run_set_id: str,
    experiment: str,
    study: str,
    lengths: Sequence[int],
    n_trials: int,
    k: int,
) -> frozenset[tuple[int, int]]:
    """Seeded subsample of k (L, row) passages of a study (shard-free).

    Returns:
        The audited (L, row) pairs.
    """
    if k <= 0:
        return frozenset()
    pairs = [(L, r) for L in lengths for r in range(n_trials)]
    rng = X.trial_rng(run_set_id, experiment, {"audit": study}, 0)
    pick = rng.choice(len(pairs), size=min(k, len(pairs)), replace=False)
    return frozenset(pairs[i] for i in pick)


def invalid_reason(fields: Mapping[str, Any], n_records: int) -> str | None:
    """A29 checks on one decision: NaN/positive log bounds, DB range."""
    for name in LOG_FIELDS:
        v = fields.get(name)
        if v is not None and (math.isnan(v) or v > LOG_TOL):
            return f"bad {name}={v}"
    row = fields.get("priv_record")
    if row is not None and not 0 <= row < n_records:
        return f"record {row} outside the DB"
    return None


def _same_decision(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    keys = ("priv_status", "priv_record", "priv_nonces")
    if any(a.get(k) != b.get(k) for k in keys):
        return False
    for k in ("log_B_FA", "log_B_conf"):
        x, y = a.get(k), b.get(k)
        if (x is None) != (y is None):
            return False
        if x is not None and not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


@dataclass
class _Keyset:
    keys: KeyRing
    org: Any
    index: DecodeIndex | None
    addresses: np.ndarray


def _keyset(
    master: bytes, ks: int, p: PPWParams, n_records: int, ppw: bool
) -> _Keyset:
    keys = keyset_keyring(master, ks, Role.RECIPIENT)
    org = org_verifier(
        OrgMode.SHARED,
        keyset_org_root(master, ks, ROLE_ORG[Role.RECIPIENT]),
        list(range(p.epochs_searched)),
    )
    idx, _ = build_synthetic_index(keys, p, n_records)
    dix = decode_index(idx, p) if ppw else None
    return _Keyset(keys, org, dix, idx.addresses)


def _scoring(
    group: ScoreGroup, row: int, statistic: str
) -> list[ScoringInputs] | None:
    if statistic == "text":
        return None
    if statistic == "lr":
        return [ScoringInputs(np.asarray(group.p_obs[row]))]
    return [
        ScoringInputs(
            np.asarray(group.p_obs[row]),
            np.asarray(group.topk_ids[row]),
            np.asarray(group.topk_probs[row]),
        )
    ]


def verify_passage(
    tokens: Sequence[int],
    ks: _Keyset,
    p: PPWParams,
    statistic: str,
    group: ScoreGroup | None,
    row: int,
    *,
    tournament: TournamentConfig | None,
    n_records: int,
    special: frozenset[int],
    method: str,
    audit: bool,
) -> dict[str, Any]:
    """Decision fields of one passage under one verifier (+ A29 checks).

    Returns:
        `scaling.decision_fields` (or `realeval.tournament_fields`) plus
        `invalid`, `invalid_reason`, `audit` and `audit_agree`.
    """
    if tournament is not None:
        fields = tournament_fields(
            tokens,
            ks.keys,
            p,
            tournament,
            ks.addresses,
            None,
            None,
            special_ids=special,
        )
        agree = None
    else:

        def run(m: str) -> dict[str, Any]:
            res = verify_artifact(
                [tokens],
                ks.keys,
                p,
                statistic,
                scoring=_scoring(group, row, statistic),
                index=ks.index,
                org=ks.org,
                special_ids=special,
                method=m,
            )
            return decision_fields(res, None, p.K)

        fields = run(method)
        agree = _same_decision(fields, run("bruteforce")) if audit else None
    reason = invalid_reason(fields, n_records)
    if agree is False:
        reason = reason or "brute force disagrees with the threshold algorithm"
    return {
        **fields,
        "invalid": reason is not None,
        "invalid_reason": reason,
        "audit": audit,
        "audit_agree": agree,
    }


def _arm_params(exp: X.ExperimentConfig, arm: X.Arm) -> PPWParams:
    cw = arm.codewords[0] if arm.codewords else None
    if len(arm.codewords) > 1 or len(arm.hs) != 1:
        raise ConfigError(f"{exp.experiment}/{arm.name}: one codeword and h")
    return X.params_for(arm, cw, arm.hs[0])


def _study_of(exp: X.ExperimentConfig, arm: X.Arm) -> tuple[str, int]:
    opts = exp.options
    studies, audits = opts.get("studies") or {}, opts.get("audit") or {}
    if arm.name not in studies:
        raise ConfigError(f"{exp.experiment}: options.studies lacks {arm.name}")
    return str(studies[arm.name]), int(audits.get(arm.name, 0))


def _validate(p: Mapping[str, Any]) -> None:
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_nullverify params missing {missing}")
    try:
        X.shard_range(1, int(p["shard"]), int(p["num_shards"]))
    except X.ExperimentConfigError as err:
        raise ConfigError(str(err)) from err
    if param(p, "decode_method") not in ("ta", "bruteforce"):
        raise ConfigError("decode_method must be 'ta' or 'bruteforce'")


@dataclass(frozen=True)
class _ArmInputs:
    arm: X.Arm
    params: PPWParams
    study: str
    audit: int
    n_trials: int
    passages: Mapping[int, dio.PassageSet]
    scores: Mapping[int, ScoreGroup | None]


def resolve_inputs(
    exp: X.ExperimentConfig,
    arms: Sequence[X.Arm],
    prep_dir: Path,
    entry: ModelEntry,
    p: Mapping[str, Any],
) -> tuple[list[_ArmInputs], dict[str, Any]]:
    """Resolve passages and scores of every arm; return them and inputs.

    Raises:
        ConfigError: Missing or unfinished prep cells, too few passages.
        ArtifactMismatchError: Tokenizer, table or scorer mismatch.
    """
    nullprep = prep_dir / param(p, "nullprep_cell")
    studies = [_study_of(exp, a)[0] for a in arms]
    man, tables = prep_tables(nullprep, p["prep_run_set"], studies)
    check_scorer_tokenizer(entry, man)
    stage = prep_dir / param(p, "nullscore_stage")
    if not stage.is_dir():
        raise ConfigError(f"{stage}: no nullscore stage")
    score_dirs = sorted(d for d in stage.iterdir() if cell_is_done(d))
    out, inputs = [], {"nullprep": str(nullprep), "tables": {}, "scores": {}}
    for arm in arms:
        study, audit = _study_of(exp, arm)
        path, sha = tables[study]
        inputs["tables"][study] = {"path": str(path), "sha256": sha}
        sets = {s.length: s for s in dio.read_passage_table(path, sha)}
        n = arm.trials_per_cell
        if param(p, "max_trials") is not None:
            n = min(n, int(param(p, "max_trials")))
        need_scores = any(v != "text" for v in arm.verifiers) and (
            arm.sampler == "ppw"
        )
        topk = bool({"match", "dual"} & set(arm.verifiers))
        scores: dict[int, ScoreGroup | None] = {}
        for L in arm.lengths:
            if L not in sets or len(sets[L].files) < n:
                raise ConfigError(f"{study} L={L}: fewer than {n} passages")
            scores[L] = None
            if need_scores:
                scores[L] = score_group(
                    score_dirs, study, L, sha, n, topk, entry
                )
                inputs["scores"][f"{study}_L{L}"] = scores[L].sources
        out.append(
            _ArmInputs(
                arm, _arm_params(exp, arm), study, audit, n, sets, scores
            )
        )
    return out, inputs


def run_identity(
    cfg: CellConfig,
    exp: X.ExperimentConfig,
    exp_sha: str,
    entry: ModelEntry,
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    """Everything that changes this cell's records."""
    p = cfg.params
    return {
        "stage": "nullverify",
        "run_set_id": cfg.run_set_id,
        "experiment": X.to_dict(exp),
        "experiment_sha256": exp_sha,
        "scorer": {"hub_id": entry.hub_id, "revision": entry.revision},
        "special_ids": sorted(entry.eos_ids),
        "inputs": inputs,
        **{k: param(p, k) for k in (*PARAMS, *DEFAULTS) if k != "threads"},
    }


def tail_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Light per-cell counts: tails per layer and level, statuses, audits."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        c = r["cell"]
        groups[f"{c['study']}/{c['verifier']}/L{c['n']}"].append(r)
    out = {}
    for key, rows in sorted(groups.items()):
        s: dict[str, Any] = {"n": len(rows)}
        for layer, fld in (("ai", "ai_logp"), ("org", "org_logp")):
            vals = [r[fld] for r in rows if r.get(fld) is not None]
            s[layer] = {
                str(a): sum(v <= math.log(a) for v in vals) for a in ALPHAS
            }
        fa = [r["log_B_FA"] for r in rows if r.get("log_B_FA") is not None]
        s["priv_fa"] = {
            str(a): sum(v <= math.log(a) for v in fa) for a in ALPHAS
        }
        status = [str(r.get("priv_status")).lower() for r in rows]
        s["authenticated"] = status.count("authenticated")
        s["likely"] = status.count("likely")
        s["invalid"] = sum(bool(r["invalid"]) for r in rows)
        s["audited"] = sum(bool(r["audit"]) for r in rows)
        s["audit_disagree"] = sum(r["audit_agree"] is False for r in rows)
        out[key] = s
    return out


def run(cfg: CellConfig) -> None:
    """Verify one (experiment, shard) of the null studies; manifest last.

    Cell params: `PARAMS` plus `DEFAULTS` overrides. `prep_run_set` is
    resolved next to this run-set (`<labdata>/{runs,smoke}/<id>`).

    Raises:
        ConfigError: Bad params, a non-null experiment, missing inputs.
        ArtifactMismatchError: Inputs disagree with each other.
    """
    if cfg.paths is None:
        raise ConfigError("ppw_nullverify needs cell paths")
    p = cfg.params
    _validate(p)
    exp_dir = ROOT / param(p, "experiments_dir")
    exp, exp_sha = load_experiment(exp_dir / f"{p['experiment']}.yaml")
    if exp.regime != REGIME:
        raise ConfigError(f"{exp.experiment} is a {exp.regime} experiment")
    arms = list(exp.arms)
    if param(p, "arm") is not None:
        arms = [exp.arm(param(p, "arm"))]
    entry = model_entry(ROOT / param(p, "models_file"), p["model_key"])
    nfs = cfg.paths.cell_nfs
    prep_dir = run_set_dir(nfs.parents[3], p["prep_run_set"])
    arm_inputs, inputs = resolve_inputs(exp, arms, prep_dir, entry, p)
    ident = run_identity(cfg, exp, exp_sha, entry, inputs)
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    nfs.mkdir(parents=True, exist_ok=True)
    partial = nfs / PARTIAL
    ident_sha = _identity_sha(ident)
    done = _load_partial(partial, ident_sha)
    if not partial.is_file():
        partial.write_text(json.dumps({"identity_sha256": ident_sha}) + "\n")
    master = X.master_secret(exp.seed)
    special = frozenset(entry.eos_ids)
    method = param(p, "decode_method")
    factors = {
        (c.arm, c.factors["n"], c.factors["verifier"]): c.factors
        for c in X.cells(exp)
    }
    t0 = time.monotonic()
    load0 = os.getloadavg()
    with (
        threadpool_limits(limits=int(param(p, "threads"))),
        partial.open("a") as fh,
    ):
        for ai in arm_inputs:
            done.update(
                _verify_arm(
                    cfg, exp, ai, master, special, method, factors, done, fh
                )
            )
    records = [r for key in sorted(done) for r in done[key]]
    outputs = write_records(nfs, records)
    metrics = {
        "experiment": exp.experiment,
        "arms": [a.arm.name for a in arm_inputs],
        "shard": p["shard"],
        "num_shards": p["num_shards"],
        "n_records": len(records),
        "authenticated": sum(
            str(r.get("priv_status")).lower() == "authenticated"
            for r in records
        ),
        "invalid": sum(bool(r["invalid"]) for r in records),
        "groups": tail_summary(records),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "threads": param(p, "threads"),
        "loadavg_start": load0,
        "loadavg_end": os.getloadavg(),
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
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
            "models_sha256": sha256_file(ROOT / param(p, "models_file")),
            "scorer": entry.hub_id,
            "revision": entry.revision,
            **inputs,
        },
    )
    partial.unlink()
    logger.info(
        "cell {} done: {} records, {} authenticated, {} invalid",
        cfg.cell_id,
        len(records),
        metrics["authenticated"],
        metrics["invalid"],
    )


def _verify_arm(
    cfg: CellConfig,
    exp: X.ExperimentConfig,
    ai: _ArmInputs,
    master: bytes,
    special: frozenset[int],
    method: str,
    factors: Mapping[tuple[str, int, str], Mapping[str, Any]],
    done: Mapping[tuple, list[dict[str, Any]]],
    fh: Any,
) -> dict[tuple, list[dict[str, Any]]]:
    p = cfg.params
    arm = ai.arm
    tour = None
    if arm.rounds is not None:
        tour = TournamentConfig(*arm.rounds)
    audits = audit_set(
        cfg.run_set_id,
        exp.experiment,
        ai.study,
        arm.lengths,
        ai.n_trials,
        ai.audit,
    )
    rows = X.shard_range(ai.n_trials, int(p["shard"]), int(p["num_shards"]))
    by_ks: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for L in arm.lengths:
        for r in rows:
            if (arm.name, L, r) not in done:
                by_ks[X.keyset_of(r, exp.keysets)].append((L, r))
    new: dict[tuple, list[dict[str, Any]]] = {}
    for ks in sorted(by_ks):
        setup = _keyset(master, ks, ai.params, exp.N, tour is None)
        for L, r in by_ks[ks]:
            ps = ai.passages[L]
            tokens = [int(x) for x in ps.token_ids[r]]
            recs = []
            for ver in arm.verifiers:
                stat = None if tour is not None else Statistic(ver).value
                fields = verify_passage(
                    tokens,
                    setup,
                    ai.params,
                    stat,
                    ai.scores[L],
                    r,
                    tournament=tour,
                    n_records=exp.N,
                    special=special,
                    method=method,
                    audit=(L, r) in audits and tour is None,
                )
                recs.append(
                    {
                        "experiment": exp.experiment,
                        "regime": REGIME,
                        "cell": {
                            **factors[(arm.name, L, ver)],
                            "study": ai.study,
                        },
                        "trial": r,
                        "keyset": ks,
                        "true_record": None,
                        "nonce_P": None,
                        "nonce_O": None,
                        "n_tokens": L,
                        "n_observed": L,
                        "passage_url": ps.urls[r],
                        "scan": False,
                        **fields,
                    }
                )
            key = (arm.name, L, r)
            new[key] = recs
            fh.write(json.dumps({"task": list(key), "records": recs}) + "\n")
            fh.flush()
        logger.info("{}/{} keyset {} done", exp.experiment, arm.name, ks)
    return new
