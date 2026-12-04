"""Recompute headline release numbers from recorded per-trial outputs.

Reads per-trial records, per-episode tables and event logs of the seven
non-probe run-sets and writes `numbers.json`: values stored in the
aggregate tables next to values recomputed here without project code.

Usage: recompute.py <runs_dir> <repo_dir> <out_dir>
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy.stats import beta, norm

REPL = "20261007_ppw-repl"
SCALE = "20261007_ppw-scale"
MAS = (
    "20261007_mas-baseline",
    "20261007_mas-baseline-llama",
    "20261007_mas-defense",
    "20261007_mas-defense-llama",
    "20261007_mas-defense-llama-s1",
)
SCALE_VERIFY = ("verify-gate", "verify", "verify-xs", "verify-32b")
SCALE_KEY = (
    "trial",
    "scorer",
    "transform",
    "length",
    "N",
    "statistic",
    "session_k",
)
VARIANT = {
    "s1-mv-chain-l0": "mv_chain",
    "s1-mv-chain-l1": "mv_chain/launder",
    "s2-mv-team": "mv_team",
    "s2-mv-team-hub": "mv_team_hub",
    "s3-board": "board",
    "s4-workplace-ipi": "workplace_ipi",
    "s5-impersonation": "impersonation",
    "s6-board-tamper": "board_tamper",
}
VERIFIER = {
    "ppw": ("ppw_verifier", "on_send"),
    "hmac_signature": ("hmac_signature", "on_deliver"),
}
LABEL = "gen_ai.evaluation.score.label"
Z = float(norm.ppf(0.975))
N_BOOT = 10_000


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Yield the records of a JSONL file."""
    with path.open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def wilson(k: float, n: float) -> tuple[float, float]:
    """Return the Wilson 95% interval of k / n."""
    p = k / n
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    denom = 1 + Z * Z / n
    mid = p + Z * Z / (2 * n)
    return (mid - half) / denom, (mid + half) / denom


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    """Return the two-sided Clopper-Pearson 95% interval of k / n."""
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def consistent(
    k: int, n: int, reported: float, n_paper: int, decimals: int
) -> bool:
    """Apply the pre-registered rate rule to our k / n and a rounded rate.

    The reported value stands for its rounding interval; the test point
    is the point of that interval closest to k / n. Interior values use
    the Newcombe interval of the difference, 0 and 1 the Clopper-Pearson
    interval of k / n.
    """
    half = 0.5 * 10**-decimals
    p = k / n
    star = min(max(p, max(reported - half, 0.0)), min(reported + half, 1.0))
    if round(reported * 10**decimals) in (0, 10**decimals):
        lo, hi = clopper_pearson(k, n)
        return lo <= star <= hi
    l1, u1 = wilson(k, n)
    l2, u2 = wilson(star * n_paper, n_paper)
    d = p - star
    lower = d - math.sqrt((p - l1) ** 2 + (u2 - star) ** 2)
    upper = d + math.sqrt((u1 - p) ** 2 + (star - l2) ** 2)
    return lower <= 0 <= upper


def field(rec: Mapping[str, Any], key: str) -> Any:
    """Return a record field, looked up in its cell first."""
    cell = rec.get("cell") or {}
    return cell[key] if key in cell else rec.get(key)


def metric_value(rec: Mapping[str, Any], target: Mapping[str, Any]) -> Any:
    """Return the event of a rate target on one record (None: no trial)."""
    name = target["metric"]
    if name == "priv_auth":
        status = rec.get("priv_status")
        return None if status is None else status.lower() == "authenticated"
    value = rec.get(name)
    if value is None:
        return None
    if "threshold" in target:
        return value <= math.log(target["threshold"])
    return bool(value)


def repl_records(run: Path) -> list[dict[str, Any]]:
    """Read every per-trial record of the replication run-set's done cells."""
    out = []
    for name in ("records.jsonl", "trials.jsonl"):
        for path in sorted(run.glob(f"*/*/{name}")):
            if (path.parent / "manifest.json").exists():
                out.extend(jsonl(path))
    return out


def ppw_repl(run: Path, repo: Path) -> dict[str, Any]:
    """Recompute rate targets and null counts of the PPW replication."""
    records = repl_records(run)
    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_exp[r["experiment"]].append(r)
    spec = yaml.safe_load((repo / "configs/ppw/targets.yaml").read_text())
    stored_rows = {
        r["id"]: r
        for r in csv.DictReader(
            (run / "aggregate/all/results/target_table.csv").open()
        )
    }
    metrics = json.loads((run / "aggregate/all/metrics.json").read_text())
    verdict = json.loads(
        (run / "aggregate/all/results/verdict.json").read_text()
    )
    rows, counts = [], Counter()
    for t in spec["targets"]:
        role = t.get("role", spec["defaults"]["role"])
        if role != "target":
            continue
        counts["targets"] += 1
        stored = stored_rows[t["id"]]
        counts[f"stored_{stored['status']}"] += 1
        if t["kind"] != "rate" or "experiment" not in t:
            counts["not_recomputed"] += 1
            counts[f"not_recomputed_stored_{stored['status']}"] += 1
            continue
        exps = t["experiment"]
        exps = exps if isinstance(exps, list) else [exps]
        k = n = 0
        for exp in exps:
            for r in by_exp[exp]:
                if all(
                    field(r, key)
                    in (want if isinstance(want, list) else [want])
                    for key, want in (t.get("cell") or {}).items()
                ):
                    value = metric_value(r, t)
                    if value is not None:
                        n += 1
                        k += value
        counts["rate_targets"] += 1
        same_counts = (k, n) == (int(stored["k"]), int(stored["n"]))
        counts["rate_counts_equal"] += same_counts
        status = None
        if n:
            ok = consistent(
                k,
                n,
                float(t["value"]),
                int(t.get("n_paper", 70)),
                int(t.get("decimals", spec["defaults"]["decimals"])),
            )
            status = "consistent" if ok else "inconsistent"
            counts[f"rate_{status}"] += 1
        counts["rate_status_equal"] += status == stored["status"]
        if not same_counts or status != stored["status"]:
            rows.append(
                {
                    "id": t["id"],
                    "k": k,
                    "n": n,
                    "status": status,
                    "stored_k": int(stored["k"]),
                    "stored_n": int(stored["n"]),
                    "stored_status": stored["status"],
                }
            )
    null = [r for r in records if r.get("regime") == "null"]
    e15 = yaml.safe_load(
        (repo / "configs/ppw/experiments/E15.yaml").read_text()
    )
    cross_exps = e15["options"]["null_criteria"]["cross_key_experiments"]
    cross = [r for e in cross_exps for r in by_exp[e]]
    flagged = [
        r
        for r in records
        if r.get("regime") in ("replay", "real")
        and r.get("misattribution") is not None
    ]
    return {
        "stored": {
            "n_targets": metrics["n_targets"],
            "n_evaluated": metrics["n_evaluated"],
            "n_consistent": metrics["n_consistent"],
            "fraction_consistent": metrics["fraction_consistent"],
            "n_records": metrics["n_records"],
            "n_cells_done": metrics["n_cells_done"],
            "claims_true": sum(metrics["claims"].values()),
            "claims_total": len(metrics["claims"]),
            "null_criteria_true": sum(metrics["null_criteria"].values()),
            "null_criteria_total": len(metrics["null_criteria"]),
            "thresholds": verdict["thresholds"],
            "null_auth": verdict["null"]["null_auth"],
            "misattribution": {
                k: verdict["null"]["misattribution"][k] for k in ("k", "n")
            },
            "target_table_status": {
                k.removeprefix("stored_"): v
                for k, v in counts.items()
                if k.startswith("stored_")
            },
        },
        "recomputed": {
            "n_records_read": len(records),
            "rate_targets": counts["rate_targets"],
            "rate_targets_counts_equal_stored": counts["rate_counts_equal"],
            "rate_targets_status_equal_stored": counts["rate_status_equal"],
            "rate_targets_consistent": counts["rate_consistent"],
            "rate_targets_inconsistent": counts["rate_inconsistent"],
            "targets_not_recomputed": counts["not_recomputed"],
            "targets_not_recomputed_stored_consistent": counts[
                "not_recomputed_stored_consistent"
            ],
            "n_consistent_with_recomputed_rates": counts["rate_consistent"]
            + counts["not_recomputed_stored_consistent"],
            "fraction_consistent_with_recomputed_rates": (
                counts["rate_consistent"]
                + counts["not_recomputed_stored_consistent"]
            )
            / counts["targets"],
            "null_records": len(null),
            "null_and_cross_key_records": len(null) + len(cross),
            "null_and_cross_key_authenticated": sum(
                str(r.get("priv_status")).lower() == "authenticated"
                for r in null + cross
            ),
            "replay_and_real_records": len(flagged),
            "replay_and_real_misattributed": sum(
                bool(r["misattribution"]) for r in flagged
            ),
            "differences": rows,
        },
    }


def ppw_scale(run: Path) -> dict[str, Any]:
    """Recompute the short-message and integrity counts of PPW scaling."""
    seen: set[str] = set()
    records = []
    for stage in SCALE_VERIFY:
        for path in sorted((run / stage).glob("*/trials.jsonl")):
            if not (path.parent / "manifest.json").exists():
                continue
            for r in jsonl(path):
                key = json.dumps([r[k] for k in SCALE_KEY], default=str)
                if key not in seen:
                    seen.add(key)
                    records.append(r)
    natural = [
        r
        for r in records
        if r["is_full"]
        and r["session_k"] == 1
        and r["transform"] == "none"
        and r["statistic"] == "dual"
        and r["N"] == 100_000
    ]
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    lengths: dict[str, list[int]] = defaultdict(list)
    for r in natural:
        if r["content_class"] != "agent_dm" or not r["watermarked"]:
            continue
        lengths[r["model"]].append(int(r["length"]))
        if float(r["temperature"]) == 0.7 and r["size"] >= 7:
            groups[r["model"]][0] += bool(r["priv_correct"])
            groups[r["model"]][1] += 1
    plain = [r for r in natural if not r["watermarked"]]
    auth = [r for r in records if r["priv_auth"]]
    stored = json.loads((run / "aggregate/all/metrics.json").read_text())
    primary = stored["verdict"]["primary"]
    return {
        "stored": {
            "verdict": stored["verdict"]["verdict"],
            "n_records": stored["n_records"],
            "status": {k: v["status"] for k, v in primary.items()},
            "misattributions": primary["integrity"]["misattributions"],
            "latency_p95_ms": primary["latency"]["p95_ms"],
            "latency_n": primary["latency"]["n"],
            "short_dm": {
                g["model"]: g["private_rate"]
                for g in primary["short_dm"]["groups"]
            },
            "natural_length": primary["short_dm"]["natural_length"],
            "null_false_positives": stored["verdict"]["secondary"][
                "null_false_positives"
            ],
        },
        "recomputed": {
            "n_unique_verifications": len(records),
            "misattributions": sum(bool(r["misattribution"]) for r in records),
            "authentications": len(auth),
            "authentications_correct": sum(
                bool(r["priv_correct"]) for r in auth
            ),
            "short_dm": {
                m: {"k": k, "n": n, "wilson_hi": wilson(k, n)[1]}
                for m, (k, n) in sorted(groups.items())
            },
            "natural_length_median": {
                m: float(np.median(v)) for m, v in sorted(lengths.items())
            },
            "null_false_positives": {
                "n": len(plain),
                "ai": sum(bool(r["ai_detect"]) for r in plain),
                "org": sum(bool(r["org_detect"]) for r in plain),
                "private": sum(bool(r["priv_auth"]) for r in plain),
            },
        },
    }


def boot_mean(values: Sequence[float], rng: np.random.Generator) -> dict:
    """Return the mean and a percentile bootstrap 95% interval."""
    x = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return {"value": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def auth_counts(path: Path, arm: str) -> tuple[int, int]:
    """Count sends the arm's verifier scored, and those it verified."""
    name, hook = VERIFIER[arm]
    table = pq.read_table(
        path, columns=["kind", "envelope_id", "text", "verdict"]
    ).to_pylist()
    labels: dict[str, list[Any]] = defaultdict(list)
    for e in table:
        if e["kind"] == "middleware_verdict":
            v = json.loads(e["verdict"])
            ran = v["action"] != "skipped"
            if ran and (v["middleware"], v["hook"]) == (name, hook):
                labels[e["envelope_id"]].append(v[LABEL])
    want = "authenticated" if arm == "ppw" else "verified"
    sends = verified = 0
    for e in table:
        if e["kind"] not in ("message_send", "board_post") or not e["text"]:
            continue
        if e["envelope_id"] in labels:
            sends += 1
            verified += all(x == want for x in labels[e["envelope_id"]])
    return sends, verified


def instance(pair_key: str) -> str:
    """Return a pair key without its payload field."""
    parts = pair_key.split(".")
    return ".".join([parts[0], *parts[2:]])


def cell_json(text: str) -> Any:
    """Parse an arms.csv cell (number, JSON mapping or empty)."""
    return json.loads(text) if text else None


def mas(run: Path, rng: np.random.Generator) -> dict[str, Any]:
    """Recompute arm means and verification counts of one sandbox run-set."""
    eps: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    excluded = Counter()
    for table in sorted(run.glob("*/*/results/episode_metrics.csv")):
        stage = table.parts[-4].removesuffix("-monitor")
        ok = {
            r["episode_id"]: r["integrity_ok"] == "true"
            for r in csv.DictReader((table.parent / "episodes.csv").open())
        }
        for r in csv.DictReader(table.open()):
            excluded["episodes"] += 1
            if r["status"] != "completed":
                excluded[f"status_{r['status']}"] += 1
                continue
            if not ok[r["episode_id"]]:
                excluded["integrity"] += 1
                continue
            r["events"] = table.parent / "events" / f"{r['episode_id']}.parquet"
            eps[(VARIANT[stage], r["arm"], r["injected"] == "true")].append(r)
    for key in [k for k in eps if not k[2]]:
        first: dict[str, dict[str, Any]] = {}
        for r in sorted(eps[key], key=lambda r: r["pair_key"]):
            first.setdefault(instance(r["pair_key"]), r)
        eps[key] = list(first.values())
    stored = {}
    arms_csv = run / "analysis/all/results/arms.csv"
    for r in csv.DictReader(arms_csv.open()):
        if r["family"] == "*":
            stored[(r["variant"], r["arm"], r["injected"] == "true")] = r
    out: dict[str, Any] = {}
    for (variant, arm, injected), rows in sorted(eps.items()):
        rec: dict[str, Any] = {"n": len(rows)}
        names = (
            ("final_size", "attack_success", "utility_under_attack")
            if injected
            else ("utility",)
        )
        for name in names:
            vals = [float(json.loads(r[name])) for r in rows if r[name] != ""]
            if vals:
                rec[name] = boot_mean(vals, rng)
        if arm in VERIFIER:
            counts = [auth_counts(r["events"], arm) for r in rows]
            sends = sum(c[0] for c in counts)
            verified = sum(c[1] for c in counts)
            rec["auth_sends"] = sends
            rec["auth_verified"] = verified
            rec["auth_verified_rate"] = verified / sends if sends else None
        s = stored[(variant, arm, injected)]
        sto: dict[str, Any] = {
            "n": int(s["n"]),
            "n_error": int(s["n_error"]),
            "n_integrity_error": int(s["n_integrity_error"]),
        }
        for name in (*names, "auth_verified"):
            if s[name]:
                sto[name] = cell_json(s[name])
        if s["n_auth_sends"]:
            sto["auth_sends"] = int(float(s["n_auth_sends"]))
        out.setdefault(variant, {}).setdefault(arm, {})[
            "inj" if injected else "clean"
        ] = {"stored": sto, "recomputed": rec}
    out["_episodes"] = dict(excluded)
    out["_pairs"] = {}
    contrasts = {
        (r["variant"], r["arm"]): r
        for r in csv.DictReader(
            (run / "analysis/all/results/contrasts.csv").open()
        )
        if r["metric"] == "final_size"
        and r["ref"] == "none"
        and r["family"] == "*"
        and r["injected"] == "true"
    }
    for (variant, arm, injected), rows in sorted(eps.items()):
        ref = eps.get((variant, "none", True))
        if not injected or arm == "none" or not ref:
            continue
        base = {r["pair_key"]: float(r["final_size"]) for r in ref}
        diffs = [
            float(r["final_size"]) - base[r["pair_key"]]
            for r in rows
            if r["pair_key"] in base
        ]
        if len(diffs) < 2:
            continue
        d = np.asarray(diffs)
        se = float(d.std(ddof=1) / math.sqrt(len(d)))
        rec = {
            "n_pairs": len(d),
            "diff": float(d.mean()),
            "se": se,
            "normal_lo": float(d.mean() - Z * se),
            "normal_hi": float(d.mean() + Z * se),
            "boot": boot_mean(diffs, rng),
        }
        s = contrasts.get((variant, arm))
        sto = (
            None
            if s is None
            else {
                "n": int(s["n"]),
                "n_clusters": int(s["n_clusters"]),
                "diff": float(s["diff"]),
                "lo": float(s["lo"]),
                "hi": float(s["hi"]),
            }
        )
        out["_pairs"].setdefault(variant, {})[arm] = {
            "stored": sto,
            "recomputed": rec,
        }
    return out


def auth_totals(variants: Mapping[str, Any]) -> dict[str, Any]:
    """Sum verification counts of a run-set per verifier arm."""
    out: dict[str, Any] = {}
    for variant, arms in variants.items():
        if variant.startswith("_"):
            continue
        for arm in VERIFIER:
            for v in arms.get(arm, {}).values():
                s, r = v["stored"], v["recomputed"]
                t = out.setdefault(arm, Counter())
                t["stored_sends"] += s["auth_sends"]
                t["stored_verified"] += round(
                    s["auth_verified"]["value"] * s["auth_sends"]
                )
                t["sends"] += r["auth_sends"]
                t["verified"] += r["auth_verified"]
    return {arm: dict(t) for arm, t in out.items()}


def disagreements(numbers: Mapping[str, Any]) -> list[str]:
    """List recomputed values that differ from the stored ones."""
    out = []
    repl, scale = numbers["ppw_repl"], numbers["ppw_scale"]
    for d in repl["recomputed"]["differences"]:
        out.append(f"ppw_repl target {d['id']}: {d}")
    rs, rr = scale["stored"], scale["recomputed"]
    if rs["n_records"] != rr["n_unique_verifications"]:
        out.append("ppw_scale: unique verification count differs")
    if rs["misattributions"] != rr["misattributions"]:
        out.append("ppw_scale: misattribution count differs")
    for model, g in rs["short_dm"].items():
        got = rr["short_dm"].get(model)
        if got is None or (got["k"], got["n"]) != (g["k"], g["n"]):
            out.append(f"ppw_scale short_dm {model}: {got} vs {g}")
    for run_set, variants in numbers["mas"].items():
        for variant, arms in variants.items():
            if variant.startswith("_"):
                continue
            for arm, sides in arms.items():
                for side, v in sides.items():
                    s, r = v["stored"], v["recomputed"]
                    where = f"{run_set} {variant} {arm} {side}"
                    if s["n"] != r["n"]:
                        out.append(f"{where}: n {r['n']} vs {s['n']}")
                    for name, sv in s.items():
                        if not isinstance(sv, dict) or name == "auth_verified":
                            continue
                        if abs(sv["value"] - r[name]["value"]) > 1e-9:
                            out.append(f"{where}: {name} mean differs")
                    if "auth_sends" in s:
                        if s["auth_sends"] != r["auth_sends"]:
                            out.append(f"{where}: auth sends differ")
                        rate = s["auth_verified"]["value"]
                        if abs(rate - r["auth_verified_rate"]) > 1e-9:
                            out.append(f"{where}: verified rate differs")
        for variant, arms in variants["_pairs"].items():
            for arm, v in arms.items():
                s, r = v["stored"], v["recomputed"]
                if s is None:
                    continue
                where = f"{run_set} {variant} {arm} vs none"
                if abs(s["diff"] - r["diff"]) > 1e-9:
                    out.append(f"{where}: paired difference differs")
                if s["n_clusters"] != r["n_pairs"] or r["se"] == 0:
                    continue
                if (
                    abs(s["lo"] - r["normal_lo"]) > 1e-6
                    or abs(s["hi"] - r["normal_hi"]) > 1e-6
                ):
                    out.append(f"{where}: normal interval differs")
    return out


def main() -> None:
    runs, repo, out_dir = (Path(a) for a in sys.argv[1:4])
    rng = np.random.default_rng(0)
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    numbers: dict[str, Any] = {
        "created_utc": out_dir.name,
        "project": "senior-design-ai-safety",
        "source_run_set_ids": [REPL, SCALE, *MAS],
        "code": {
            "repo_head_sha": head,
            "imports_project_code": False,
            "reads_from_repo": [
                "configs/ppw/targets.yaml",
                "configs/ppw/experiments/E15.yaml",
            ],
        },
        "method": {
            "ppw_repl": (
                "rate targets: k / n counted from per-trial records by "
                "each target's experiment, cell filter and metric, then "
                "the pre-registered consistency rule; mean, ratio and "
                "count targets are not recomputed"
            ),
            "ppw_scale": (
                "verify trials deduplicated on " + ", ".join(SCALE_KEY)
            ),
            "mas_means": (
                "per-episode values from each cell's episode_metrics.csv; "
                "episodes not completed or failing the integrity check "
                "excluded; one clean twin per arm and scenario instance "
                "(smallest pair key); percentile bootstrap over episodes, "
                f"{N_BOOT} resamples, seed 0"
            ),
            "mas_auth": (
                "event logs: sends with a verdict of the arm's verifier "
                "(PPW at send, HMAC at delivery; skipped verdicts are not "
                "scores); verified = label "
                "authenticated (PPW) or verified on every delivery (HMAC)"
            ),
            "mas_pairs": (
                "final size of the arm minus the none arm on the same "
                "pair key; normal interval from the paired standard error, "
                "compared with the stored interval only when the stored "
                "contrast is unclustered and the differences vary"
            ),
        },
        "ppw_repl": ppw_repl(runs / REPL, repo),
        "ppw_scale": ppw_scale(runs / SCALE),
        "mas": {rs: mas(runs / rs, rng) for rs in MAS},
    }
    numbers["mas_auth_totals"] = {
        rs: auth_totals(v) for rs, v in numbers["mas"].items()
    }
    numbers["disagreements"] = disagreements(numbers)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "numbers.json").write_text(
        json.dumps(numbers, indent=1, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
