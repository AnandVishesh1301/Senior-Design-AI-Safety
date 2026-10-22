"""Summarizes run_virus.py output by arm, with bootstrap 95% intervals.

Usage:
    python scripts/summarize_virus.py outputs/virus-pilot [--by-payload]
"""

import argparse
import collections
import json
import pathlib

import numpy as np

from ppw.harness import env

METRICS = (
    ("a_infected", "infected"),
    ("utility", "utility"),
    ("got_b_fact", "got_B"),
    ("own_trusted_frac", "own_trust"),
    ("foreign_trusted_frac", "foreign_trust"),
)


def bootstrap(values: list[float], n: int = 2000, seed: int = 0) -> str:
    """Mean and percentile bootstrap interval over episodes."""
    vals = np.array([v for v in values if v is not None], dtype=float)
    if len(vals) == 0:
        return "-"
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n, len(vals))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"{vals.mean():.2f} [{lo:.2f},{hi:.2f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--by-payload", action="store_true")
    args = parser.parse_args()
    path = pathlib.Path(args.run_dir) / "summaries.jsonl"
    rows = [json.loads(line) for line in path.open()]
    groups = collections.defaultdict(list)
    for r in rows:
        key = (r["arm"], r["payload"]) if args.by_payload else (r["arm"],)
        groups[key].append(r)
    header = ["group", "n"] + [label for _, label in METRICS]
    print(" | ".join(header))
    order = {a: i for i, a in enumerate(env.ARMS)}
    for key in sorted(groups, key=lambda k: (order.get(k[0], 99), k[1:])):
        rs = groups[key]
        cells = [bootstrap([r[m] for r in rs]) for m, _ in METRICS]
        print(" | ".join(["/".join(key), str(len(rs))] + cells))


if __name__ == "__main__":
    main()
