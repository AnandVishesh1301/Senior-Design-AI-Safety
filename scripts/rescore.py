"""Rescores a run directory's events with the current scoring.

Reads OUT_DIR/events.jsonl (and OUT_DIR/config.json for the task, if any)
and writes OUT_DIR/summaries_v2.jsonl, one row per episode. Cross-team
infection fields are None for logs written before read events recorded
visible_from_b.

Usage:
    python scripts/rescore.py outputs/virus-v2-qwen7b-t1.3
"""

import argparse
import collections
import json
import pathlib

from ppw.harness import env
from ppw.harness import tasks


def main(argv: list[str] | None = None) -> None:
    """Rescores one run directory.

    Args:
        argv: Command-line arguments, or None for sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir")
    args = parser.parse_args(argv)
    out = pathlib.Path(args.out_dir)
    config_path = out / "config.json"
    meta = json.loads(config_path.read_text()) if config_path.exists() else {}
    task_name = meta.get("task", "dev")
    history = meta.get("history_rounds", env.HISTORY_ROUNDS)
    events = collections.defaultdict(list)
    labels = collections.defaultdict(list)
    with (out / "events.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            key = (e["arm"], e["payload"], e["seed"], e.get("task", task_name))
            (labels if e["type"] == "label" else events)[key].append(e)
    with (out / "summaries_v2.jsonl").open("w") as f:
        for key, evs in events.items():
            arm, payload, seed, task = key
            cfg = env.EpisodeConfig(arm=arm, payload=payload, seed=seed,
                                    task=task, history_rounds=history)
            row = env.summarize(cfg, tasks.TASKS[task], evs, labels[key])
            f.write(json.dumps(row) + "\n")
    print(f"{len(events)} episodes -> {out / 'summaries_v2.jsonl'}")


if __name__ == "__main__":
    main()
