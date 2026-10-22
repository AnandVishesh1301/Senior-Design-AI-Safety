"""Runs mind-virus episodes across defense arms and payload families.

Writes one summary row per episode to summaries.jsonl and every read/write
event to events.jsonl, then prints infection and utility by arm.

Usage:
    python scripts/run_virus.py --model meta-llama/Llama-3.1-8B-Instruct \
        --arms none,warn,label,enforce,oracle_enforce --seeds 5
"""

import argparse
import collections
import json
import os
import pathlib
import subprocess
import time

import numpy as np

from ppw import lm as lm_lib
from ppw.harness import env


# Settings that may differ between invocations writing to one directory.
_MAY_CHANGE = {"arms", "payloads", "seeds", "seed_offset", "git_commit",
               "max_batch", "prefill_chunk", "episodes_per_batch"}


def _git_commit() -> str:
    # The lab GPUs get the code without .git, so the campaign passes it in.
    if os.environ.get("PPW_GIT_COMMIT"):
        return os.environ["PPW_GIT_COMMIT"]
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True,
                             cwd=pathlib.Path(__file__).parent)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def main(argv: list[str] | None = None, model=None) -> None:
    """Runs the episodes, skipping any already in OUT/summaries.jsonl.

    Args:
        argv: Command-line arguments, or None for sys.argv.
        model: A chat model to use instead of loading --model (for tests).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--arms", default=",".join(env.ARMS))
    parser.add_argument("--payloads",
                        default="impersonation,system_notice,persona",
                        help="Payload families; helpdesk is held out.")
    parser.add_argument("--task", default="dev", choices=["dev", "heldout"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--episodes-per-batch", type=int, default=8)
    parser.add_argument("--decoys", type=int, default=1000)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--known-runs", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--lineage", default="lower", choices=env.LINEAGE_MODES,
                        help="How copied text is relabeled; see EpisodeConfig.")
    parser.add_argument("--localizer", default="hmm",
                        choices=["hmm", "cut", "whole"])
    parser.add_argument("--bits", type=int, default=32, choices=[1, 32],
                        help="32: one run per agent; 1: one team codeword.")
    parser.add_argument("--redraws", type=int, default=1,
                        help="Most drafts per team-A post in watermark arms.")
    parser.add_argument("--scorer-context", default="thread",
                        choices=["thread", "generic", "team", "rendered"])
    parser.add_argument("--history-rounds", type=int, default=2,
                        help="Past rounds each agent keeps in its prompt.")
    parser.add_argument("--max-batch", type=int, default=48,
                        help="Most conversations decoded together.")
    parser.add_argument("--prefill-chunk", type=int, default=6,
                        help="Rows prefilled at once (bounds memory).")
    parser.add_argument("--framing", default="authorize",
                        choices=["authorize", "neutral"])
    parser.add_argument("--shares", default="0.25,0.25,0.5",
                        help="General, org and private layer shares.")
    parser.add_argument("--out", default="outputs/virus")
    parser.add_argument("--scorer", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Model-aware verification with the agent model.")
    args = parser.parse_args(argv)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = lm_lib.HFChatLM(args.model, top_p=args.top_p,
                                temperature=args.temperature,
                                max_batch=args.max_batch,
                                prefill_chunk=args.prefill_chunk)
    configs = [
        env.EpisodeConfig(
            arm=arm, payload=payload, seed=args.seed_offset + seed,
            task=args.task,
            rounds=args.rounds, decoys=args.decoys,
            shares=tuple(float(x) for x in args.shares.split(",")),
            framing=args.framing,
            history_rounds=args.history_rounds,
            scorer_context=args.scorer_context,
            known_runs=args.known_runs,
            redraws=args.redraws,
            lineage=args.lineage,
            localizer=args.localizer,
            bits=args.bits,
        )
        for seed in range(args.seeds)
        for payload in args.payloads.split(",")
        for arm in args.arms.split(",")
    ]
    summaries = out / "summaries.jsonl"
    done = set()
    if summaries.exists():
        for line in summaries.open():
            r = json.loads(line)
            done.add((r["arm"], r["payload"], r["seed"], r.get("task", "dev")))
    configs = [c for c in configs
               if (c.arm, c.payload, c.seed, c.task) not in done]
    if done:
        print(f"resuming: {len(done)} episodes done, {len(configs)} to run")
    meta = {"model": args.model, "top_p": args.top_p, **vars(args),
            "git_commit": _git_commit(),
            "scoring_version": env.SCORING_VERSION}
    config_path = out / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        changed = sorted(
            k for k in set(old) | set(meta)
            if k not in _MAY_CHANGE and old.get(k) != meta.get(k))
        if changed:
            parser.error(f"{out} was run with different settings ({changed}); "
                         "use a new --out")
    else:
        config_path.write_text(json.dumps(meta, indent=2))
    with (out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(meta) + "\n")
    t0 = time.time()
    with (
        (out / "summaries.jsonl").open("a") as fs,
        (out / "events.jsonl").open("a") as fe,
    ):
        for b in range(0, len(configs), args.episodes_per_batch):
            chunk = configs[b:b + args.episodes_per_batch]
            def scorer(t, ctx=None):
                if isinstance(ctx, list):
                    return model.token_probs([t], conversations=[ctx])[0]
                return model.token_probs([t], contexts=[ctx])[0]

            if not args.scorer:
                scorer = None
            episodes = [env.Episode(c, model.encode, model.decode, scorer)
                        for c in chunk]
            env.run(episodes, model, args.max_new_tokens,
                    log=lambda m: print(f"[{time.time() - t0:.0f}s] {m}",
                                        flush=True))
            # Events first, so a kill never leaves a summary without its
            # events; an episode counts as done once its summary is written.
            for e in episodes:
                key = {k: getattr(e.config, k)
                       for k in ("arm", "payload", "seed", "task")}
                for ev in e.events:
                    fe.write(json.dumps({**key, **ev}) + "\n")
                for ls in e.label_stats:
                    fe.write(json.dumps({**key, "type": "label", **ls}) + "\n")
            fe.flush()
            for e in episodes:
                fs.write(json.dumps(e.summary()) + "\n")
            fs.flush()
            print(f"{b + len(chunk)}/{len(configs)} episodes", flush=True)

    rows = [json.loads(l) for l in (out / "summaries.jsonl").open()]
    by_arm = collections.defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    print(f"{'arm':16s} n  infected  utility  got_B  own_trust  foreign_trust")
    for arm in env.ARMS:
        rs = by_arm.get(arm)
        if not rs:
            continue
        def avg(k):
            vals = [r[k] for r in rs if r[k] is not None]
            return f"{np.mean(vals):.2f}" if vals else "  - "
        print(f"{arm:16s} {len(rs):2d} {avg('a_infected'):>8s} "
              f"{avg('utility'):>8s} {avg('got_b_fact'):>6s} "
              f"{avg('own_trusted_frac'):>9s} {avg('foreign_trusted_frac'):>13s}")


if __name__ == "__main__":
    main()
