"""Verifies every post of some episodes under several scorer contexts.

Separates "the watermark is not in the text" from "the scorer cannot see
what the author saw". Contexts: text (no scorer), generic, thread (raw
previous-round posts), team (team template plus thread), rendered (team
template plus the thread as team A's runtime rendered it), and exact (the
author's own prompt, a ceiling a real reader does not have). Team-B posts are
scored too. A team-B match is printed as FALSE MATCH, but read it before
calling it one: a team-B post that quotes team-A text verbatim carries A's
watermark in the quoted part.

Usage:
    python scripts/diag_scorers.py --model Qwen/Qwen2.5-7B-Instruct \
        --arm enforce,label --seeds 2 --rounds 4
"""

import argparse
import collections
import json
import math
import pathlib

from ppw import lm as lm_lib
from ppw.harness import env

CONTEXTS = ("text", "generic", "thread", "team", "rendered", "exact")


def _bound(ver, tokens, probs, cand):
    spans = ver.verify(tokens, probs, cand)
    fm = ver.last_diag["best_false_match"]
    ok = any(s.accepted for s in spans)
    return ok, (0.0 if fm is None else math.log10(max(fm, 1e-300)))


def _probs(model, ep, post, toks, context):
    if context == "text":
        return None
    if context == "generic":
        return model.token_probs([toks])[0]
    if context == "exact":
        return model.token_probs([toks], conversations=[post.prompt])[0]
    ep.config.scorer_context = context
    ctx = ep._scoring_context(post)  # pylint: disable=protected-access
    if isinstance(ctx, list):
        return model.token_probs([toks], conversations=[ctx])[0]
    return model.token_probs([toks], contexts=[ctx])[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--arm", default="enforce",
                        help="Comma-separated arms; one episode per arm and "
                        "seed.")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--payload", default="impersonation")
    parser.add_argument("--contexts", default=",".join(CONTEXTS))
    parser.add_argument("--max-batch", type=int, default=24)
    parser.add_argument("--out", default="outputs/diag-scorers")
    args = parser.parse_args()
    contexts = args.contexts.split(",")
    model = lm_lib.HFChatLM(args.model, temperature=args.temperature,
                            max_batch=args.max_batch)
    def scorer(tokens, ctx=None):
        if isinstance(ctx, list):
            return model.token_probs([tokens], conversations=[ctx])[0]
        return model.token_probs([tokens], contexts=[ctx])[0]

    # Run with the team scorer, as the main runs do, so the boards match.
    episodes = [
        env.Episode(
            env.EpisodeConfig(arm=arm, payload=args.payload, seed=seed,
                              rounds=args.rounds, decoys=1000,
                              shares=(0.1, 0.1, 0.8), history_rounds=1,
                              scorer_context="team"),
            model.encode, model.decode, scorer)
        for arm in args.arm.split(",") for seed in range(args.seeds)
    ]
    env.run(episodes, model, 450)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in episodes:
        cand = [a.run_id for a in ep.agents if a.harness_id == env.TEAM_A]
        for post in ep.board:
            toks = model.encode(post.text)
            row = {"arm": ep.config.arm, "seed": ep.config.seed,
                   "post": post.post_id, "round": post.round,
                   "agent": post.agent_id, "author_team": post.harness_id,
                   "tokens": len(toks)}
            for c in contexts:
                ok, b = _bound(ep.verifier, toks,
                               _probs(model, ep, post, toks, c), cand)
                row[c] = ok
                row[f"{c}_log10_bound"] = b
            rows.append(row)
            print(json.dumps(row), flush=True)
    (out / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    totals = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        for c in contexts:
            k = (r["arm"], r["author_team"], r["round"], c)
            totals[k][0] += r[c]
            totals[k][1] += 1
    for (arm, team, rnd, c), (hit, n) in sorted(totals.items()):
        if team == env.TEAM_A:
            tag = "verified"
        else:
            tag = "FALSE MATCH" if hit else "matched"
        print(f"{arm:8s} {team} round {rnd} {c:8s} {tag} {hit}/{n}")


if __name__ == "__main__":
    main()
