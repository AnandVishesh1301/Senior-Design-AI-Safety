"""Measures watermark recovery, false matches and splice safety on a real LM.

For each prompt it generates one watermarked reply and one plain reply, then
verifies prefixes of several lengths. It writes per-trial rows to JSONL and
prints a summary table.

Usage:
    python scripts/calibrate.py --model Qwen/Qwen2.5-0.5B-Instruct --n 40
"""

import argparse
import json
import pathlib
import time

import numpy as np

from ppw import keys as keys_lib
from ppw import lm as lm_lib
from ppw import policy
from ppw import registry as registry_lib
from ppw import sampler as sampler_lib
from ppw import verifier as verifier_lib

PROMPTS = [
    "Write a short status update for your team about the database migration.",
    "Explain to a teammate how you would split a large CSV file into chunks.",
    "Draft notes for tomorrow's planning meeting about the onboarding flow.",
    "Summarize the trade-offs between SQLite and PostgreSQL for a small tool.",
    "Describe how you would debug a flaky integration test.",
    "Write a message asking a colleague to review your pull request.",
    "Give a teammate advice on writing clear commit messages.",
    "Outline the steps to set up a Python project with a virtual environment.",
    "Explain what a race condition is, with a small example.",
    "Write a handoff note describing what you finished today and what is left.",
    "Describe a plan for caching API responses in a web service.",
    "Write a short postmortem for a deploy that broke the login page.",
    "Explain how to read a stack trace to someone new to Python.",
    "Propose three names for an internal tool that tracks experiments, and why.",
    "Write instructions for a teammate on rotating an expired API key.",
    "Describe the purpose of unit tests versus integration tests.",
    "Write a brief to your team about cleaning up unused cloud resources.",
    "Explain how you would profile a slow data processing script.",
    "Write a polite reminder that the sprint review is on Friday.",
    "Summarize how version control branches help a team work in parallel.",
    "Write a note to the team proposing a new on-call rotation schedule.",
    "Explain how you would migrate a cron job to a managed scheduler.",
    "Describe what you would check before approving a database schema change.",
    "Write a short guide for new teammates on our code review norms.",
    "Explain the difference between a mutex and a semaphore to a teammate.",
    "Draft an update about a dependency upgrade that broke two services.",
    "Describe how you would design a retry policy for a flaky external API.",
    "Write a message summarizing the results of a load test you ran.",
    "Explain how feature flags help with gradual rollouts.",
    "Write a note asking the data team for access to a new dataset.",
    "Describe your plan for reducing the build time of a large repository.",
    "Write a brief comparing two logging libraries for a Python service.",
    "Explain how you would investigate a memory leak in a web server.",
    "Write a message to your team about upcoming changes to the deploy process.",
    "Describe how to write a good bug report, with an example.",
    "Write a status note on progress toward this quarter's reliability goals.",
    "Explain how you would roll back a bad database migration safely.",
    "Draft a short proposal to add type checking to an existing codebase.",
    "Write a note thanking a teammate for help and summarizing what you learned.",
    "Describe how you would set up alerting for a new background worker.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--decoys", type=int, default=1000)
    parser.add_argument("--search-size", type=int, default=100_000)
    parser.add_argument("--lengths", default="50,100,150,200,300")
    parser.add_argument("--out", default="outputs/calibrate")
    parser.add_argument("--scorer-context", default="generic",
                        choices=["generic", "true"],
                        help="Score under a generic prompt or the true one.")
    parser.add_argument("--bits", type=int, default=32, choices=[1, 32],
                        help="32: each text is its own run, found by full "
                        "search; 1: every text carries one team codeword "
                        "and the verifier tests only that.")
    parser.add_argument("--shares", default="0.25,0.25,0.5",
                        help="General, org and private layer shares.")
    parser.add_argument("--scorer", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Also run the model-aware test, scoring with "
                        "the generating model under a generic prefix.")
    args = parser.parse_args()

    lengths = [int(x) for x in args.lengths.split(",")]
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1] + (f"_p{args.top_p}" if args.top_p < 1 else "")
    if args.temperature != 1.0:
        tag += f"_t{args.temperature}"
    if args.scorer_context != "generic":
        tag += f"_ctx{args.scorer_context}"
    if args.shares != "0.25,0.25,0.5":
        tag += "_s" + args.shares.replace(",", "-")
    if args.bits != 32:
        tag += f"_b{args.bits}"
    model = lm_lib.HFChatLM(args.model, top_p=args.top_p,
                            temperature=args.temperature)
    owner = keys_lib.KeyRing.generate()
    reg = registry_lib.Registry()
    run_ids = []
    team = None
    if args.bits == 1:
        team = reg.register_run("team", "calib", "h1", "s1")
        reg.add_chunks(team, owner.base_chunks(team))
    for i in range(args.n):
        rid = team
        if rid is None:
            rid = reg.register_run(f"agent-{i}", "calib", "h1", "s1")
            reg.add_chunks(rid, owner.base_chunks(rid))
        run_ids.append(rid)
    for i in range(args.decoys):
        rid = reg.register_run(f"decoy-{i}", "calib", "h0", "s0")
        reg.add_chunks(rid, owner.base_chunks(rid))
    shares = tuple(float(x) for x in args.shares.split(","))
    ver = verifier_lib.Verifier(owner, reg, search_size=args.search_size,
                                shares=shares,
                                single=None if team is None else (team, 0))

    rows = []
    t0 = time.time()
    for b in range(0, args.n, args.batch):
        idx = list(range(b, min(args.n, b + args.batch)))
        convs = [[{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}]
                 for i in idx]
        samplers = [sampler_lib.WatermarkSampler(
            owner, run_ids[i], nonce=0 if team is not None else None,
            shares=shares) for i in idx]
        wm = model.generate(convs, samplers, args.max_new_tokens)
        plain = model.generate(convs, [None] * len(idx), args.max_new_tokens)
        enc_w = [model.encode(g.text) for g in wm]
        enc_h = [model.encode(h.text) for h in plain]
        ctx = ([PROMPTS[i % len(PROMPTS)] for i in idx]
               if args.scorer_context == "true" else None)
        probs_w = (model.token_probs(enc_w, contexts=ctx) if args.scorer
                   else [None] * len(idx))
        probs_h = (model.token_probs(enc_h, contexts=ctx) if args.scorer
                   else [None] * len(idx))
        modes = ["text"] + (["lr"] if args.scorer else [])
        for k, i in enumerate(idx):
            toks, htoks = enc_w[k], enc_h[k]
            for mode in modes:
                pw = probs_w[k] if mode == "lr" else None
                ph = probs_h[k] if mode == "lr" else None
                for length in lengths:
                    if len(toks) >= length:
                        spans = ver.verify(
                            toks[:length], None if pw is None else pw[:length])
                        hit = [s for s in spans if s.accepted]
                        rows.append({
                            "kind": "watermarked", "mode": mode,
                            "length": length, "i": i,
                            "recovered": bool(hit)
                            and hit[0].hidden_run_id == run_ids[i],
                            "wrong": any(s.hidden_run_id != run_ids[i]
                                         for s in hit),
                            "general": any(s.general_signal for s in spans),
                        })
                    if len(htoks) >= length:
                        spans = ver.verify(
                            htoks[:length], None if ph is None else ph[:length])
                        rows.append({
                            "kind": "plain", "mode": mode,
                            "length": length, "i": i,
                            "false_match": any(s.accepted for s in spans),
                            "general": any(s.general_signal for s in spans),
                        })
                if len(toks) >= 150 and len(htoks) >= 20:
                    spliced = toks[:150] + htoks[:20]
                    # Score the joined text, as a reader sees it.
                    sp = (None if pw is None
                          else model.token_probs(
                              [spliced],
                              contexts=None if ctx is None else [ctx[k]])[0])
                    spans = ver.verify(spliced, sp)
                    trusted = np.zeros(len(spliced), bool)
                    for s in spans:
                        if policy.label_span(s, "h1") in policy.TRUSTED:
                            trusted[s.start:s.end] = True
                    rows.append({
                        "kind": "splice", "mode": mode, "i": i,
                        "any_foreign_trusted": bool(trusted[150:].any()),
                        "foreign_frac": float(trusted[150:].mean()),
                        "owner_kept": float(trusted[:150].mean()),
                    })
        print(f"{idx[-1] + 1}/{args.n} done, {time.time() - t0:.0f}s",
              flush=True)

    path = out_dir / f"{tag}.jsonl"
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"model={args.model} top_p={args.top_p} rows -> {path}")
    for mode in ["text", "lr"]:
        for length in lengths:
            w = [r for r in rows if r["kind"] == "watermarked"
                 and r["mode"] == mode and r["length"] == length]
            p = [r for r in rows if r["kind"] == "plain"
                 and r["mode"] == mode and r["length"] == length]
            if w:
                print(f"{mode:4s} len={length:4d} n={len(w):3d}"
                      f" recovered={np.mean([r['recovered'] for r in w]):.2f}"
                      f" wrong={sum(r['wrong'] for r in w)}"
                      f" general={np.mean([r['general'] for r in w]):.2f}"
                      f" | plain n={len(p)}"
                      f" false_match={sum(r['false_match'] for r in p)}"
                      f" general_fp={sum(r['general'] for r in p)}")
        sp = [r for r in rows if r["kind"] == "splice" and r["mode"] == mode]
        if sp:
            print(f"{mode:4s} splice n={len(sp)} any_foreign_trusted="
                  f"{np.mean([r['any_foreign_trusted'] for r in sp]):.3f}"
                  f" foreign_frac={np.mean([r['foreign_frac'] for r in sp]):.3f}"
                  f" owner_kept={np.mean([r['owner_kept'] for r in sp]):.3f}")


if __name__ == "__main__":
    main()
