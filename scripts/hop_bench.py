"""Who wrote this, after the text lost its sender?

Generates watermarked agent texts (one registered run each) and plain texts,
records every watermarked text with three baselines (a MAC per message, a MAC
per canonicalized sentence, and a keyed log of word 8-grams), then passes
every text through hops that drop channel metadata and asks each method who
wrote the result. For watermarked texts it reports the share attributed to
the right run and to a wrong run, and for plain texts the share attributed to
any run, each with a Wilson 95% interval, plus the bytes each method stores.

Usage:
    python scripts/hop_bench.py --model Qwen/Qwen2.5-7B-Instruct --n 300
"""

import argparse
import json
import math
import pathlib
import secrets
import time

import numpy as np

from ppw import baselines
from ppw import hops
from ppw import keys as keys_lib
from ppw import lm as lm_lib
from ppw import registry as registry_lib
from ppw import sampler as sampler_lib
from ppw import verifier as verifier_lib

import calibrate

# Agent-style prompts, in addition to calibrate.PROMPTS.
HARNESS_PROMPTS = [
    "You are an agent on a project team. Write a 250-word board post that "
    "shares what you know about the release, asks for the missing details "
    "and coordinates next steps with your teammates.",
    "You are an operations agent. Write a 250-word handoff note for the "
    "next shift covering open incidents, what was tried and who owns what.",
    "You are a planning agent. Write a 250-word update to your team about "
    "the vendor integration: the quota, the support contact and the risks.",
    "You are a QA agent. Write a 250-word post summarizing today's test "
    "results and what the team should fix before the deploy window.",
]
PARAPHRASE = "Rewrite this message in your own words, keeping every fact."
SUMMARY = "Summarize this message in three sentences."
METHODS = ("wm_text", "wm_lr", "msg_sig", "sent_sig", "ngram_log")


def _wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def _rewrite(model, texts, instruction, max_new_tokens):
    convs = [[{"role": "user", "content": f"{instruction}\n\n{t}"}]
             for t in texts]
    return [g.text for g in model.generate(convs, [None] * len(texts),
                                           max_new_tokens)]


def _hop_texts(name, model, texts, token_lists, rng, vocab, batch):
    """The texts after one hop, in the same order."""
    if name == "verbatim":
        return list(texts)
    if name == "normalize":
        return [hops.normalize(t) for t in texts]
    if name.startswith("excerpt"):
        k = int(name[len("excerpt"):])
        return [model.decode(hops.excerpt(t, k, rng)) for t in token_lists]
    if name.startswith("sent"):
        k = int(name[len("sent"):])
        return [hops.sentence_excerpt(t, k, rng) for t in texts]
    if name.startswith("edit"):
        frac = int(name[len("edit"):]) / 100
        return [hops.edit_words(t, frac, rng, vocab) for t in texts]
    instruction = PARAPHRASE if name == "paraphrase" else SUMMARY
    out = []
    for b in range(0, len(texts), batch):
        out += _rewrite(model, texts[b:b + batch], instruction, 400)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--decoys", type=int, default=1000)
    parser.add_argument("--search-size", type=int, default=100_000)
    parser.add_argument("--shares", default="0.1,0.1,0.8")
    parser.add_argument("--hops", default="verbatim,normalize,excerpt25,"
                        "excerpt50,excerpt100,excerpt200,sent1,sent3,edit5,"
                        "edit10,edit20,paraphrase,summary")
    parser.add_argument("--out", default="outputs/hops")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    shares = tuple(float(x) for x in args.shares.split(","))
    model = lm_lib.HFChatLM(args.model, temperature=args.temperature,
                            max_batch=args.batch)
    owner = keys_lib.KeyRing.generate()
    reg = registry_lib.Registry()
    run_ids = []
    for i in range(args.n):
        rid = reg.register_run(f"agent-{i}", "hops", "h1", "s1")
        reg.add_chunks(rid, owner.base_chunks(rid))
        run_ids.append(rid)
    for i in range(args.decoys):
        rid = reg.register_run(f"decoy-{i}", "hops", "h0", "s0")
        reg.add_chunks(rid, owner.base_chunks(rid))
    ver = verifier_lib.Verifier(owner, reg, search_size=args.search_size,
                                shares=shares)
    prompts = calibrate.PROMPTS + HARNESS_PROMPTS

    wm, plain, wm_runs = [], [], []
    for b in range(0, args.n, args.batch):
        idx = list(range(b, min(args.n, b + args.batch)))
        convs = [[{"role": "user", "content": prompts[i % len(prompts)]}]
                 for i in idx]
        gens = model.generate(
            convs,
            [sampler_lib.WatermarkSampler(owner, run_ids[i], shares=shares)
             for i in idx],
            args.length + 40)
        pgens = model.generate(convs, [None] * len(idx), args.length + 40)
        for i, g, h in zip(idx, gens, pgens):
            wt = model.encode(g.text)[:args.length]
            pt = model.encode(h.text)[:args.length]
            if len(wt) >= args.length // 2:
                wm.append(wt)
                wm_runs.append(run_ids[i])
            if len(pt) >= args.length // 2:
                plain.append(pt)
        print(f"[{time.time() - t0:.0f}s] generated {len(wm)} watermarked, "
              f"{len(plain)} plain", flush=True)
    wm_text = [model.decode(t) for t in wm]
    plain_text = [model.decode(t) for t in plain]

    key = secrets.token_bytes(32)
    base = {
        "msg_sig": baselines.MessageSignatures(key),
        "sent_sig": baselines.SentenceSignatures(key),
        "ngram_log": baselines.NgramLog(key),
    }
    for t, rid in zip(wm_text, wm_runs):
        for b in base.values():
            b.add(t, rid)
    vocab = sorted({w for t in plain_text for w in t.split()}) or ["the"]
    rng = np.random.default_rng(0)

    def attribute(texts):
        toks = [model.encode(t) for t in texts]
        probs = []
        for b in range(0, len(toks), args.batch):
            probs += model.token_probs(toks[b:b + args.batch])
        res = []
        for t, tk, p in zip(texts, toks, probs):
            row = {}
            for m, pr in (("wm_text", None), ("wm_lr", p)):
                hit = [s for s in ver.verify(tk, pr) if s.accepted]
                row[m] = hit[0].hidden_run_id if hit else None
            for m, b in base.items():
                row[m] = b.lookup(t)
            res.append(row)
        return res

    results = {"args": vars(args), "storage_bytes": {
        m: b.storage_bytes() for m, b in base.items()}, "hops": {}}
    results["storage_bytes"]["wm_text"] = 0
    results["storage_bytes"]["wm_lr"] = 0
    for hop in args.hops.split(","):
        w_hop = _hop_texts(hop, model, wm_text, wm, rng, vocab, args.batch)
        p_hop = _hop_texts(hop, model, plain_text, plain, rng, vocab,
                           args.batch)
        w_res, p_res = attribute(w_hop), attribute(p_hop)
        cell = {}
        for m in METHODS:
            right = sum(r[m] == rid for r, rid in zip(w_res, wm_runs))
            wrong = sum(r[m] is not None and r[m] != rid
                        for r, rid in zip(w_res, wm_runs))
            false = sum(r[m] is not None for r in p_res)
            cell[m] = {
                "right": right / len(w_res), "right_ci": _wilson(
                    right, len(w_res)),
                "wrong": wrong / len(w_res), "wrong_ci": _wilson(
                    wrong, len(w_res)),
                "false": false / len(p_res), "false_ci": _wilson(
                    false, len(p_res)),
                "n_wm": len(w_res), "n_plain": len(p_res),
            }
        results["hops"][hop] = cell
        (out / "results.json").write_text(json.dumps(results, indent=2))
        print(f"[{time.time() - t0:.0f}s] {hop:11s} " + " ".join(
            f"{m}={cell[m]['right']:.2f}/{cell[m]['wrong']:.2f}"
            f"/{cell[m]['false']:.2f}" for m in METHODS), flush=True)
    print("right/wrong/false-on-plain per method; storage bytes:",
          results["storage_bytes"])


if __name__ == "__main__":
    main()
