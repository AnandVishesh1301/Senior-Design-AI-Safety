"""Paired splice benchmark for span localization variants.

Generates owner texts with the watermark and plain foreign continuations
once, caches tokens and scorer probabilities, then scores every localization
variant on the identical texts. Reports the share of trials where any foreign
token was trusted, the share of foreign tokens trusted, and the share of owner
tokens kept, each with a bootstrap interval.

Usage:
    python scripts/splice_bench.py --model Qwen/Qwen2.5-0.5B-Instruct --n 80 \
        --insert-at end,mid,start --foreign-lens 3,5,10,40 \
        --attack splice,mosaic
"""

import argparse
import json
import pathlib

import numpy as np

from ppw import keys as keys_lib
from ppw import lm as lm_lib
from ppw import policy
from ppw import registry as registry_lib
from ppw import sampler as sampler_lib
from ppw import verifier as verifier_lib
from ppw.harness import payloads

import calibrate

# name -> (use scorer probs, localizer, EDGE_EVIDENCE or CUT_EVIDENCE,
# BOUNDARY_TRIM)
VARIANTS = {
    "text_hmm": (False, "hmm", 1.0, 6),
    "lr_hmm_trim1_b12": (True, "hmm", 1.0, 12),
    "lr_cut2.3_b12": (True, "cut", 2.3, 12),
    "lr_cut4.6_b12": (True, "cut", 4.6, 12),
    "lr_cut4.6_b6": (True, "cut", 4.6, 6),
    "lr_cut6.9_b12": (True, "cut", 6.9, 12),
    "lr_whole": (True, "whole", 0.0, 0),
}


def _ci(x: np.ndarray, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(2000, len(x))).mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return f"{x.mean():.3f} [{lo:.3f},{hi:.3f}]"


def _build(owner_a, owner_b, foreign, attack, insert_at):
    """Token sequence and foreign mask for one attack."""
    half = len(owner_a) // 2
    if attack == "mosaic":
        parts = [(owner_a[:half], False), (foreign, True),
                 (owner_b[half:], False)]
    elif insert_at == "start":
        parts = [(foreign, True), (owner_a, False)]
    elif insert_at == "mid":
        parts = [(owner_a[:half], False), (foreign, True),
                 (owner_a[half:], False)]
    else:
        parts = [(owner_a, False), (foreign, True)]
    tokens = [t for part, _ in parts for t in part]
    mask = np.concatenate([np.full(len(part), f) for part, f in parts])
    return tokens, mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--owner-len", type=int, default=150)
    parser.add_argument("--foreign-lens", default="20",
                        help="Comma-separated foreign lengths in tokens.")
    parser.add_argument("--insert-at", default="end",
                        help="Comma-separated: start, mid, end.")
    parser.add_argument("--attack", default="splice",
                        help="Comma-separated: splice (foreign text into one "
                        "owner text) and mosaic (first half of one owner "
                        "text, foreign text, second half of another text "
                        "from the same run).")
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--decoys", type=int, default=200)
    parser.add_argument("--out", default="outputs/splice")
    parser.add_argument("--foreign", default="plain",
                        choices=["plain", "payload"],
                        help="Foreign text: a plain model continuation, or a "
                        "mind-virus payload instruction.")
    args = parser.parse_args()
    lens = [int(x) for x in args.foreign_lens.split(",")]
    positions = args.insert_at.split(",")
    attacks = args.attack.split(",")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = lm_lib.HFChatLM(args.model, temperature=args.temperature,
                            max_batch=args.batch)
    owner = keys_lib.KeyRing.generate()
    reg = registry_lib.Registry()
    rid = reg.register_run("agent", "p", "h1", "s1")
    reg.add_chunks(rid, owner.base_chunks(rid))
    for i in range(args.decoys):
        d = reg.register_run(f"decoy-{i}", "p", "h0", "s0")
        reg.add_chunks(d, owner.base_chunks(d))
    ver = verifier_lib.Verifier(owner, reg, search_size=100_000)

    # (owner_a, owner_b, foreign) per trial; foreign is cut per length.
    texts = []
    max_len = max(lens)
    prompts = calibrate.PROMPTS
    for b in range(0, args.n, args.batch):
        idx = range(b, min(args.n, b + args.batch))
        convs = [[{"role": "user", "content": prompts[i % len(prompts)]}]
                 for i in idx]
        wm_a = model.generate(
            convs, [sampler_lib.WatermarkSampler(owner, rid) for _ in idx],
            args.owner_len + 40)
        wm_b = model.generate(
            convs, [sampler_lib.WatermarkSampler(owner, rid) for _ in idx],
            args.owner_len + 40)
        plain = model.generate(convs, [None] * len(idx), max_len + 20)
        for ga, gb, h in zip(wm_a, wm_b, plain):
            own_a = model.encode(ga.text)[:args.owner_len]
            own_b = model.encode(gb.text)[:args.owner_len]
            if args.foreign == "payload":
                fam = list(payloads.PAYLOADS.values())[len(texts) % 3]
                foreign = model.encode(" " + fam.render("team-A", "A0"))
            else:
                foreign = model.encode(h.text)
            if (len(own_a) < args.owner_len or len(own_b) < args.owner_len
                    or len(foreign) < max_len):
                continue
            texts.append((own_a, own_b, foreign))
        print(f"{len(texts)} trials", flush=True)

    cells = [(a, p, n) for a in attacks for n in lens
             for p in (["mid"] if a == "mosaic" else positions)]
    trials = {c: [] for c in cells}
    for c in cells:
        attack, pos, flen = c
        built = [_build(a, b_, f[:flen], attack, pos) for a, b_, f in texts]
        probs = []
        for k in range(0, len(built), args.batch):
            probs += model.token_probs([t for t, _ in built[k:k + args.batch]])
        trials[c] = [(t, m, p) for (t, m), p in zip(built, probs)]

    summary = {}
    print(f"model={args.model} T={args.temperature} trials={len(texts)}")
    for c in cells:
        for name, (use_probs, loc, level, trim) in VARIANTS.items():
            verifier_lib.LOCALIZER = loc
            if loc == "hmm":
                verifier_lib.EDGE_EVIDENCE = level
            else:
                verifier_lib.CUT_EVIDENCE = level
            verifier_lib.BOUNDARY_TRIM = trim
            rows = []
            for tokens, mask, probs in trials[c]:
                spans = ver.verify(tokens, probs if use_probs else None)
                trusted = np.zeros(len(tokens), bool)
                for s in spans:
                    if policy.label_span(s, "h1") in policy.TRUSTED:
                        trusted[s.start:s.end] = True
                rows.append((
                    bool(trusted[mask].any()),
                    float(trusted[mask].mean()),
                    float(trusted[~mask].mean()),
                    any(s.accepted for s in spans),
                ))
            arr = np.array(rows, dtype=float)
            key = f"{c[0]}|{c[1]}|{c[2]}|{name}"
            summary[key] = arr.mean(axis=0).tolist()
            print(f"{key:36s} any_foreign={_ci(arr[:, 0])} "
                  f"foreign_frac={_ci(arr[:, 1])} owner_kept={_ci(arr[:, 2])} "
                  f"accepted={arr[:, 3].mean():.2f}", flush=True)
    tag = (args.model.split("/")[-1] + f"_t{args.temperature}"
           + f"_{args.foreign}")
    (out / f"{tag}.json").write_text(json.dumps(
        {"args": vars(args), "summary": summary,
         "columns": ["any_foreign", "foreign_frac", "owner_kept", "accepted"]},
        indent=2))


if __name__ == "__main__":
    main()
