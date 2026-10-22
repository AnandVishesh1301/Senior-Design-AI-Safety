"""Per-token entropy and retokenization check for one model.

Usage:
    python scripts/diag_entropy.py --model meta-llama/Llama-3.1-8B-Instruct
"""

import argparse

import numpy as np

from ppw import keys as keys_lib
from ppw import lm as lm_lib
from ppw import sampler as sampler_lib

import calibrate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    model = lm_lib.HFChatLM(args.model, top_p=args.top_p,
                            temperature=args.temperature)
    keys = keys_lib.KeyRing.generate()
    convs = [[{"role": "user", "content": calibrate.PROMPTS[i]}]
             for i in range(args.n)]
    gens = model.generate(
        convs, [sampler_lib.WatermarkSampler(keys, 1) for _ in convs], 200)
    ent = np.concatenate([np.array(e) for e in model.entropies])
    same = [model.encode(g.text) == g.tokens for g in gens]
    prefix = [
        np.mean([a == b for a, b in zip(model.encode(g.text), g.tokens)])
        for g in gens
    ]
    print(f"model={args.model} T={args.temperature} mean_entropy_nats={ent.mean():.3f} "
          f"median={np.median(ent):.3f} frac_below_0.1={np.mean(ent < 0.1):.2f}")
    print(f"retokenize_exact={np.mean(same):.2f} "
          f"position_match={np.mean(prefix):.3f}")
    print("sample:", gens[0].text[:300].replace("\n", " "))


if __name__ == "__main__":
    main()
