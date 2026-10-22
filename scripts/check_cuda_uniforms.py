"""Checks that device-side uniforms match numpy bit for bit on this GPU."""

import numpy as np
import torch

from ppw import prf

rng = np.random.default_rng(1)
seeds = [int(s) for s in rng.integers(0, 2**63, size=64)] + [2**64 - 1, 0]
hyps = [int(h) for h in rng.integers(0, 2**16, size=66)]
vocab = 152064
got = prf.uniforms_torch(
    torch.tensor([prf.signed(s) for s in seeds], device="cuda"),
    torch.tensor(hyps, device="cuda"),
    vocab,
).cpu().numpy()
bad = sum(
    not np.array_equal(got[i], prf.uniforms(s, h, np.arange(vocab)))
    for i, (s, h) in enumerate(zip(seeds, hyps))
)
print(f"cuda uniforms rows mismatched: {bad} of {len(seeds)}")
