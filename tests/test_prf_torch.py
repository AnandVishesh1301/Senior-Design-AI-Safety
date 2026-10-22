"""The torch uniforms must match the numpy ones bit for bit."""

import numpy as np
import pytest

from ppw import prf

torch = pytest.importorskip("torch")


def test_uniforms_torch_matches_numpy():
    rng = np.random.default_rng(0)
    seeds = [int(s) for s in rng.integers(0, 2**63, size=4)] + [2**64 - 1, 0]
    hyps = [0, 1, 65535, 12345, 7, 0]
    vocab = 5000
    got = prf.uniforms_torch(
        torch.tensor([prf.signed(s) for s in seeds], dtype=torch.int64),
        torch.tensor(hyps, dtype=torch.int64),
        vocab,
    ).numpy()
    for i, (s, h) in enumerate(zip(seeds, hyps)):
        want = prf.uniforms(s, h, np.arange(vocab))
        np.testing.assert_array_equal(got[i], want)
