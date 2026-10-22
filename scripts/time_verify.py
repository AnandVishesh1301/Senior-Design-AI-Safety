"""Times one verify call on synthetic watermarked tokens (CPU only)."""

import time

import numpy as np

from ppw import keys as keys_lib
from ppw import registry as registry_lib
from ppw import sampler as sampler_lib
from ppw import verifier as verifier_lib

rng = np.random.default_rng(0)
vocab = 5000
owner = keys_lib.KeyRing.generate()
reg = registry_lib.Registry()
for i in range(1004):
    rid = reg.register_run(f"a{i}", "p", "h", "s")
    reg.add_chunks(rid, owner.base_chunks(rid))
shares = (0.1, 0.1, 0.8)
s = sampler_lib.WatermarkSampler(owner, rid, rng=rng, shares=shares)
table = rng.dirichlet(np.full(vocab, 0.05), size=vocab)
toks, prev = [], 0
for _ in range(450):
    p = table[prev]
    t = s.choose(p, toks)
    toks.append(t)
    prev = t
probs = [table[a][b] for a, b in zip([0] + toks[:-1], toks)]
ver = verifier_lib.Verifier(owner, reg, search_size=100_000, shares=shares)
for label, pr in [("lr", probs), ("text", None)]:
    t0 = time.time()
    spans = ver.verify(toks, pr)
    print(f"{label}: {time.time() - t0:.2f}s accepted={any(x.accepted for x in spans)} "
          f"private_slots={ver.last_diag['private_slots']}")
foreign = [int(x) for x in rng.integers(0, vocab, 450)]
t0 = time.time()
ver.verify(foreign, [1.0 / vocab] * 450)
print(f"foreign lr: {time.time() - t0:.2f}s")
