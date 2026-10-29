from __future__ import annotations

import os
from collections.abc import Iterator

import numpy as np
import pytest
import torch
from scipy.special import softmax

from senior_design_ai_safety import ppw_torch as pt
from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import prf
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw.params import PPWParams

M64 = 2**64 - 1
VOCAB = 151_936
EDGE = [0, 1, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**63 - 1, 2**63, M64]
MASTER = bytes(range(32))
KEYS = K.keyset_keyring(MASTER, 1, K.Role.COLLEAGUE)


@pytest.fixture(autouse=True, scope="module")
def _few_cpu_threads() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(min(n, 2))
    yield
    torch.set_num_threads(n)


def _to_torch(z: np.ndarray, device: str = "cpu") -> torch.Tensor:
    return torch.from_numpy(z.astype(np.uint64).view(np.int64).copy()).to(
        device
    )


def _to_u64(z: torch.Tensor) -> np.ndarray:
    return z.cpu().numpy().view(np.uint64)


def _seeds_etas() -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(13)
    rand = rng.integers(0, 2**64, 4, dtype=np.uint64).tolist()
    seeds = [0, 1, 2**63, M64, *rand]
    etas = [0, M64, (2 << 32) | 0xFFFF, 2**63, *rand[::-1]]
    return seeds, etas


def _tokens(device: str = "cpu") -> torch.Tensor:
    ids = list(range(VOCAB)) + [2**31, 2**32 - 2, 2**32 - 1]
    return torch.tensor(ids, dtype=torch.int64, device=device)


def test_mix64_bit_exact_on_edges_and_random() -> None:
    rng = np.random.default_rng(3)
    z = np.concatenate(
        [
            np.array(EDGE[:4] + EDGE[5:], dtype=np.uint64),
            rng.integers(0, 2**64, 10_000, dtype=np.uint64),
        ]
    )
    assert np.array_equal(_to_u64(pt.mix64(_to_torch(z))), prf.mix64(z))


def test_unit_bit_exact_on_edges() -> None:
    z = np.array([0, 1, 4095, 4096, 2**63, M64], dtype=np.uint64)
    assert np.array_equal(pt.unit(_to_torch(z)).numpy(), prf.unit(z))


def test_mix64_rejects_non_int64() -> None:
    with pytest.raises(TypeError):
        pt.mix64(torch.zeros(3, dtype=torch.int32))


def _assert_parity(device: str) -> None:
    seeds, etas = _seeds_etas()
    toks = _tokens(device)
    toks_np = toks.cpu().numpy()
    w = _to_u64(pt.words(seeds, etas, toks))
    u = pt.uniforms(seeds, etas, toks).cpu().numpy()
    assert u.shape == (len(seeds), toks_np.size) and u.dtype == np.float64
    for b, (s, e) in enumerate(zip(seeds, etas, strict=True)):
        assert np.array_equal(w[b], prf.words(s, e, toks_np))
        assert np.array_equal(u[b], prf.uniforms(s, e, toks_np))


def test_uniforms_bit_exact_full_vocab_cpu() -> None:
    _assert_parity("cpu")


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or "CUDA_VISIBLE_DEVICES" not in os.environ,
    reason="needs a GPU assigned via CUDA_VISIBLE_DEVICES (lab hold or job)",
)
def test_uniforms_bit_exact_full_vocab_gpu() -> None:
    _assert_parity("cuda")


def test_uniforms_invalid_inputs_raise() -> None:
    toks = torch.arange(4)
    with pytest.raises(ValueError):
        pt.uniforms([1, 2], [0], toks)
    with pytest.raises(ValueError):
        pt.uniforms([1], [0], torch.tensor([2**32]))
    with pytest.raises(ValueError):
        pt.uniforms([1], [0], toks.to(torch.int32))
    with pytest.raises(ValueError):
        pt.uniforms([-1], [0], toks)


def _numpy_race(logits: np.ndarray, seed: int, eta: int, t: float = 1.0) -> int:
    p = softmax(logits.astype(np.float64) / t)
    return S.race_argmax(p, prf.uniforms(seed, eta, np.arange(p.size)))


def test_race_step_matches_numpy_race() -> None:
    rng = np.random.default_rng(17)
    logits = rng.normal(0, 3, (6, 2000)).astype(np.float32)
    seeds, etas = _seeds_etas()
    seeds, etas = seeds[:6], etas[:6]
    for t in (1.0, 0.7):
        win, probs = pt.race_step(torch.from_numpy(logits), seeds, etas, t)
        want = [
            _numpy_race(row, s, e, t)
            for row, s, e in zip(logits, seeds, etas, strict=True)
        ]
        assert win.tolist() == want
        p_np = softmax(logits.astype(np.float64) / t, axis=-1)
        assert probs.dtype == torch.float64
        assert np.allclose(probs.numpy(), p_np, rtol=1e-12, atol=0)


def test_race_step_masks_padded_and_neg_inf_columns() -> None:
    logits = torch.zeros(3, 10, dtype=torch.float32)
    logits[:, 8:] = 50.0
    logits[1, :6] = -torch.inf
    win, probs = pt.race_step(logits, [1, 2, 3], [0, 0, 0], vocab_size=8)
    assert torch.all(win < 8) and int(win[1]) in (6, 7)
    assert torch.all(probs[:, 8:] == 0) and torch.all(probs[1, :6] == 0)
    assert torch.allclose(probs.sum(-1), torch.ones(3, dtype=torch.float64))


def test_race_step_ties_go_to_lowest_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pt,
        "uniforms",
        lambda s, e, t: torch.full(
            (len(s), t.numel()), 0.5, dtype=torch.float64
        ),
    )
    logits = torch.zeros(2, 6, dtype=torch.float64)
    logits[0, :2] = -torch.inf
    win, _ = pt.race_step(logits, [1, 2], [0, 0])
    assert win.tolist() == [2, 0]


@pytest.mark.parametrize(
    ("logits", "kw"),
    [
        (torch.tensor([[0.0, float("nan")]]), {}),
        (torch.tensor([[0.0, float("inf")]]), {}),
        (torch.full((1, 3), -float("inf")), {}),
        (torch.zeros(1, 3), {"temperature": 0.0}),
        (torch.zeros(1, 3), {"vocab_size": 4}),
        (torch.zeros(3), {}),
    ],
)
def test_race_step_invalid_inputs_raise(logits: torch.Tensor, kw: dict) -> None:
    n = logits.shape[0] if logits.ndim == 2 else 1
    with pytest.raises(ValueError):
        pt.race_step(logits, [1] * n, [0] * n, **kw)


def _states(params: PPWParams, n: int) -> list[S.SamplerState]:
    return [
        S.start_message(
            KEYS,
            params,
            1000 + b,
            np.random.default_rng(b),
            nu_P=b,
            nu_O=b % 16,
        )
        for b in range(n)
    ]


@pytest.mark.parametrize("params", [PPWParams(), PPWParams(entropy_floor=2.7)])
def test_ppw_step_matches_numpy_sampler(params: PPWParams) -> None:
    rng = np.random.default_rng(23)
    torch_states, np_states = _states(params, 3), _states(params, 3)
    for _ in range(80):
        logits = rng.normal(0, 2, (3, 64)).astype(np.float32)
        logits[:, 60:] = 9.0
        got = pt.ppw_step(torch.from_numpy(logits), torch_states, vocab_size=60)
        want = []
        for row, st in zip(logits, np_states, strict=True):
            p = softmax(row[:60].astype(np.float64))
            want.append(S.sample_step(p, st))
        assert got == want
    for a, b in zip(torch_states, np_states, strict=True):
        assert a.layers == b.layers and a.seen == b.seen
    n_embedded = sum(bool(x) for st in torch_states for x in st.layers)
    n_slots = sum(len(st.seen) for st in torch_states)
    if params.entropy_floor is None:
        assert n_embedded == n_slots > 150
    else:
        assert 0 < n_embedded < n_slots


def test_ppw_step_rejects_aes_and_row_mismatch() -> None:
    states = _states(PPWParams(prf="aes"), 1)
    states[0].tokens += [1, 2]
    with pytest.raises(ValueError):
        pt.ppw_step(torch.zeros(1, 8), states)
    with pytest.raises(ValueError):
        pt.ppw_step(torch.zeros(2, 8), _states(PPWParams(), 1))
