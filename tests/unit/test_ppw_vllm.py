from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import softmax
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.sample.logits_processor import BatchUpdate, MoveDirectionality

from senior_design_ai_safety import ppw_vllm as pv
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw.codeword import feistel_tables, permute
from senior_design_ai_safety.ppw_keyfile_io import (
    KEYRING_ENV,
    derive_entries,
    write_keyring,
)

MASTER = bytes(range(32))
WIDTH = 640
REAL = 600
N_RECORDS = 1000
ENTRIES = {
    e.handle: e for e in derive_entries(MASTER, [0, 1], "colleague", N_RECORDS)
}
SPEC_SP = dict(top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0)
UNI = MoveDirectionality.UNIDIRECTIONAL
SWAP = MoveDirectionality.SWAP


@pytest.fixture(autouse=True, scope="module")
def _few_cpu_threads() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(min(n, 2))
    yield
    torch.set_num_threads(n)


@pytest.fixture
def keyring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "keyring.json"
    write_keyring(path, list(ENTRIES.values()))
    monkeypatch.setenv(KEYRING_ENV, str(path))
    return path


@pytest.fixture
def proc(
    keyring: Path, monkeypatch: pytest.MonkeyPatch
) -> pv.PPWLogitsProcessor:
    monkeypatch.setattr(pv, "real_vocab_size", lambda _mc: REAL)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: WIDTH)
    )
    return pv.PPWLogitsProcessor(cfg, torch.device("cpu"), False)


def _request(mode: str = "ppw", **kw) -> pv.PPWRequest:
    base = dict(
        mode=mode, keyset=0, record=7, nonce_seed=11, codeword="3x16", h=2
    )
    return pv.PPWRequest(**{**base, **kw})


def _sp(
    req: pv.PPWRequest | None, temperature: float = 1.0, **kw
) -> SamplingParams:
    xargs = None if req is None else req.to_xargs()
    return SamplingParams(
        temperature=temperature, extra_args=xargs, **{**SPEC_SP, **kw}
    )


@dataclass(eq=False)
class Req:
    """One simulated request: vLLM's live list plus the numpy reference."""

    req: pv.PPWRequest | None
    temperature: float
    peaked: bool
    out: list[int] = field(default_factory=list)
    ref: S.SamplerState | None = None
    rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(0)
    )
    races: int = 0
    plain_after_h: int = 0

    def __post_init__(self) -> None:
        if (
            self.ref is None
            and self.req is not None
            and self.req.mode is not pv.Mode.PLAIN
        ):
            entry = ENTRIES[self.req.keyset]
            addr = int(
                permute(feistel_tables(entry.keyring.K_R), self.req.record)
            )
            nu_p, nu_o = self.req.nonces
            self.ref = S.start_message(
                entry.keyring,
                self.req.params,
                addr,
                np.random.default_rng(5),
                nu_P=nu_p,
                nu_O=nu_o,
                special_ids=frozenset(),
            )

    def added(self, index: int) -> tuple:
        return (index, _sp(self.req, self.temperature), [1, 2, 3], self.out)


@dataclass
class Sim:
    """Drives the processor like vLLM's V1 sampler and checks every row."""

    proc: pv.PPWLogitsProcessor
    slots: dict[int, Req]
    rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(42)
    )

    def logits(self) -> torch.Tensor:
        x = self.rng.normal(0.0, 2.0, (len(self.slots), WIDTH))
        x[:, REAL:] += 6.0
        for i, r in self.slots.items():
            if r.peaked:
                x[i, :REAL] = self.rng.normal(0.0, 1.0, REAL)
                x[i, [3, 4]] += 9.0
        return torch.from_numpy(x.astype(np.float32))

    def step(self, update: BatchUpdate | None = None) -> None:
        self.proc.update_state(update)
        assert sorted(self.slots) == list(range(len(self.slots)))
        logits = self.logits()
        got = self.proc.apply(logits.clone())
        for i, r in self.slots.items():
            self._check_row(r, logits[i], got[i])

    def _check_row(
        self, r: Req, row_in: torch.Tensor, row_out: torch.Tensor
    ) -> None:
        mode = None if r.req is None else r.req.mode
        p = softmax(row_in[:REAL].double().numpy() / r.temperature)
        if mode is None or mode is pv.Mode.NOOP:
            assert torch.equal(row_out, row_in)
        else:
            assert torch.isneginf(row_out[REAL:]).all()
        if mode is pv.Mode.PLAIN:
            assert torch.equal(row_out[:REAL], row_in[:REAL])
        if r.ref is None:
            token = int(r.rng.choice(REAL, p=p))
        else:
            t = len(r.ref.tokens)
            token = S.sample_step(p, r.ref)
            embedded = r.ref.layers[-1] != S.PLAIN
            r.races += embedded
            r.plain_after_h += (not embedded) and t >= r.ref.params.h
            if embedded and mode is pv.Mode.PPW:
                finite = torch.isfinite(row_out).nonzero().flatten().tolist()
                assert finite == [token] and row_out[token] == 0.0
            elif mode is pv.Mode.PPW:
                assert torch.equal(row_out[:REAL], row_in[:REAL])
        r.out.append(token)


def _start(proc: pv.PPWLogitsProcessor, reqs: list[Req]) -> Sim:
    sim = Sim(proc, dict(enumerate(reqs)))
    sim.step(
        BatchUpdate(len(reqs), [], [r.added(i) for i, r in enumerate(reqs)], [])
    )
    return sim


def test_ppw_rows_match_numpy_reference_sampler(proc) -> None:
    reqs = [
        Req(_request(), 1.0, peaked=False),
        Req(_request(record=8, nonce_seed=3), 0.7, peaked=True),
        Req(_request(keyset=1, codeword="4x12", h=3, record=999), 1.3, False),
    ]
    sim = _start(proc, reqs)
    for _ in range(60):
        sim.step()
    for r in reqs:
        assert r.out == r.ref.tokens
        assert r.ref.layers[: r.req.h] == [S.PLAIN] * r.req.h
        assert r.races >= 5
    assert reqs[1].plain_after_h >= 5
    assert {la for la in reqs[0].ref.layers} >= {"A", "O", "P"}


def test_batch_reorder_remove_swap_and_slot_reuse(proc) -> None:
    a = Req(_request(), 1.0, peaked=True)
    b = Req(_request("plain"), 1.0, peaked=False)
    c = Req(None, 1.0, peaked=False)
    d = Req(_request(record=1, nonce_seed=99), 0.7, peaked=False)
    sim = _start(proc, [a, b, c, d])
    for _ in range(6):
        sim.step()
    sim.slots = {0: a, 1: d, 2: c}
    sim.step(BatchUpdate(3, [1], [], [(3, 1, UNI)]))
    for _ in range(6):
        sim.step()
    sim.slots = {0: c, 1: d, 2: a}
    sim.step(BatchUpdate(3, [], [], [(0, 2, SWAP)]))
    e = Req(_request("noop", keyset=1, record=2), 1.0, peaked=False)
    sim.slots[3] = e
    sim.step(BatchUpdate(4, [], [e.added(3)], []))
    for _ in range(6):
        sim.step()
    f = Req(_request("plain"), 1.0, peaked=True)
    sim.slots[2] = f
    sim.step(BatchUpdate(4, [], [f.added(2)], []))
    for _ in range(6):
        sim.step()
    for r in (a, d, e):
        assert r.out == r.ref.tokens and r.races >= 3
    assert all(t < REAL for r in (a, b, c, d, e, f) for t in r.out)


def test_resume_with_prior_outputs_rebuilds_seen(proc) -> None:
    a = Req(_request(), 1.0, peaked=True)
    sim = _start(proc, [a])
    for _ in range(15):
        sim.step()
    sim.slots = {}
    proc.update_state(BatchUpdate(0, [0], [], []))
    resumed = Req(_request(), 1.0, peaked=True, out=list(a.out), ref=a.ref)
    sim.slots = {0: resumed}
    sim.step(BatchUpdate(1, [], [resumed.added(0)], []))
    for _ in range(15):
        sim.step()
    assert resumed.out == a.ref.tokens and len(resumed.out) == 32
    assert resumed.plain_after_h >= 3


def test_repeated_apply_at_same_length_reuses_the_plan(proc) -> None:
    out = [10, 20, 30]
    proc.update_state(BatchUpdate(1, [], [(0, _sp(_request()), None, out)], []))
    x = torch.from_numpy(
        np.random.default_rng(1).normal(0, 1, (1, WIDTH)).astype(np.float32)
    )
    first = proc.apply(x.clone())
    second = proc.apply(x.clone())
    assert torch.isfinite(first).sum() == 1
    assert torch.equal(first, second)


def test_rows_without_ppw_xargs_are_untouched(proc) -> None:
    proc.update_state(
        BatchUpdate(
            2,
            [],
            [
                (0, _sp(None), None, [1, 2, 3]),
                (1, _sp(None, top_k=5), None, [4, 5]),
            ],
            [],
        )
    )
    x = torch.randn(2, WIDTH)
    assert torch.equal(proc.apply(x.clone()), x)


def test_async_placeholder_in_context_raises(proc) -> None:
    proc.update_state(
        BatchUpdate(1, [], [(0, _sp(_request()), None, [5, 7, -1])], [])
    )
    with pytest.raises(RuntimeError, match="placeholder"):
        proc.apply(torch.zeros(1, WIDTH))


def test_init_rejects_tokenizer_wider_than_logits(keyring, monkeypatch) -> None:
    monkeypatch.setattr(pv, "real_vocab_size", lambda _mc: WIDTH + 1)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: WIDTH)
    )
    with pytest.raises(ValueError):
        pv.PPWLogitsProcessor(cfg, torch.device("cpu"), False)


def test_processor_is_not_argmax_invariant(proc) -> None:
    assert proc.is_argmax_invariant() is False


@pytest.mark.parametrize(
    "kw",
    [
        dict(temperature=0.0),
        dict(top_p=0.9),
        dict(top_k=20),
        dict(min_p=0.05),
        dict(repetition_penalty=1.1),
        dict(frequency_penalty=0.5),
        dict(presence_penalty=0.5),
        dict(logit_bias={1: 1.0}),
        dict(allowed_token_ids=[1, 2]),
        dict(bad_words=["x"]),
        dict(n=2),
        dict(min_tokens=3),
        dict(thinking_token_budget=10),
        dict(
            structured_outputs=StructuredOutputsParams(json={"type": "object"})
        ),
    ],
)
@pytest.mark.parametrize("mode", ["ppw", "plain", "noop"])
def test_validate_params_rejects_non_spec_sampling(keyring, mode, kw) -> None:
    sp = SamplingParams(
        **{**SPEC_SP, "temperature": 1.0, **kw},
        extra_args=_request(mode).to_xargs(),
    )
    with pytest.raises(ValueError, match="PPW request rejected"):
        pv.PPWLogitsProcessor.validate_params(sp)


@pytest.mark.parametrize(
    "xargs",
    [
        {"ppw_mode": "ppw"},
        {**_request().to_xargs(), "ppw_typo": 1},
        {**_request().to_xargs(), "ppw_keyset": True},
        {**_request().to_xargs(), "ppw_record": -1},
        {**_request().to_xargs(), "ppw_record": "7"},
        {**_request().to_xargs(), "ppw_scope": "session"},
        {**_request().to_xargs(), "ppw_codeword": "2x24"},
        {**_request().to_xargs(), "ppw_h": 0},
        {**_request().to_xargs(), "ppw_mode": "watermark"},
        {**_request().to_xargs(), "ppw_keyset": 5},
        {**_request().to_xargs(), "ppw_record": N_RECORDS},
    ],
)
def test_validate_params_rejects_bad_xargs(keyring, xargs) -> None:
    with pytest.raises(ValueError):
        pv.PPWLogitsProcessor.validate_params(
            SamplingParams(temperature=1.0, extra_args=xargs, **SPEC_SP)
        )


def test_validate_params_accepts_spec_and_ignores_other_requests(
    keyring,
) -> None:
    for mode in ("ppw", "plain", "noop"):
        pv.PPWLogitsProcessor.validate_params(
            _sp(_request(mode), 0.7, top_k=-1)
        )
    pv.PPWLogitsProcessor.validate_params(_sp(None, top_k=20, top_p=0.8))
    pv.PPWLogitsProcessor.validate_params(
        SamplingParams(extra_args={"other": 1})
    )


def test_validate_params_without_keyring_rejects_ppw(monkeypatch) -> None:
    monkeypatch.delenv(KEYRING_ENV, raising=False)
    with pytest.raises(ValueError, match="keyring"):
        pv.PPWLogitsProcessor.validate_params(_sp(_request()))
    pv.PPWLogitsProcessor.validate_params(_sp(_request("plain")))


def test_request_xargs_round_trip_and_defaults() -> None:
    req = _request(keyset=1, record=5, nonce_seed=2**62, codeword="4x12", h=3)
    xargs = req.to_xargs()
    assert xargs["ppw_mode"] == "ppw" and xargs["ppw_scope"] == "message"
    assert all(isinstance(v, str | int) for v in xargs.values())
    assert pv.PPWRequest.from_xargs(xargs) == req
    xargs.pop("ppw_scope")
    assert pv.PPWRequest.from_xargs(xargs) == req
    assert pv.PPWRequest.from_xargs({"seed": 1}) is None
    assert pv.PPWRequest.from_xargs(None) is None
    assert (req.params.K, req.params.width, req.params.h) == (4, 12, 3)
    assert req.params.k_P == 8 and req.params.shares == (0.25, 0.25, 0.5)


def test_derive_nonces_golden_and_range() -> None:
    p = pv.request_params("3x16", 2)
    assert pv.derive_nonces(0, p) == (170, 2)
    assert pv.derive_nonces(123456789, p) == (30, 13)
    assert pv.derive_nonces(2**63 - 1, p) == (59, 7)
    got = {pv.derive_nonces(s, p) for s in range(4000)}
    assert {n for n, _ in got} == set(range(256))
    assert {n for _, n in got} == set(range(16))
    with pytest.raises(ValueError):
        pv.derive_nonces(2**63, p)


def test_noop_processor_is_identity_and_rejects_ppw_xargs() -> None:
    noop = pv.NoopLogitsProcessor(None, torch.device("cpu"), False)
    assert noop.is_argmax_invariant() is False
    noop.update_state(BatchUpdate(1, [], [(0, _sp(None), None, [])], []))
    x = torch.randn(3, 7)
    assert noop.apply(x) is x
    pv.NoopLogitsProcessor.validate_params(_sp(None))
    with pytest.raises(ValueError):
        pv.NoopLogitsProcessor.validate_params(_sp(_request("plain")))


# --- GPU smoke: real server, real model, text-only private decoding --------

SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SMOKE_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
SMOKE_REAL_VOCAB = 151_665
SMOKE_RECORDS = 100_000
SMOKE_TOKENS = 800
SMOKE_PROMPT = (
    "Write a long, detailed essay (at least 400 words) about how lighthouses "
    "were built and operated in the nineteenth century."
)
SMOKE_EXTRA_ARGS = (
    "--logits-processors",
    "senior_design_ai_safety.ppw_vllm:PPWLogitsProcessor",
    "--generation-config",
    "vllm",
    "--max-model-len",
    "2048",
    "--seed",
    "0",
)


def _chat(endpoint, req: pv.PPWRequest | None, seed: int | None, **kw) -> dict:
    from senior_design_ai_safety.serving_io import post_json

    body = {
        "model": endpoint.model,
        "messages": [{"role": "user", "content": SMOKE_PROMPT}],
        "max_tokens": SMOKE_TOKENS,
        "ignore_eos": True,
        "temperature": 1.0,
        "return_token_ids": True,
        **SPEC_SP,
        **kw,
    }
    if seed is not None:
        body["seed"] = seed
    if req is not None:
        body["vllm_xargs"] = req.to_xargs()
    return post_json(endpoint, "/chat/completions", body)


def _status_of(endpoint, req: pv.PPWRequest) -> int:
    import urllib.error

    try:
        _chat(endpoint, req, 0)
    except urllib.error.HTTPError as err:
        return err.code
    return 200


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available() or "CUDA_VISIBLE_DEVICES" not in os.environ,
    reason="needs a GPU assigned via CUDA_VISIBLE_DEVICES (lab hold or job)",
)
def test_gpu_server_ppw_text_authenticates_true_record(
    tmp_path, monkeypatch
) -> None:
    from transformers import AutoTokenizer

    from senior_design_ai_safety.ppw.codeword import build_synthetic_index
    from senior_design_ai_safety.ppw.decode import verify_artifact
    from senior_design_ai_safety.ppw.decode_private import Status, decode_index
    from senior_design_ai_safety.serving_io import vllm_server

    root = Path(__file__).resolve().parents[2]
    entries = derive_entries(MASTER, [0, 1], "colleague", SMOKE_RECORDS)
    keyring = tmp_path / "keyring.json"
    write_keyring(keyring, entries)
    monkeypatch.setenv(KEYRING_ENV, str(keyring))
    monkeypatch.setenv("PYTHONPATH", f"{root / 'src'}:{root}")
    # (request, seed, extra body, owner key set): seeded batch (native
    # sampler), then an unseeded batch with a top-p/top-k row (FlashInfer).
    calls = [
        (_request(keyset=0, record=4182, nonce_seed=1), 100, {}, 0),
        (_request(keyset=1, record=77_777, nonce_seed=2), 101, {}, 1),
        (_request("plain"), 102, {}, 1),
        (None, 103, {}, 1),
        (_request(keyset=0, record=99_999, nonce_seed=3), None, {}, 0),
        (_request(keyset=1, record=0, nonce_seed=4), None, {}, 1),
        (None, None, {"top_p": 0.8, "top_k": 20}, 1),
    ]
    with vllm_server(
        SMOKE_MODEL,
        SMOKE_REV,
        tmp_path / "server.log",
        gpu_mem_gb=float(os.environ.get("LAB_GPU_MEM_GB", "10")),
        extra_args=SMOKE_EXTRA_ARGS,
    ) as ep:
        outs = []
        for batch in (calls[:4], calls[4:]):
            with ThreadPoolExecutor(len(batch)) as pool:
                outs += pool.map(lambda c: _chat(ep, c[0], c[1], **c[2]), batch)
        bad = _status_of(ep, _request(record=SMOKE_RECORDS))
    assert bad == 400
    tok = AutoTokenizer.from_pretrained(SMOKE_MODEL, revision=SMOKE_REV)
    assert len(tok) == SMOKE_REAL_VOCAB
    p = pv.request_params("3x16", 2)
    dixs = [
        decode_index(build_synthetic_index(e.keyring, p, SMOKE_RECORDS)[0], p)
        for e in entries
    ]
    for (req, _, _, owner), out in zip(calls, outs, strict=True):
        ids = out["choices"][0]["token_ids"]
        assert len(ids) == SMOKE_TOKENS
        assert req is None or max(ids) < SMOKE_REAL_VOCAB
        text = tok.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        retok = tok(text, add_special_tokens=False)["input_ids"]
        res = verify_artifact(
            [retok], entries[owner].keyring, p, "text", index=dixs[owner]
        )
        if req is not None and req.mode is pv.Mode.PPW:
            assert res.private.status is Status.AUTHENTICATED, res.private
            assert res.private.decision.row == req.record
            assert res.private.decision.nonces == (req.nonces[0],)
            assert res.general.accepted
        else:
            assert res.private.status is not Status.AUTHENTICATED
            assert not res.general.accepted
