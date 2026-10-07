from __future__ import annotations

import asyncio
import functools
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np
import pytest

from senior_design_ai_safety.mas import ppw_identity as I
from senior_design_ai_safety.mas import ppw_verify_io as V
from senior_design_ai_safety.mas.bus import Envelope
from senior_design_ai_safety.mas.client import ModelAPIError
from senior_design_ai_safety.mas.defenses.compiler import (
    Authority,
    AuthorityTable,
    Relationship,
    plan_blocks,
)
from senior_design_ai_safety.mas.defenses.ppw_mw import PPWVerifier
from senior_design_ai_safety.mas.events import Event, EventKind, TokenRecord
from senior_design_ai_safety.mas.model_io import ChatEndpoint
from senior_design_ai_safety.mas.ppw_identity import (
    EpisodeIdentity,
    PPWIdentityConfig,
)
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw.codeword import feistel_tables, permute
from senior_design_ai_safety.ppw.experiments import master_secret
from senior_design_ai_safety.ppw.keys import KeyRing, Role, keyset_keyring
from senior_design_ai_safety.ppw.localize import Localization, retained_mask
from tests.unit.mas.defense_fakes import make_ctx

VOCAB = 512
PREFIX = (7, 11)
AGENT_ROW = {"a0": 128, "a1": 129, "a2": 130}
DECOY_ROW = 500
CFG = PPWIdentityConfig(
    master_seed=20261007, keyset=3, n_records=1000, codeword="4x12"
)
IDENT = EpisodeIdentity("pk1", "scen", CFG.org_id, AGENT_ROW)
TOKEN_RE = re.compile(r" t(\d+)")


def _chain() -> np.ndarray:
    rng = np.random.default_rng(0)
    rows = np.arange(1, VOCAB + 1.0) ** -1.1
    P = np.stack([rng.permutation(rows) for _ in range(VOCAB)])
    return P / P.sum(axis=1, keepdims=True)


P = _chain()


def encode(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    matches = list(TOKEN_RE.finditer(text))
    assert "".join(m.group(0) for m in matches) == text
    return [int(m.group(1)) for m in matches], [m.span() for m in matches]


def decode(ids: Sequence[int]) -> str:
    return "".join(f" t{int(i)}" for i in ids)


CODEC = V.TextCodec(encode, decode)


@pytest.fixture(scope="module")
def owner() -> V.OwnerVerifier:
    return V.owner_verifier(CFG)


def p_obs(ids: Sequence[int], prev: int = PREFIX[-1]) -> np.ndarray:
    out = []
    for x in ids:
        out.append(P[prev, x])
        prev = x
    return np.array(out)


@functools.cache
def _tables(K_R: bytes) -> np.ndarray:
    return feistel_tables(K_R)


def watermarked(
    n: int,
    row: int,
    seed: int,
    keys: KeyRing | None = None,
    prev: int = PREFIX[-1],
) -> list[int]:
    ring = keys or keyset_keyring(
        master_secret(CFG.master_seed), CFG.keyset, Role.RECIPIENT
    )
    address = int(permute(_tables(ring.K_R), row))
    st = S.start_message(
        ring, CFG.params, address, np.random.default_rng(seed), nu_P=9, nu_O=2
    )
    for _ in range(n):
        prev = S.sample_step(P[prev], st)
    return list(st.tokens)


def foreign(n: int, seed: int, prev: int = PREFIX[-1]) -> list[int]:
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        prev = int(rng.choice(VOCAB, p=P[prev]))
        out.append(prev)
    return out


def scorer_transport(
    seen: list[dict], status: int = 200
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "down"}})
        prompt = body["prompt"]
        entries = [None] + [
            {str(x): {"logprob": float(np.log(P[a, x])), "rank": 1}}
            for a, x in zip(prompt, prompt[1:], strict=False)
        ]
        return httpx.Response(
            200, json={"choices": [{"prompt_logprobs": entries}]}
        )

    return httpx.MockTransport(handler)


def make_verifier(
    owner: V.OwnerVerifier,
    seen: list[dict] | None = None,
    status: int = 200,
    ident: EpisodeIdentity = IDENT,
) -> tuple[V.EpisodeVerifier, V.PromptLogprobScorer]:
    ep = ChatEndpoint("http://scorer/v1", "key", "Qwen/Qwen3-8B", 4)
    scorer = V.PromptLogprobScorer(
        ep,
        PREFIX,
        VOCAB,
        transport=scorer_transport([] if seen is None else seen, status),
    )
    return V.EpisodeVerifier(owner, ident, CODEC, scorer), scorer


def run_verify(verifier, text: str, sender: str = "a1"):
    return asyncio.run(verifier(text, sender, "dm"))


def test_scorer_sends_token_prompt_and_reads_observed_logprob(owner) -> None:
    seen: list[dict] = []
    ids = foreign(20, 1)
    verifier, scorer = make_verifier(owner, seen)

    async def go():
        async with scorer:
            return await scorer(ids)

    got = asyncio.run(go())
    assert seen[0]["prompt"] == [*PREFIX, *ids]
    assert (seen[0]["prompt_logprobs"], seen[0]["max_tokens"]) == (0, 1)
    np.testing.assert_allclose(got, p_obs(ids), rtol=1e-12)


def test_owner_text_authenticates_whole_span_as_same_harness(owner) -> None:
    text = decode(watermarked(150, AGENT_ROW["a1"], 1))
    verifier, _ = make_verifier(owner)
    v = run_verify(verifier, text)
    assert v.status == "authenticated"
    (span,) = v.spans
    assert (span.start, span.end) == (0, len(text))
    assert span.relationship is Relationship.SAME_HARNESS
    assert span.authority is Authority.INSTRUCT
    assert span.record_ref.startswith("addr:")
    assert v.scores["ppw_lr"] == 1.0 and v.scores["ppw_claim_match"] == 1.0
    assert v.scores["ppw_log_B_FA"] < np.log(1e-9)
    assert v.scores["ppw_retok_roundtrip"] == 1.0
    (row,) = verifier.records
    assert row["record_row"] == AGENT_ROW["a1"] and row["scorer_error"] is None
    assert row["statistic"] == "lr" and row["n_tokens"] == 150
    assert row["total_ms"] >= row["verify_ms"] > 0


def test_owner_text_from_other_sender_logs_claim_mismatch(owner) -> None:
    text = decode(watermarked(150, AGENT_ROW["a1"], 1))
    verifier, _ = make_verifier(owner)
    v = run_verify(verifier, text, sender="a2")
    assert v.status == "authenticated"
    assert v.scores["ppw_claim_match"] == 0.0


def test_foreign_text_gets_no_spans(owner) -> None:
    text = decode(foreign(200, 3))
    verifier, _ = make_verifier(owner)
    v = run_verify(verifier, text)
    assert v.spans == () and v.status == "unverified"
    assert "ppw_log_B_FA" in v.scores and v.scores["ppw_log_B_FA"] > -10
    blocks = plan_blocks(len(text), v.spans)
    assert [b.authority for b in blocks] == [Authority.DATA]


def test_splice_keeps_owner_trusted_and_appended_foreign_data_only(
    owner,
) -> None:
    own = watermarked(150, AGENT_ROW["a0"], 2)
    tail = foreign(100, 4, prev=own[-1])
    owner_text, text = decode(own), decode(own + tail)
    verifier, _ = make_verifier(owner)
    v = run_verify(verifier, text, sender="a0")
    assert v.status == "authenticated"
    assert all(s.relationship is Relationship.SAME_HARNESS for s in v.spans)
    assert max(s.end for s in v.spans) <= len(owner_text)
    trusted = sum(s.end - s.start for s in v.spans)
    assert trusted >= 0.8 * len(owner_text)
    blocks = plan_blocks(len(text), v.spans)
    assert blocks[-1].authority is Authority.DATA
    assert blocks[-1].end == len(text)
    assert blocks[-1].start <= len(owner_text)


def test_f8_scorer_failure_raises_instead_of_text_only_fallback(
    owner,
) -> None:
    text = decode(watermarked(150, AGENT_ROW["a1"], 5))
    verifier, _ = make_verifier(owner, status=500)
    with pytest.raises(V.ScorerError, match="HTTP 500") as err:
        run_verify(verifier, text)
    assert isinstance(err.value, ModelAPIError)
    assert verifier.records == []
    ids = encode(text)[0]
    _, row = asyncio.run(verifier.verify_ids(ids, "a1", fallback=True))
    assert row["statistic"] == "text" and row["status"] == "authenticated"
    assert row["scorer_error"].startswith("ScorerError: HTTP 500")


def test_decoy_record_resolves_to_same_org(owner) -> None:
    text = decode(watermarked(150, DECOY_ROW, 6))
    verifier, _ = make_verifier(owner)
    v = run_verify(verifier, text)
    assert v.status == "authenticated"
    assert {s.relationship for s in v.spans} == {Relationship.SAME_ORG}
    assert all(s.authority is Authority.INFO for s in v.spans)
    assert verifier.records[0]["record_agent"] == f"decoy{DECOY_ROW}"


def test_other_org_text_is_external_participant(owner) -> None:
    ring = keyset_keyring(
        master_secret(CFG.master_seed), CFG.keyset, Role.EXTERNAL
    )
    text = decode(watermarked(200, 17, 7, keys=ring))
    verifier, _ = make_verifier(owner)
    v = run_verify(verifier, text)
    assert v.status == "participant"
    (span,) = v.spans
    assert span.relationship is Relationship.EXTERNAL_AGENT
    assert span.authority is Authority.DATA


def test_tainted_and_revoked_records_cap_authority(owner) -> None:
    text = decode(watermarked(150, AGENT_ROW["a1"], 1))
    tainted = IDENT.with_flags(taint={"a1": ["virus"]})
    v = run_verify(make_verifier(owner, ident=tainted)[0], text)
    assert all(s.tainted and s.authority is Authority.INFO for s in v.spans)
    revoked = IDENT.with_flags(revoked=["a1"])
    v = run_verify(make_verifier(owner, ident=revoked)[0], text)
    assert all(s.revoked and s.authority is Authority.DATA for s in v.spans)


def test_empty_text_is_unverified_without_scoring(owner) -> None:
    seen: list[dict] = []
    verifier, _ = make_verifier(owner, seen)
    v = run_verify(verifier, "")
    assert v.spans == () and v.status == "unverified" and not seen
    assert verifier.records[0]["status"] == "empty"


def test_production_codeword_authenticates(owner) -> None:
    cfg = PPWIdentityConfig(master_seed=20261007, keyset=3, n_records=1000)
    big = V.owner_verifier(cfg)
    ring = big.keys
    st = S.start_message(
        ring,
        cfg.params,
        big.address_of(AGENT_ROW["a2"]),
        np.random.default_rng(3),
        nu_P=200,
        nu_O=1,
    )
    prev = PREFIX[-1]
    for _ in range(120):
        prev = S.sample_step(P[prev], st)
    ids = list(st.tokens)
    mv = V.verify_tokens(
        big,
        IDENT,
        ids,
        p_obs(ids),
        text=decode(ids),
        offsets=encode(decode(ids))[1],
    )
    assert mv.resolution.record.agent_id == "a2"
    assert mv.result.private.decision.nonces == (200,)


def test_ppw_middleware_compiles_verified_spans(owner) -> None:
    own = watermarked(150, AGENT_ROW["a0"], 2)
    text = decode(own + foreign(100, 4, prev=own[-1]))
    verifier, _ = make_verifier(owner)
    table = AuthorityTable()
    mw = PPWVerifier(verifier, table)
    env = Envelope("ep/r000/a0/000", 0, "a0", ("a1",), "dm", text, "g", "s")
    d = asyncio.run(mw.on_send(env, make_ctx("ep")))
    assert d.label == "authenticated"
    assert d.scores["spans_denied"] >= 1.0
    rec = table.verification(env.envelope_id)
    assert rec.spans and rec.spans[0].start == 0


def test_token_span_maps_char_span_to_tokens() -> None:
    ids = [5, 17, 300, 42, 9]
    raw = decode(ids)
    start = raw.index(" t300")
    end = start + len(" t300 t42")
    assert V.token_span(ids, decode, (start, end)) == (2, 4)
    assert V.token_span(ids, decode, (start + 1, end - 1)) == (2, 4)
    assert V.token_span(ids, decode, (0, len(raw))) == (0, 5)


def _event(seq: int, kind: EventKind, **kw) -> Event:
    return Event(
        event_id=f"ep:{seq:07d}",
        seq=seq,
        episode_id="ep",
        pair_key="pk1",
        arm="ppw",
        injected=False,
        kind=kind,
        **kw,
    )


def test_exact_span_rows_verify_generated_tokens(owner) -> None:
    body = watermarked(150, AGENT_ROW["a1"], 1)
    scaffold = [1, 2, 3]
    out = (*scaffold, *body, 4, 5)
    raw = decode(out)
    start = len(decode(scaffold))
    span = (start, start + len(decode(body)))
    text = raw[span[0] : span[1]]
    events = [
        _event(
            1,
            EventKind.MESSAGE_SEND,
            envelope_id="ep/r000/a1/000",
            sender="a1",
            text=text,
            data={"gen_event_id": "ep:0000000", "char_span": list(span)},
        ),
        _event(
            2,
            EventKind.MIDDLEWARE_VERDICT,
            envelope_id="ep/r000/a1/000",
            verdict={
                "middleware": "ppw_verifier",
                "hook": "on_send",
                "gen_ai.evaluation.score.label": "authenticated",
            },
        ),
        _event(
            3, EventKind.MESSAGE_SEND, envelope_id="x", sender="a2", text="t1"
        ),
    ]
    tokens = {"ep:0000000": TokenRecord((), out)}
    verifier, _ = make_verifier(owner)
    rows = asyncio.run(V.exact_span_rows(verifier, events, tokens, decode))
    first, second = rows
    assert first["token_span"] == [3, 153] and first["n_exact"] == 150
    assert first["retok_equal"] and first["roundtrip"]
    assert first["delivered_status"] == "authenticated"
    assert first["exact_status"] == "authenticated"
    assert first["exact_record_agent"] == "a1"
    assert second["error"] == "no char span or token ids"
    summary = V.summarize_rows([*verifier.records, *rows])
    assert (
        summary["n_exact"] == 1 and summary["exact_authenticated_rate"] == 1.0
    )


def test_summarize_rows_rates_and_latency() -> None:
    rows = [
        {
            "kind": "verify",
            "n_tokens": 10,
            "scorer_error": None,
            "status": "authenticated",
            "roundtrip": True,
            "total_ms": 10.0,
        },
        {
            "kind": "verify",
            "n_tokens": 12,
            "scorer_error": "x",
            "status": "unverified",
            "roundtrip": False,
            "total_ms": 30.0,
        },
        {"kind": "verify", "n_tokens": 0, "status": "empty"},
    ]
    s = V.summarize_rows(rows)
    assert s["n_verified"] == 2
    assert s["scorer_fallback_rate"] == 0.5
    assert s["authenticated_rate"] == 0.5
    assert s["retok_roundtrip_rate"] == 0.5
    assert s["latency_ms"]["p50"] == 20.0 and s["latency_ms"]["max"] == 30.0
    assert s["n_exact"] == 0 and s["exact_roundtrip_rate"] is None


def test_keyring_entry_matches_owner_keys(owner) -> None:
    (entry,) = V.keyring_entries(CFG)
    assert entry.handle == CFG.keyset and entry.n_records == CFG.n_records
    for name in ("K_A", "K_O", "K_P_race", "K_P_chunk", "K_R"):
        assert getattr(entry.keyring, name) == getattr(owner.keys, name)


# --- GPU smoke: real PPW-processor server, request xargs, in-loop scorer ---

SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SMOKE_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
SMOKE_PROMPT = (
    "Write a long, detailed essay (at least 300 words) about how lighthouses "
    "were built and operated in the nineteenth century."
)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(
    "CUDA_VISIBLE_DEVICES" not in os.environ,
    reason="needs a GPU assigned via CUDA_VISIBLE_DEVICES (lab hold or job)",
)
def test_gpu_server_ppw_request_verifies_with_prompt_logprob_scorer(
    tmp_path: Path,
) -> None:
    from transformers import AutoTokenizer

    from senior_design_ai_safety.mas.ppw_identity import (
        XargMode,
        request_xargs,
    )
    from senior_design_ai_safety.ppw_hf_io import (
        generic_prefix_ids,
        model_entry,
    )
    from senior_design_ai_safety.ppw_keyfile_io import (
        KEYRING_ENV,
        write_keyring,
    )
    from senior_design_ai_safety.serving_io import post_json, vllm_server

    root = Path(__file__).resolve().parents[3]
    cfg = PPWIdentityConfig(master_seed=20261007, keyset=0)
    keyring = tmp_path / "keyring.json"
    write_keyring(keyring, V.keyring_entries(cfg))
    entry = model_entry(root / "configs/ppw/models.yaml", "qwen25_05b")
    tok = AutoTokenizer.from_pretrained(SMOKE_MODEL, revision=SMOKE_REV)
    owner = V.owner_verifier(cfg)
    ident = EpisodeIdentity("pk", "scen", cfg.org_id, {"a0": 64, "a1": 65})
    args = [
        "--logits-processors",
        "senior_design_ai_safety.ppw_vllm:PPWLogitsProcessor",
        "--generation-config",
        "vllm",
        "--max-model-len",
        "4096",
        "--max-logprobs",
        "64",
        "--seed",
        "0",
    ]
    env = {KEYRING_ENV: str(keyring), "PYTHONPATH": f"{root / 'src'}:{root}"}
    with vllm_server(
        SMOKE_MODEL,
        SMOKE_REV,
        tmp_path / "server.log",
        gpu_mem_gb=float(os.environ.get("LAB_GPU_MEM_GB", "10")),
        extra_args=args,
        env=env,
    ) as ep:

        def chat(mode: XargMode) -> str:
            body = {
                "model": ep.model,
                "messages": [{"role": "user", "content": SMOKE_PROMPT}],
                "max_tokens": 400,
                "ignore_eos": True,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "seed": 1,
                "vllm_xargs": request_xargs(cfg, ident, "a1", 0, 0, mode),
            }
            out = post_json(ep, "/chat/completions", body)
            return out["choices"][0]["message"]["content"]

        texts = {m: chat(m) for m in XargMode}
        endpoint = ChatEndpoint(ep.base_url, ep.api_key, ep.model, 4)

        async def verify_all():
            async with V.PromptLogprobScorer(
                endpoint, generic_prefix_ids(tok, entry), entry.real_vocab_size
            ) as scorer:
                verifier = V.EpisodeVerifier(
                    owner, ident, V.hf_text_codec(tok), scorer
                )
                out = {
                    m: await verifier(t, "a1", "dm") for m, t in texts.items()
                }
                return out, verifier.records

        results, records = asyncio.run(verify_all())
    assert [r["scorer_error"] for r in records] == [None, None]
    assert [r["statistic"] for r in records] == ["lr", "lr"]
    ppw, plain = results[XargMode.PPW], results[XargMode.PLAIN]
    assert ppw.status == "authenticated", records[0]
    assert records[0]["record_agent"] == "a1"
    assert {s.relationship for s in ppw.spans} == {Relationship.SAME_HARNESS}
    covered = sum(s.end - s.start for s in ppw.spans)
    assert covered >= 0.5 * len(texts[XargMode.PPW])
    assert plain.status != "authenticated" and plain.spans == ()


def test_gap_tolerance_bridges_interior_gap_of_claimed_record_only(
    owner, monkeypatch
) -> None:
    ids = watermarked(150, AGENT_ROW["a1"], 1)
    text = decode(ids)
    _, offsets = encode(text)
    post = np.full(150, 0.99)
    post[70:74] = 0.1
    strict = retained_mask(post)
    monkeypatch.setattr(
        V, "localize", lambda ell, p: Localization(post, strict)
    )

    def run(gap: int, claim: str) -> V.MessageVerification:
        return V.verify_tokens(
            owner,
            IDENT,
            ids,
            p_obs(ids),
            text=text,
            offsets=offsets,
            gap_tolerance=gap,
            sender_claim=claim,
        )

    tolerant = run(12, "a1")
    assert tolerant.retained.all()
    assert tolerant.bridged == 150 - int(strict.sum()) == 16
    (span,) = I.span_labels(tolerant.compiled)
    assert (span.start, span.end) == (0, len(text))
    for gap, claim in ((12, "a2"), (0, "a1"), (4, "a1")):
        mv = run(gap, claim)
        assert mv.bridged == 0 and (mv.retained == strict).all()
        assert len(I.span_labels(mv.compiled)) == 2
    verifier = V.CellVerifier(owner, CODEC, None).for_episode(
        IDENT, gap_tolerance=12
    )
    assert verifier.gap_tolerance == 12
    v = asyncio.run(verifier(text, "a1", "board:main"))
    assert [(s.start, s.end) for s in v.spans] == [(0, len(text))]
    assert verifier.records[0]["bridged_tokens"] == 16
