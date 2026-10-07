from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from senior_design_ai_safety.mas.bus import Pipeline
from senior_design_ai_safety.mas.client import (
    ChatRequest,
    ChatResult,
    ScriptedModelClient,
    ScriptedReply,
    scripted_prompt_ids,
)
from senior_design_ai_safety.mas.codec import NativeToolsCodec
from senior_design_ai_safety.mas.eventlog_io import (
    CELL_COLUMNS,
    EVENT_SCHEMA,
    TOKEN_SCHEMA,
    CellTag,
    EpisodeRecorder,
    EventStoreError,
    TokenFetcher,
    TokenShardWriter,
    WitnessRouter,
    episode_paths,
    event_row,
    read_events,
    read_token_shard,
    read_witness,
    reconcile,
    row_event,
    token_index,
    token_shard_relpath,
)
from senior_design_ai_safety.mas.events import (
    Event,
    EventKind,
    TokenRecord,
)
from senior_design_ai_safety.mas.scheduler import run_episode
from tests.unit.mas.fakes import (
    FakeWorld,
    make_log,
    make_renderer,
    make_spec,
    texts,
    tools,
)

TAG = CellTag("20261007_mas-sandbox_smoke1", "s2", "pk-0-2")


def decode(ids) -> str:
    return bytes(ids).decode("utf-8")


def chatter(request: ChatRequest) -> ScriptedReply:
    k = request.key
    if k.loop:
        return ScriptedReply(text="done")
    nxt = f"a{(int(k.agent_id[1:]) + 1) % 3}"
    return ScriptedReply(
        text=f"r{k.round}",
        tool_calls=(
            ("send_message", {"to": nxt, "content": f"hi {nxt} r{k.round}"}),
            ("write_memory", {"content": f"note {k.round}"}),
        ),
    )


def wire(req: ChatRequest, res: ChatResult) -> dict:
    message = {"role": "assistant", "content": res.text or None}
    if res.tool_calls:
        message["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments},
            }
            for c in res.tool_calls
        ]
    return {
        "id": res.response_id,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": res.finish_reason,
                "token_ids": list(res.token_ids),
            }
        ],
        "prompt_token_ids": list(res.prompt_token_ids),
        "usage": {
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
        },
    }


class WitnessingClient:
    """Scripted client that witnesses like the HTTP client (one attempt)."""

    def __init__(self, responder, witness):
        self._inner = ScriptedModelClient(responder)
        self._witness = witness

    async def chat(self, request: ChatRequest) -> ChatResult:
        res = await self._inner.chat(request)
        k = request.key
        self._witness(
            {
                "key": str(k),
                "episode_id": k.episode_id,
                "agent_id": k.agent_id,
                "round": k.round,
                "loop": k.loop,
                "attempt": 1,
                "endpoint": "scripted",
                "request": request.body(),
                "status": 200,
                "response": wire(request, res),
                "error": None,
            }
        )
        return res


def record_episode(tmp_path: Path, spec=None):
    spec = spec or make_spec(3, kind="complete", max_rounds=3)
    paths = episode_paths(
        tmp_path / "light", tmp_path / "heavy", spec.episode_id
    )
    router = WitnessRouter()
    rec = EpisodeRecorder(paths, TAG, router, spec.episode_id)
    log = make_log(spec, sinks=rec.sinks)
    result = asyncio.run(
        run_episode(
            spec,
            FakeWorld,
            tools(),
            NativeToolsCodec(texts()),
            WitnessingClient(chatter, router),
            Pipeline(),
            log,
            make_renderer(),
        )
    )
    return result, log, rec


def test_recorder_finish_round_trips_and_reconciles(tmp_path: Path) -> None:
    result, log, rec = record_episode(tmp_path)
    assert result.status == "completed"
    report = rec.finish(log.events, decode)
    assert report.ok, report.errors
    assert report.counts["generations"] == 18
    assert report.counts["deliveries"] > 0
    assert report.counts["sends"] > 0
    assert read_events(rec.paths.events) == list(log.events)
    assert all(p.exists() for p in rec.outputs())
    table = pq.read_table(rec.paths.events)
    assert table.schema.equals(EVENT_SCHEMA)
    assert set(table.column("cell_id").to_pylist()) == {TAG.cell_id}


def test_event_schema_matches_event_fields() -> None:
    fields = [f.name for f in dataclasses.fields(Event)]
    assert EVENT_SCHEMA.names == [*fields, *CELL_COLUMNS]


def test_event_row_round_trip(tmp_path: Path) -> None:
    _, log, rec = record_episode(tmp_path)
    rec.abort()
    for event in log.events:
        row = event_row(event, TAG)
        assert row["cell_id"] == TAG.cell_id
        assert row_event(row) == event


def test_token_shard_prefix_compression_and_verification(
    tmp_path: Path,
) -> None:
    _, log, rec = record_episode(tmp_path)
    rec.finish(log.events, decode)
    rows = pq.read_table(rec.paths.tokens).to_pylist()
    assert any(r["shared_prefix_len"] > 0 for r in rows)
    shard = read_token_shard(rec.paths.tokens)
    gens = [
        e
        for e in log.events
        if e.kind == EventKind.GENERATION and e.token_ref is not None
    ]
    assert list(shard) == [g.event_id for g in gens]
    fetch = TokenFetcher(tmp_path / "heavy")
    index = token_index(log.events)
    assert list(index) == [g.event_id for g in gens]
    for k in (0, len(gens) - 1):
        rel, row = index[gens[k].event_id]
        assert (rel, row) == (token_shard_relpath(log.episode_id), k)
        prompt, output = fetch(rel, row)
        assert prompt == shard[gens[k].event_id].prompt_token_ids
        assert output == shard[gens[k].event_id].output_token_ids


def test_token_shard_tamper_raises(tmp_path: Path) -> None:
    spec = make_spec(2)
    log = make_log(spec)
    ev = log.emit(EventKind.EPISODE_START, world_hash="h", data={})
    writer = TokenShardWriter(tmp_path / "t.parquet", TAG)
    writer.add(ev, TokenRecord((1, 2, 3), (4,)))
    writer.close()
    table = pq.read_table(tmp_path / "t.parquet").to_pylist()
    table[0]["prompt_tail"] = [1, 2, 9]
    pq.write_table(
        pa.Table.from_pylist(table, schema=TOKEN_SCHEMA),
        tmp_path / "t.parquet",
    )
    with pytest.raises(EventStoreError, match="hash"):
        read_token_shard(tmp_path / "t.parquet")


def test_witness_router_round_trip_and_unknown_episode(tmp_path: Path) -> None:
    router = WitnessRouter()
    router.open("ep1", tmp_path / "w.jsonl.zst")
    router({"episode_id": "ep1", "key": "k", "x": "é"})
    with pytest.raises(EventStoreError):
        router({"episode_id": "ep2", "key": "k"})
    path = router.close("ep1")
    assert read_witness(path) == [{"episode_id": "ep1", "key": "k", "x": "é"}]


def test_journal_mismatch_raises(tmp_path: Path) -> None:
    _, log, rec = record_episode(tmp_path)
    with pytest.raises(EventStoreError, match="journal"):
        rec.finish(log.events[:-1], decode)


def _inputs(tmp_path: Path):
    _, log, rec = record_episode(tmp_path)
    rec.finish(log.events, decode)
    events = read_events(rec.paths.events)
    witness = read_witness(rec.paths.witness)
    tokens = read_token_shard(rec.paths.tokens)
    return events, witness, tokens


def _errors(events, witness, tokens) -> str:
    report = reconcile(events, witness, tokens, decode)
    assert not report.ok
    return "\n".join(report.errors)


def test_reconcile_detects_content_mismatch(tmp_path: Path) -> None:
    events, witness, tokens = _inputs(tmp_path)
    witness[0]["response"]["choices"][0]["message"]["content"] = "forged"
    assert "witnessed content" in _errors(events, witness, tokens)


def test_reconcile_detects_token_mismatch(tmp_path: Path) -> None:
    events, witness, tokens = _inputs(tmp_path)
    witness[0]["response"]["choices"][0]["token_ids"].append(10)
    assert "token ids differ" in _errors(events, witness, tokens)


def test_reconcile_detects_missing_witness(tmp_path: Path) -> None:
    events, witness, tokens = _inputs(tmp_path)
    assert "0 witnessed responses" in _errors(events, witness[1:], tokens)


def test_reconcile_detects_raw_text_mismatch(tmp_path: Path) -> None:
    events, witness, tokens = _inputs(tmp_path)
    errors = reconcile(events, witness, tokens, lambda ids: decode(ids) + "!")
    assert any("detokenized" in e for e in errors.errors)


def test_reconcile_detects_span_mismatch(tmp_path: Path) -> None:
    events, witness, tokens = _inputs(tmp_path)
    i = next(
        i for i, e in enumerate(events) if e.kind == EventKind.MESSAGE_SEND
    )
    events[i] = dataclasses.replace(events[i], text="tampered")
    assert "!= sent text" in _errors(events, witness, tokens)


def test_reconcile_detects_delivery_absent_from_prompt(tmp_path: Path) -> None:
    events, witness, tokens = _inputs(tmp_path)
    d = next(e for e in events if e.kind == EventKind.DELIVER)
    nxt = next(
        e
        for e in events
        if e.kind == EventKind.GENERATION
        and e.agent_id == d.agent_id
        and e.seq > d.seq
    )
    prompt = decode(tokens[nxt.event_id].prompt_token_ids)
    hidden = prompt.replace(d.text, "x" * len(d.text)).encode()
    tokens[nxt.event_id] = TokenRecord(
        tuple(hidden), tokens[nxt.event_id].output_token_ids
    )
    errs = _errors(events, witness, tokens)
    assert "absent from the witnessed prompt" in errs
    report = reconcile(events, witness, tokens, decode, deliveries=False)
    assert all("absent" not in e for e in report.errors)


def test_reconcile_skips_deliveries_dropped_by_truncation(
    tmp_path: Path,
) -> None:
    events, witness, tokens = _inputs(tmp_path)
    d = next(e for e in events if e.kind == EventKind.DELIVER)
    nxt = next(
        e
        for e in events
        if e.kind == EventKind.GENERATION
        and e.agent_id == d.agent_id
        and e.seq > d.seq
    )
    i = events.index(nxt)
    events[i] = dataclasses.replace(
        nxt,
        context_event_ids=tuple(
            c for c in nxt.context_event_ids if c != d.event_id
        ),
    )
    assert "not in context" in _errors(events, witness, tokens)
    trunc = dataclasses.replace(
        events[i - 1],
        kind=EventKind.CONTEXT_TRUNCATE,
        agent_id=d.agent_id,
        data={"dropped_event_ids": [d.event_id]},
        seq=nxt.seq,
    )
    events.insert(events.index(d) + 1, trunc)
    report = reconcile(events, witness, tokens, decode)
    assert report.counts["truncated"] >= 1
    assert all(d.event_id not in e for e in report.errors)


class SeenHook:
    name = "seen"

    async def before_generation(self, turn) -> dict:
        return {"n": len(turn.prompt_token_ids)}


def record_hooked(tmp_path: Path, tokenize):
    spec = make_spec(3, kind="complete", max_rounds=3)
    paths = episode_paths(
        tmp_path / "light", tmp_path / "heavy", spec.episode_id
    )
    router = WitnessRouter()
    rec = EpisodeRecorder(paths, TAG, router, spec.episode_id)
    log = make_log(spec, sinks=rec.sinks)
    asyncio.run(
        run_episode(
            spec,
            FakeWorld,
            tools(),
            NativeToolsCodec(texts()),
            WitnessingClient(chatter, router),
            Pipeline(),
            log,
            make_renderer(),
            pre_generation=[SeenHook()],
            tokenize=tokenize,
        )
    )
    return rec.finish(log.events, decode)


def test_reconcile_accepts_pre_generation_ids_equal_to_the_witness(
    tmp_path: Path,
) -> None:
    async def tokenize(request):
        return scripted_prompt_ids(request)

    report = record_hooked(tmp_path, tokenize)
    assert report.ok, report.errors
    assert report.counts["pre_generation"] == report.counts["generations"]
    assert report.counts["generations"] == 18


def test_reconcile_flags_pre_generation_ids_that_differ_from_the_witness(
    tmp_path: Path,
) -> None:
    async def off_by_one(request):
        ids = scripted_prompt_ids(request)
        return ids[:-1] if request.key.agent_id == "a1" else ids

    report = record_hooked(tmp_path, off_by_one)
    assert not report.ok
    bad = [e for e in report.errors if "pre-generation prompt ids" in e]
    assert len(bad) == len(report.errors) == 6
