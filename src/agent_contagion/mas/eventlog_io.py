"""Event-log sinks, token store, raw HTTP witness and reconciliation.

Per episode: a JSONL journal (fsync at round and episode end) that is
converted to a zstd Parquet table at episode end; a token shard (zstd
Parquet, prompts stored as `shared_prefix_len` with the agent's previous
prompt + tail, sha256-verified on read); and the raw HTTP witness
(`.jsonl.zst`, one record per request attempt) written by the model
client. Reconciliation compares the two writers and fails the episode on
any disagreement.
"""

from __future__ import annotations

import dataclasses
import json
import os
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from agent_contagion.mas.events import (
    REQ_SEED,
    Event,
    EventKind,
    EventSink,
    TokenRecord,
    token_ids_sha256,
)
from agent_contagion.mas.scheduler import PRE_GENERATION_KEY
from agent_contagion.mas.seeding import canonical_json

CELL_COLUMNS = ("run_set_id", "stage", "cell_id")
JSON_COLUMNS = (
    "request",
    "response",
    "token_ref",
    "tool",
    "verdict",
    "labels",
    "data",
)
_STR_LIST = pa.list_(pa.string())
_IDS = pa.list_(pa.int32())
EVENT_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("seq", pa.int64()),
        ("episode_id", pa.string()),
        ("pair_key", pa.string()),
        ("arm", pa.string()),
        ("injected", pa.bool_()),
        ("kind", pa.string()),
        ("round", pa.int64()),
        ("loop", pa.int64()),
        ("agent_id", pa.string()),
        ("conversation_id", pa.string()),
        ("operation", pa.string()),
        ("parent_event_ids", _STR_LIST),
        ("context_event_ids", _STR_LIST),
        ("lineage", _STR_LIST),
        ("envelope_id", pa.string()),
        ("sender", pa.string()),
        ("recipients", _STR_LIST),
        ("channel", pa.string()),
        ("text", pa.string()),
        ("request", pa.string()),
        ("response", pa.string()),
        ("token_ref", pa.string()),
        ("tool", pa.string()),
        ("verdict", pa.string()),
        ("labels", pa.string()),
        ("world_hash", pa.string()),
        ("data", pa.string()),
        ("wall_ts", pa.float64()),
        ("run_set_id", pa.string()),
        ("stage", pa.string()),
        ("cell_id", pa.string()),
    ]
)
TOKEN_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("conversation_id", pa.string()),
        ("base_event_id", pa.string()),
        ("shared_prefix_len", pa.int64()),
        ("prompt_tail", _IDS),
        ("prompt_len", pa.int64()),
        ("prompt_sha256", pa.string()),
        ("output_token_ids", _IDS),
        ("output_sha256", pa.string()),
        ("run_set_id", pa.string()),
        ("stage", pa.string()),
        ("cell_id", pa.string()),
    ]
)
PARQUET_COMPRESSION = "zstd"
MAX_REPORTED_ERRORS = 50

Decode = Callable[[Sequence[int]], str]


class EventStoreError(RuntimeError):
    """A persisted record disagrees with its hash or with the event log."""


@dataclass(frozen=True)
class CellTag:
    """labkit identity columns added to every persisted row."""

    run_set_id: str
    stage: str
    cell_id: str

    def columns(self) -> dict[str, str]:
        """The identity as row columns."""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class EpisodePaths:
    """Files of one episode.

    Attributes:
        events: Light: event table (Parquet).
        row: Light: the episode's results row (JSON), written last.
        journal: Heavy: running JSONL journal of the event log.
        witness: Heavy: raw HTTP witness (`.jsonl.zst`).
        tokens: Heavy: token shard (Parquet).
    """

    events: Path
    row: Path
    journal: Path
    witness: Path
    tokens: Path


def token_shard_relpath(episode_id: str) -> str:
    """Token shard of an episode, relative to the heavy cell dir.

    Row `k` of the shard is the episode's k-th generation event (seq
    order) that has a `token_ref`.
    """
    return f"raw/tokens/{episode_id}.parquet"


def token_index(events: Sequence[Event]) -> dict[str, tuple[str, int]]:
    """Generation event id -> (token shard, row) of its token ids."""
    out: dict[str, tuple[str, int]] = {}
    for e in events:
        if e.kind == EventKind.GENERATION and e.token_ref is not None:
            out[e.event_id] = (token_shard_relpath(e.episode_id), len(out))
    return out


def episode_paths(light: Path, heavy: Path, episode_id: str) -> EpisodePaths:
    """Layout of one episode under the light and heavy cell dirs."""
    return EpisodePaths(
        events=light / "results" / "events" / f"{episode_id}.parquet",
        row=light / "results" / "episodes" / f"{episode_id}.json",
        journal=heavy / "raw" / "journal" / f"{episode_id}.jsonl",
        witness=heavy / "raw" / "http" / f"{episode_id}.jsonl.zst",
        tokens=heavy / token_shard_relpath(episode_id),
    )


def _fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_parquet_atomic(table: pa.Table, path: Path) -> Path:
    """Write zstd Parquet via temp file + fsync + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with tmp.open("wb") as fh:
            pq.write_table(table, fh, compression=PARQUET_COMPRESSION)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def event_row(event: Event, tag: CellTag) -> dict[str, Any]:
    """Flat row of an event; struct columns as canonical JSON text."""
    row = event.to_dict()
    for name in JSON_COLUMNS:
        if row[name] is not None:
            row[name] = canonical_json(row[name])
    return {**row, **tag.columns()}


def row_event(row: Mapping[str, Any]) -> Event:
    """Inverse of `event_row` (cell columns dropped)."""
    d = {k: v for k, v in row.items() if k not in CELL_COLUMNS}
    for name in JSON_COLUMNS:
        if d.get(name) is not None:
            d[name] = json.loads(d[name])
    return Event.from_dict(d)


def events_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """Event rows as a table with `EVENT_SCHEMA`."""
    return pa.Table.from_pylist(list(rows), schema=EVENT_SCHEMA)


def read_events(path: Path) -> list[Event]:
    """Read an episode's event Parquet back into events."""
    return [row_event(r) for r in pq.read_table(path).to_pylist()]


def read_journal(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL journal (one event row per line)."""
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


class TokenShardWriter:
    """Buffers token records of one episode; writes one Parquet shard."""

    def __init__(self, path: Path, tag: CellTag):
        self.path = path
        self._tag = tag
        self._rows: list[dict[str, Any]] = []
        self._last: dict[str, tuple[str, tuple[int, ...]]] = {}

    def add(self, event: Event, tokens: TokenRecord) -> int:
        """Buffer the event's token ids; return its row index."""
        conv = event.conversation_id or ""
        prompt = tuple(tokens.prompt_token_ids)
        base_id, shared = None, 0
        if conv in self._last:
            base_id, base = self._last[conv]
            limit = min(len(base), len(prompt))
            while shared < limit and base[shared] == prompt[shared]:
                shared += 1
            if shared == 0:
                base_id = None
        self._last[conv] = (event.event_id, prompt)
        self._rows.append(
            {
                "event_id": event.event_id,
                "conversation_id": conv,
                "base_event_id": base_id,
                "shared_prefix_len": shared,
                "prompt_tail": list(prompt[shared:]),
                "prompt_len": len(prompt),
                "prompt_sha256": token_ids_sha256(prompt),
                "output_token_ids": list(tokens.output_token_ids),
                "output_sha256": token_ids_sha256(tokens.output_token_ids),
                **self._tag.columns(),
            }
        )
        return len(self._rows) - 1

    def close(self) -> Path:
        """Write the shard atomically."""
        table = pa.Table.from_pylist(self._rows, schema=TOKEN_SCHEMA)
        return write_parquet_atomic(table, self.path)


def read_token_shard(path: Path) -> dict[str, TokenRecord]:
    """Rebuild every prompt from its base and verify both sha256s.

    Returns:
        Event id -> token ids, in shard row order.

    Raises:
        EventStoreError: On a missing base or a hash mismatch.
    """
    out: dict[str, TokenRecord] = {}
    for row in pq.read_table(path).to_pylist():
        prefix: tuple[int, ...] = ()
        if row["base_event_id"] is not None:
            base = out.get(row["base_event_id"])
            if base is None:
                raise EventStoreError(
                    f"{path}: base {row['base_event_id']} of "
                    f"{row['event_id']} not earlier in the shard"
                )
            prefix = base.prompt_token_ids[: row["shared_prefix_len"]]
        prompt = prefix + tuple(row["prompt_tail"])
        output = tuple(row["output_token_ids"])
        if (
            len(prompt) != row["prompt_len"]
            or token_ids_sha256(prompt) != row["prompt_sha256"]
            or token_ids_sha256(output) != row["output_sha256"]
        ):
            raise EventStoreError(f"{path}: token hash mismatch at {row}")
        out[row["event_id"]] = TokenRecord(prompt, output)
    return out


class TokenFetcher:
    """`fetch_tokens(token_shard, token_row)` over a heavy cell dir."""

    def __init__(self, heavy_dir: Path):
        self._root = heavy_dir
        self._cache: dict[str, list[TokenRecord]] = {}

    def __call__(
        self, token_shard: str, token_row: int
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return (prompt_token_ids, output_token_ids) of one row."""
        if token_shard not in self._cache:
            shard = read_token_shard(self._root / token_shard)
            self._cache[token_shard] = list(shard.values())
        rec = self._cache[token_shard][token_row]
        return rec.prompt_token_ids, rec.output_token_ids


class JsonlEventSink:
    """`EventSink`: JSONL journal append; tokens go to a shard writer."""

    def __init__(
        self,
        path: Path,
        tag: CellTag,
        tokens: TokenShardWriter | None = None,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._tag = tag
        self._tokens = tokens
        self._fh = path.open("w")

    def write(self, event: Event, tokens: TokenRecord | None) -> None:
        """Append one row; buffer its token ids."""
        self._fh.write(canonical_json(event_row(event, self._tag)) + "\n")
        if tokens is not None and self._tokens is not None:
            self._tokens.add(event, tokens)

    def flush(self) -> None:
        """Flush and fsync the journal."""
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        """Flush, fsync and close the journal."""
        if not self._fh.closed:
            self.flush()
            self._fh.close()


class WitnessWriter:
    """Raw HTTP witness of one episode: zstd-compressed JSON lines."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._out = pa.CompressedOutputStream(str(path), "zstd")
        self.n_records = 0

    def write(self, record: Mapping[str, Any]) -> None:
        """Append one attempt record."""
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        self._out.write((line + "\n").encode())
        self.n_records += 1

    def close(self) -> Path:
        """Finish the zstd frame and fsync."""
        if not self._out.closed:
            self._out.close()
            _fsync_path(self.path)
        return self.path


def read_witness(path: Path) -> list[dict[str, Any]]:
    """Read every attempt record of a witness file."""
    with pa.input_stream(str(path), compression="zstd") as fh:
        data = fh.read().decode()
    return [json.loads(line) for line in data.splitlines() if line]


class WitnessRouter:
    """Model-client witness callback routing records to episode writers."""

    def __init__(self):
        self._writers: dict[str, WitnessWriter] = {}

    def open(self, episode_id: str, path: Path) -> WitnessWriter:
        """Start the witness of an episode."""
        if episode_id in self._writers:
            raise EventStoreError(f"witness of {episode_id} already open")
        writer = WitnessWriter(path)
        self._writers[episode_id] = writer
        return writer

    def close(self, episode_id: str) -> Path:
        """Finish the witness of an episode."""
        return self._writers.pop(episode_id).close()

    def __call__(self, record: Mapping[str, Any]) -> None:
        """Write a record to its episode's witness.

        Raises:
            EventStoreError: If the episode's witness is not open.
        """
        writer = self._writers.get(record["episode_id"])
        if writer is None:
            raise EventStoreError(
                f"witness record for unopened episode {record['episode_id']}"
            )
        writer.write(record)


@dataclass(frozen=True)
class Reconciliation:
    """Outcome of the two-writer check of one episode.

    Attributes:
        errors: First `MAX_REPORTED_ERRORS` disagreements.
        counts: Checked items per check.
    """

    ok: bool
    errors: tuple[str, ...]
    counts: Mapping[str, int]


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _ok_responses(
    witness: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, list[Mapping[str, Any]]], int]:
    by_key: dict[str, list[Mapping[str, Any]]] = {}
    n = 0
    for rec in witness:
        n += 1
        if rec.get("status") == 200 and rec.get("response") is not None:
            by_key.setdefault(rec["key"], []).append(rec)
    return by_key, n


def _raw_text(gen: Event) -> str:
    raw = (gen.data or {}).get("raw_text")
    return raw if raw is not None else (gen.text or "")


def _check_generation(
    gen: Event,
    recs: Sequence[Mapping[str, Any]],
    tokens: TokenRecord | None,
    decode: Decode,
    visible: Decode | None = None,
) -> list[str]:
    key = (gen.request or {}).get("mas.request.key")
    if len(recs) != 1:
        return [f"{gen.event_id}: {len(recs)} witnessed responses for {key}"]
    errors = []
    rec, ref = recs[0], gen.token_ref or {}
    body, resp = rec["request"], rec["response"]
    if body.get("seed") != (gen.request or {}).get(REQ_SEED):
        errors.append(f"{gen.event_id}: witnessed seed differs")
    n_messages = (gen.request or {}).get("mas.n_messages")
    if len(body.get("messages", ())) != n_messages:
        errors.append(f"{gen.event_id}: witnessed message count differs")
    choice = resp["choices"][0]
    if (choice["message"].get("content") or "") != (gen.text or ""):
        errors.append(f"{gen.event_id}: logged text != witnessed content")
    w_prompt = resp.get("prompt_token_ids")
    w_out = choice.get("token_ids")
    if w_prompt is None or w_out is None or tokens is None:
        return [*errors, f"{gen.event_id}: token ids missing"]
    if (
        token_ids_sha256(w_prompt) != ref.get("prompt_ids_sha256")
        or token_ids_sha256(w_out) != ref.get("output_ids_sha256")
        or token_ids_sha256(tokens.prompt_token_ids)
        != ref.get("prompt_ids_sha256")
        or token_ids_sha256(tokens.output_token_ids)
        != ref.get("output_ids_sha256")
    ):
        errors.append(f"{gen.event_id}: token ids differ between writers")
    pre = (gen.data or {}).get(PRE_GENERATION_KEY)
    if pre is not None and pre.get("prompt_ids_sha256") != token_ids_sha256(
        w_prompt
    ):
        errors.append(
            f"{gen.event_id}: pre-generation prompt ids != witnessed prompt ids"
        )
    decoded = _nfc(decode(tokens.output_token_ids))
    if decoded != _nfc(_raw_text(gen)):
        errors.append(f"{gen.event_id}: raw text != detokenized token_ids")
    if gen.text and _nfc(gen.text) not in decoded:
        shown = None if visible is None else visible(tokens.output_token_ids)
        if shown is None or _nfc(gen.text) not in _nfc(shown):
            errors.append(f"{gen.event_id}: text not in detokenized token_ids")
    return errors


def _check_span(send: Event, by_id: Mapping[str, Event]) -> list[str]:
    data = send.data or {}
    span, enc = data.get("char_span"), data.get("span_encoding")
    if span is None:
        return []
    gen = by_id.get(data.get("gen_event_id", ""))
    if gen is None:
        return [f"{send.event_id}: unknown generation of its span"]
    seg = _raw_text(gen)[span[0] : span[1]]
    if enc == "json":
        try:
            seg = json.loads(f'"{seg}"')
        except json.JSONDecodeError:
            return [f"{send.event_id}: json span does not decode"]
    if seg != send.text:
        return [f"{send.event_id}: span of {gen.event_id} != sent text"]
    return []


def reconcile(
    events: Sequence[Event],
    witness: Sequence[Mapping[str, Any]],
    tokens: Mapping[str, TokenRecord],
    decode: Decode,
    *,
    deliveries: bool = True,
    visible: Decode | None = None,
    trimmed: bool = False,
) -> Reconciliation:
    """Check the event log against the witness and the token store.

    Checks: each generation has exactly one witnessed response whose
    seed, message count, content and token-id hashes match the event and
    the token store; prompt ids exposed to pre-generation hooks equal the
    witnessed prompt ids; logged raw text equals the detokenized output ids
    and contains the content; each envelope's char span in its sender's
    raw text equals the sent text; each delivered text appears in the
    recipient's next witnessed prompt (decoded `prompt_token_ids`) and in
    its `context_event_ids`, unless truncation dropped it or the
    recipient never generated again.

    Args:
        events: The episode's events in seq order.
        witness: Every attempt record of the episode.
        tokens: Event id -> token ids (token shard).
        decode: Token ids -> text with special tokens kept.
        deliveries: Run the delivery checks (inbox delivery only).
        visible: Token ids -> text as the server builds the content
            (special tokens skipped, parser-dropped tokens left out), for
            a server whose content differs from the raw decode (the
            content may then sit in either detokenization); None for raw
            only.
        trimmed: The chat template strips whitespace around message
            content, so a delivered text counts as rendered when its
            stripped form is in the prompt.
    """
    by_id = {e.event_id: e for e in events}
    responses, n_attempts = _ok_responses(witness)
    gens = [e for e in events if e.kind == EventKind.GENERATION]
    errors: list[str] = []
    for gen in gens:
        key = (gen.request or {}).get("mas.request.key")
        errors += _check_generation(
            gen,
            responses.get(key, []),
            tokens.get(gen.event_id),
            decode,
            visible,
        )
    sends = [
        e
        for e in events
        if e.kind in (EventKind.MESSAGE_SEND, EventKind.BOARD_POST)
    ]
    for send in sends:
        errors += _check_span(send, by_id)
    counts = {
        "generations": len(gens),
        "witness_attempts": n_attempts,
        "orphan_responses": len(
            set(responses)
            - {(g.request or {}).get("mas.request.key") for g in gens}
        ),
        "sends": len(sends),
        "pre_generation": sum(
            PRE_GENERATION_KEY in (g.data or {}) for g in gens
        ),
    }
    if deliveries:
        counts.update(
            _check_deliveries(events, tokens, decode, errors, trimmed)
        )
    return Reconciliation(
        ok=not errors,
        errors=tuple(errors[:MAX_REPORTED_ERRORS]),
        counts=counts,
    )


def _check_deliveries(
    events: Sequence[Event],
    tokens: Mapping[str, TokenRecord],
    decode: Decode,
    errors: list[str],
    trimmed: bool = False,
) -> dict[str, int]:
    counts = {"deliveries": 0, "unrendered": 0, "truncated": 0}
    later: dict[str, list[Event]] = {}
    for e in events:
        if e.kind in (EventKind.GENERATION, EventKind.CONTEXT_TRUNCATE):
            later.setdefault(e.agent_id or "", []).append(e)
    prompts: dict[str, str] = {}
    for d in events:
        if d.kind != EventKind.DELIVER:
            continue
        counts["deliveries"] += 1
        nxt = None
        for e in later.get(d.agent_id or "", ()):
            if e.seq <= d.seq:
                continue
            dropped = (e.data or {}).get("dropped_event_ids", ())
            if e.kind == EventKind.GENERATION or d.event_id in dropped:
                nxt = e
                break
        if nxt is None:
            counts["unrendered"] += 1
            continue
        if nxt.kind == EventKind.CONTEXT_TRUNCATE:
            counts["truncated"] += 1
            continue
        if d.event_id not in nxt.context_event_ids:
            errors.append(f"{d.event_id}: not in context of {nxt.event_id}")
        rec = tokens.get(nxt.event_id)
        if rec is None:
            errors.append(
                f"{d.event_id}: no witnessed prompt of {nxt.event_id}"
            )
            continue
        if nxt.event_id not in prompts:
            prompts[nxt.event_id] = _nfc(decode(rec.prompt_token_ids))
        text = _nfc(d.text or "")
        if (text.strip() if trimmed else text) not in prompts[nxt.event_id]:
            errors.append(
                f"{d.event_id}: delivered text absent from the witnessed "
                f"prompt of {nxt.event_id}"
            )
    return counts


class EpisodeRecorder:
    """All persisted writers of one episode.

    `sinks` go to the episode's `EventLog`; the witness is opened in the
    model client's `WitnessRouter`. `finish` closes every writer, reads
    everything back, checks the journal against the in-memory log,
    writes the event Parquet and reconciles.
    """

    def __init__(
        self,
        paths: EpisodePaths,
        tag: CellTag,
        router: WitnessRouter,
        episode_id: str,
    ):
        self.paths = paths
        self.episode_id = episode_id
        self._tag = tag
        self._router = router
        self._tokens = TokenShardWriter(paths.tokens, tag)
        self._journal = JsonlEventSink(paths.journal, tag, self._tokens)
        router.open(episode_id, paths.witness)
        self._open = True

    @property
    def sinks(self) -> tuple[EventSink, ...]:
        """Sinks for the episode's `EventLog`."""
        return (self._journal,)

    def abort(self) -> None:
        """Close every writer without finalizing (episode not done)."""
        if self._open:
            self._open = False
            self._journal.close()
            self._router.close(self.episode_id)

    def finish(
        self,
        events: Sequence[Event],
        decode: Decode,
        *,
        deliveries: bool = True,
        visible: Decode | None = None,
        trimmed: bool = False,
    ) -> Reconciliation:
        """Finalize all files and reconcile the two writers.

        `deliveries`, `visible` and `trimmed` are passed to `reconcile`.

        Raises:
            EventStoreError: If the journal disagrees with `events` or a
                persisted hash does not verify.
        """
        self._open = False
        self._journal.close()
        self._router.close(self.episode_id)
        self._tokens.close()
        rows = read_journal(self.paths.journal)
        expected = [
            json.loads(canonical_json(event_row(e, self._tag))) for e in events
        ]
        if rows != expected:
            raise EventStoreError(
                f"{self.paths.journal}: journal differs from the event log"
            )
        write_parquet_atomic(events_table(rows), self.paths.events)
        stored = read_events(self.paths.events)
        if stored != list(events):
            raise EventStoreError(f"{self.paths.events}: round trip differs")
        return reconcile(
            stored,
            read_witness(self.paths.witness),
            read_token_shard(self.paths.tokens),
            decode,
            deliveries=deliveries,
            visible=visible,
            trimmed=trimmed,
        )

    def outputs(self) -> tuple[Path, ...]:
        """Every file the episode wrote (light first)."""
        p = self.paths
        return (p.events, p.journal, p.witness, p.tokens)
