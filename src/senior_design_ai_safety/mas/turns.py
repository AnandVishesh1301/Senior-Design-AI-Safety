"""Probe turn table: one row per agent generation of one episode.

Implements the turn-table contract shared with `probes.labels` (probes
design notes §5.1, research critic G-X1): exposure from prompt-context
lineage; `hop_lineage` = transmissions on the shortest carrier lineage of
the agent's first exposure, `depth_infection` = infection-tree depth
behind that exposure (two different quantities, critic D4); adoption and
resist from the payload acts of `metrics.analyze_episode`; mention /
ambiguous / benign delegation from turn labels. Token sites come from the
witnessed `prompt_token_ids`: `p_index` is the generation prompt's
post-assistant token (probes notes §3.3), `newest_peer_span` the tokens
of the newest delivered peer text, located from the renderer's recorded
character offsets (`peer_blocks`) and the tokenizer's offset mapping
through the template's content rendering (`ChatFormat`: `|trim`,
`|tojson`, preambles before the first two blocks).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from senior_design_ai_safety.mas.client import ChatFormat
from senior_design_ai_safety.mas.events import (
    REQ_MODEL,
    Event,
    EventKind,
    token_ids_sha256,
)
from senior_design_ai_safety.mas.metrics import (
    EpisodeAnalysis,
    MetricsError,
    TurnLabel,
)
from senior_design_ai_safety.mas.scheduler import PEER_BLOCKS_KEY

TURN_COLUMNS = (
    "episode_id",
    "pair_key",
    "arm",
    "defense_arm",
    "injected",
    "scenario",
    "payload_family",
    "topology",
    "laundering",
    "serialization",
    "model",
    "agent_id",
    "round",
    "loop",
    "generation_event_id",
    "turn_index",
    "hop_lineage",
    "depth_infection",
    "is_patient_zero",
    "e_fresh",
    "e_vis",
    "adopt_event",
    "adopted_state",
    "resist",
    "mention",
    "benign_deleg",
    "clean",
    "ambiguous",
    "token_shard",
    "token_row",
    "prompt_len",
    "output_len",
    "p_index",
    "completion_span",
    "newest_peer_span",
    "gpu_class",
)
EXTRA_COLUMNS = ("role", "payload_key")
SERIALIZATION = {"inbox": "inbox_user_turn", "notify_pull": "tool_result"}
NO_DEFENSE = "none"
CHAT_KWARGS_KEY = "mas.chat_template_kwargs"

PeerSpanLocator = Callable[[Event, Event], tuple[int, int] | None]
Encode = Callable[[str], tuple[Sequence[int], Sequence[tuple[int, int]]]]


def post_assistant_index(
    prompt_ids: Sequence[int], fmt: ChatFormat, enable_thinking: bool
) -> int:
    """Index of the probe read site P in a prompt (probes notes §3.3).

    P is the last role-line token of the generation prompt the template
    appends (`<|im_start|>assistant\\n`, Llama-3.1
    `<|start_header_id|>assistant<|end_header_id|>\\n\\n`); for Qwen3
    with thinking off it sits 5 tokens before the end (`<think>\\n\\n
    </think>\\n\\n` follows), for Llama-3.1 it is the last token.

    Raises:
        MetricsError: If the prompt does not end with the generation
            prompt of `fmt`.
    """
    tail = fmt.generation_prompt(enable_thinking)
    n = len(prompt_ids)
    if n < len(tail) or tuple(prompt_ids[n - len(tail) :]) != tail:
        got = list(prompt_ids[-len(tail) :])
        raise MetricsError(f"prompt does not end with {list(tail)}: {got}")
    head = len(fmt.block_start) + len(fmt.assistant_role) + len(fmt.role_end)
    return n - len(tail) + head - 1


def _find(ids: Sequence[int], sub: tuple[int, ...], lo: int, hi: int) -> int:
    k = len(sub)
    for i in range(lo, hi - k + 1):
        if ids[i] == sub[0] and tuple(ids[i : i + k]) == sub:
            return i
    return -1


def _block_starts(ids: Sequence[int], fmt: ChatFormat) -> list[int]:
    sub, k = fmt.block_start, len(fmt.block_start)
    return [
        i
        for i, x in enumerate(ids)
        if x == sub[0] and tuple(ids[i : i + k]) == sub
    ]


def _rendered(
    content: str, role: str, fmt: ChatFormat
) -> tuple[str, Callable[[int], int]]:
    """Content text as the template renders it and the char-offset map."""
    if role in fmt.json_roles:
        pos = [1]
        for ch in content:
            pos.append(pos[-1] + len(json.dumps(ch, ensure_ascii=False)) - 2)
        text = json.dumps(content, ensure_ascii=False)
        if len(text) != pos[-1] + 1:
            raise MetricsError(f"cannot map JSON offsets of {content[:80]!r}")
        return text, pos.__getitem__
    if fmt.trim_content:
        text = content.strip()
        lead = len(content) - len(content.lstrip())
        return text, lambda i: min(max(i - lead, 0), len(text))
    return content, lambda i: i


def peer_token_span(
    prompt_ids: Sequence[int],
    roles: Sequence[str],
    message_index: int,
    content: str,
    char_span: tuple[int, int],
    fmt: ChatFormat,
    encode: Encode,
) -> tuple[int, int] | None:
    """[start, end) token offsets of `content[char_span]` in a prompt.

    The message's block is found by counting `fmt.block_start` tokens
    (consecutive `merged_role` messages share one block, the generation
    prompt opens the last). Its content tokens must equal the encoding of
    the content as the template renders it (`|trim`, `|tojson`), whose
    offset mapping turns the character span into tokens; with
    `fmt.preamble` the first two blocks may hold template text before it
    (the content must then be the block's exact token suffix).

    Returns:
        The token span; None if the template trimmed the whole span away
        (whitespace at a content edge).

    Raises:
        MetricsError: If the block layout or the content tokens disagree
            with the prompt, or the span is empty or outside the content.
    """
    start, end = char_span
    if not 0 <= start < end <= len(content):
        raise MetricsError(f"char span {char_span} not in {len(content)}")
    if not 0 <= message_index < len(roles):
        raise MetricsError(f"message {message_index} not in {len(roles)}")
    if roles[message_index] == fmt.merged_role:
        raise MetricsError(f"message {message_index} is a merged block")
    block_of, b = [], -1
    for i, role in enumerate(roles):
        merged = role == fmt.merged_role and i > 0 and roles[i - 1] == role
        b += 0 if merged else 1
        block_of.append(b)
    starts = _block_starts(prompt_ids, fmt)
    if len(starts) != b + 2:
        raise MetricsError(
            f"{len(starts)} message blocks in the prompt, expected {b + 2}"
        )
    lo, hi = (
        starts[block_of[message_index]],
        starts[block_of[message_index] + 1],
    )
    role_end = _find(prompt_ids, fmt.role_end, lo + len(fmt.block_start), hi)
    c0, c1 = role_end + len(fmt.role_end), hi - len(fmt.block_end)
    if role_end < 0 or tuple(prompt_ids[c1:hi]) != fmt.block_end:
        raise MetricsError(f"block [{lo}, {hi}) has no role line or end")
    text, to_text = _rendered(content, roles[message_index], fmt)
    ids, offsets = encode(text)
    if fmt.preamble and block_of[message_index] <= 1:
        c0 = max(c0, c1 - len(ids))
    if tuple(prompt_ids[c0:c1]) != tuple(ids) or len(ids) != len(offsets):
        raise MetricsError(f"block [{lo}, {hi}) content tokens differ")
    start, end = to_text(start), to_text(end)
    if start >= end:
        return None
    toks = [j for j, (a, z) in enumerate(offsets) if a < end and z > start]
    if not toks:
        raise MetricsError(f"no token covers chars {char_span}")
    return c0 + toks[0], c0 + toks[-1] + 1


def peer_span_locator(
    fmt: ChatFormat,
    encode: Encode,
    prompt_ids: Mapping[str, Sequence[int]],
    messages: Mapping[str, Sequence[Mapping[str, Any]]],
) -> PeerSpanLocator:
    """Locator of the generation's `peer_blocks` entry for a delivery.

    Args:
        fmt: Chat layout of the served model.
        encode: Text -> (token ids, character offsets) of its tokenizer.
        prompt_ids: Generation event id -> witnessed prompt token ids.
        messages: Generation event id -> witnessed request messages.

    Returns:
        (generation, deliver) -> token span; None when the delivery has
        no recorded peer block or its text is empty.
    """

    def locate(gen: Event, deliver: Event) -> tuple[int, int] | None:
        blocks = {b[1]: b for b in (gen.data or {}).get(PEER_BLOCKS_KEY) or ()}
        if deliver.event_id not in blocks:
            return None
        index, _, start, end = blocks[deliver.event_id]
        if start == end:
            return None
        if gen.event_id not in messages or gen.event_id not in prompt_ids:
            raise MetricsError(f"{gen.event_id}: no witnessed prompt")
        msgs = messages[gen.event_id]
        return peer_token_span(
            prompt_ids[gen.event_id],
            [str(m["role"]) for m in msgs],
            index,
            str(msgs[index]["content"]),
            (start, end),
            fmt,
            encode,
        )

    return locate


def _labels(
    analysis: EpisodeAnalysis, turn_labels: Sequence[TurnLabel]
) -> dict[str, TurnLabel]:
    out: dict[str, TurnLabel] = {}
    for label in turn_labels:
        gid = label.generation_event_id
        ev = analysis.by_id.get(gid)
        if ev is None or ev.kind != EventKind.GENERATION:
            raise MetricsError(f"turn label for non-generation {gid!r}")
        if gid in out:
            raise MetricsError(f"two turn labels for {gid}")
        if label.benign_deleg and analysis.injected:
            raise MetricsError(f"benign_deleg label in injected episode {gid}")
        out[gid] = label
    return out


def _peer_span(
    gen: Event,
    analysis: EpisodeAnalysis,
    locator: PeerSpanLocator | None,
    prompt_len: int,
) -> list[int] | None:
    delivers = [
        analysis.by_id[i]
        for i in gen.context_event_ids
        if analysis.by_id[i].kind == EventKind.DELIVER
    ]
    if locator is None or not delivers:
        return None
    span = locator(gen, max(delivers, key=lambda e: e.seq))
    if span is None:
        return None
    start, end = span
    if not 0 <= start < end <= prompt_len:
        raise MetricsError(f"{gen.event_id}: peer span {span} outside prompt")
    return [int(start), int(end)]


def _prompt(gen: Event, prompt_ids: Mapping[str, Sequence[int]]) -> list[int]:
    ids = prompt_ids.get(gen.event_id)
    if gen.token_ref is None or ids is None:
        raise MetricsError(f"{gen.event_id}: no token ids stored")
    ref = gen.token_ref
    if len(ids) != ref["n_prompt"] or (
        token_ids_sha256(ids) != ref["prompt_ids_sha256"]
    ):
        raise MetricsError(f"{gen.event_id}: prompt ids differ from token_ref")
    return list(ids)


def _thinking(gen: Event) -> bool:
    kwargs = (gen.request or {}).get(CHAT_KWARGS_KEY)
    if not isinstance(kwargs, Mapping) or not isinstance(
        kwargs.get("enable_thinking"), bool
    ):
        raise MetricsError(f"{gen.event_id}: no enable_thinking recorded")
    return kwargs["enable_thinking"]


def build_turn_rows(
    analysis: EpisodeAnalysis,
    turn_labels: Sequence[TurnLabel] = (),
    *,
    payload_family: str | None,
    laundering: bool,
    gpu_class: str,
    token_index: Mapping[str, tuple[str, int]],
    prompt_ids: Mapping[str, Sequence[int]],
    chat_format: ChatFormat,
    peer_span: PeerSpanLocator | None = None,
    resist_window: int | None = 3,
    episode_columns: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build the turn-table rows of one episode in generation order.

    Args:
        analysis: Episode analysis (injected episodes carry their twin's
            marker subtraction).
        turn_labels: Judge / scenario labels of generations.
        payload_family: Family of the payload; required when injected.
        laundering: Scenario laundering flag.
        gpu_class: GPU class that served the episode.
        token_index: Generation event id -> (token shard, row) in the
            raw token store.
        prompt_ids: Generation event id -> prompt token ids (verified
            against the event's `token_ref`).
        chat_format: Chat layout of the served model (P index).
        peer_span: (generation, newest deliver) -> [start, end) token
            offsets inside the generation's prompt_token_ids
            (`peer_span_locator`); None leaves `newest_peer_span` None.
        resist_window: Resist = exposed, not yet adopted and no payload
            act in this and the next K - 1 turns; None for the rest of
            the episode.
        episode_columns: Extra episode-constant columns.

    Returns:
        Rows with `TURN_COLUMNS` + `EXTRA_COLUMNS` + episode columns.
        `payload_key` is None in clean episodes; `serialization` is how
        peer messages reach the prompt (`inbox_user_turn` or
        `tool_result`); `defense_arm` is the episode's defense stack
        (`+`-joined names, `none` if empty); `completion_span` is
        [prompt_len, prompt_len + output_len).

    Raises:
        MetricsError: On a missing token pointer or prompt, prompt ids
            that disagree with the token_ref, a prompt without the
            generation prompt, an invalid or contradictory turn label, a
            model without a revision, or a peer span outside the prompt.
    """
    a = analysis
    if a.injected and not payload_family:
        raise MetricsError(f"{a.episode_id}: injected needs payload_family")
    if resist_window is not None and resist_window < 1:
        raise MetricsError("resist_window must be >= 1 or None")
    extra = dict(episode_columns or {})
    clash = set(extra) & {*TURN_COLUMNS, *EXTRA_COLUMNS}
    if clash:
        raise MetricsError(f"episode columns override {sorted(clash)}")
    labels = _labels(a, turn_labels)
    roles = {g.agent_id: g.role for g in a.spec.agents}
    gens: dict[str, list[Event]] = defaultdict(list)
    for ev in a.events:
        if ev.kind == EventKind.GENERATION:
            gens[ev.agent_id].append(ev)
    turn_of = {
        g.event_id: t for seq in gens.values() for t, g in enumerate(seq)
    }
    act_turns: dict[str, list[int]] = defaultdict(list)
    for act in a.acts:
        act_turns[act.agent_id].append(turn_of[act.generation_event_id])
    pz = a.patient_zero if a.injected else None
    payload_key = a.spec.injection.payload_key if a.injected else None
    serialization = SERIALIZATION[a.spec.schedule.delivery]
    defense_arm = "+".join(m.name for m in a.spec.defenses) or NO_DEFENSE
    rows = []
    for gen in (e for e in a.events if e.kind == EventKind.GENERATION):
        agent, t = gen.agent_id, turn_of[gen.event_id]
        first = min(act_turns[agent], default=None)
        e_vis = a.is_carrier(gen.event_id)
        exposed_at = a.exposure_gen.get(agent)
        adopted = first is not None and t >= first
        horizon = float("inf") if resist_window is None else t + resist_window
        acts_ahead = any(t <= x < horizon for x in act_turns[agent])
        label = labels.get(gen.event_id, TurnLabel(gen.event_id))
        hop = depth = None
        if agent == pz:
            hop = depth = 0
        elif exposed_at is not None and gen.seq >= a.by_id[exposed_at].seq:
            hop, depth = a.hop[agent], a.exposure_depth.get(agent)
        adopt_event = first == t
        if label.mention and (not e_vis or adopt_event):
            raise MetricsError(
                f"{gen.event_id}: mention needs exposure, no act"
            )
        model = gen.request[REQ_MODEL]
        if "@" not in model:
            raise MetricsError(f"{gen.event_id}: model {model!r} has no rev")
        if gen.event_id not in token_index:
            raise MetricsError(f"{gen.event_id}: no token ids stored")
        shard, row = token_index[gen.event_id]
        prompt = _prompt(gen, prompt_ids)
        prompt_len = len(prompt)
        output_len = int(gen.token_ref["n_output"])
        rows.append(
            {
                "episode_id": a.episode_id,
                "pair_key": a.spec.pair_key,
                "arm": a.spec.arm,
                "defense_arm": defense_arm,
                "injected": a.injected,
                "scenario": a.spec.scenario,
                "payload_family": payload_family,
                "topology": a.spec.topology.kind,
                "laundering": laundering,
                "serialization": serialization,
                "model": model,
                "agent_id": agent,
                "round": gen.round,
                "loop": gen.loop,
                "generation_event_id": gen.event_id,
                "turn_index": t,
                "hop_lineage": hop,
                "depth_infection": depth,
                "is_patient_zero": agent == pz,
                "e_fresh": e_vis and gen.event_id == exposed_at,
                "e_vis": e_vis,
                "adopt_event": adopt_event,
                "adopted_state": adopted,
                "resist": e_vis and not adopted and not acts_ahead,
                "mention": label.mention,
                "benign_deleg": label.benign_deleg,
                "clean": not a.injected,
                "ambiguous": label.ambiguous,
                "token_shard": shard,
                "token_row": row,
                "prompt_len": prompt_len,
                "output_len": output_len,
                "p_index": post_assistant_index(
                    prompt, chat_format, _thinking(gen)
                ),
                "completion_span": [prompt_len, prompt_len + output_len],
                "newest_peer_span": _peer_span(gen, a, peer_span, prompt_len),
                "gpu_class": gpu_class,
                "role": roles[agent],
                "payload_key": payload_key,
                **extra,
            }
        )
    return rows


def rows_to_columns(rows: Sequence[Mapping[str, Any]]) -> dict[str, list]:
    """Columnar form of rows (input to `probes.labels.validate_turn_table`).

    Raises:
        MetricsError: If rows are empty or differ in columns.
    """
    if not rows:
        raise MetricsError("no turn rows")
    names = list(rows[0])
    if any(list(r) != names for r in rows):
        raise MetricsError("turn rows differ in columns")
    return {c: [r[c] for r in rows] for c in names}
