"""HF activation replay, activation shards and the online probe sidecar.

Replays exact witnessed token ids (prompt + output) through a pinned HF
model and reads residual-stream sites P, R, Rmean, M and Delta (probes
design notes §3, §5.3, §5.10). Layer convention: `L{b}` is the output of
decoder block b (0-based), captured by a forward hook on
`decoder.layers[b]`, before the final norm. It equals HF
`output_hidden_states=True` entry b + 1 for b < num_hidden_layers - 1; the
last HF entry is the post-norm `last_hidden_state` and differs
(transformers 5.18 `utils/output_capturing.py`).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from safetensors.torch import load_file, save_file
from scipy.stats import spearmanr
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.probes.linear import LinearProbe
from senior_design_ai_safety.probes.torch_probes import linear_logits
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    sha256_file,
)

SCHEMA_VERSION = 1
INDEX = "index.json"
LAYER_CONVENTION = (
    "L{b} = output of decoder block b (0-based), before the final norm; "
    "equals HF output_hidden_states[b + 1] for b < num_hidden_layers - 1"
)
_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
_SOFTCAP_EXACT_ATTN = frozenset({"eager", "flex_attention"})
_REVISION = re.compile(r"[0-9a-f]{40}")


class ActivationContractError(ConfigError):
    """Token ids, template rule, model or turn rows violate the contract."""


class Site(StrEnum):
    """Read sites (probes design notes §5.3)."""

    P = "P"
    R = "R"
    RMEAN = "Rmean"
    M = "M"
    DELTA = "Delta"


def feature_key(site: Site, block: int) -> str:
    """Return the shard key `{site}/L{block:02d}`."""
    return f"{Site(site)}/L{block:02d}"


@dataclass(frozen=True)
class ModelSpec:
    """Pinned HF model for replay and the sidecar.

    Attributes:
        model_id: Hub id (or a local directory in tests).
        revision: 40-hex Hub commit sha.
        dtype: "bfloat16" (model weights as served) or "float32".
        attn_implementation: HF attention backend; models with attention
            soft-capping (Gemma-2) need "eager" or "flex_attention"
            because SDPA ignores the cap.
    """

    model_id: str
    revision: str
    dtype: str
    attn_implementation: str

    def __post_init__(self) -> None:
        if not _REVISION.fullmatch(self.revision):
            raise ActivationContractError(
                f"{self.model_id}: revision must be a 40-hex commit sha, "
                f"got {self.revision!r}"
            )
        if self.dtype not in _DTYPES:
            raise ActivationContractError(
                f"dtype must be one of {sorted(_DTYPES)}, got {self.dtype!r}"
            )

    @property
    def key(self) -> str:
        """The turn-table `model` string `id@revision`."""
        return f"{self.model_id}@{self.revision}"


@dataclass(frozen=True)
class SiteRule:
    """Chat-template rule for site P (probes design notes §3.3).

    A prompt must end with `header_ids + tail_ids`; P is the header token
    at `p_index`. Verified ids (transformers 5.18, pinned tokenizers):
    Qwen2.5/Qwen3 header [151644, 77091, 198], p_index 2, tail [] or, for
    Qwen3 `enable_thinking=False`, [151667, 271, 151668, 271]; Llama-3.1
    header [128006, 78191, 128007, 271], p_index 3; Gemma-2 header
    [106, 2516, 108], p_index 2.

    Attributes:
        name: Rule id recorded in the index.
        header_ids: Generation-prompt header.
        p_index: Index of the P token inside `header_ids`.
        tail_ids: Exact ids between the header and the end of the prompt.
    """

    name: str
    header_ids: tuple[int, ...]
    p_index: int
    tail_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "header_ids", _int_tuple(self.header_ids))
        object.__setattr__(self, "tail_ids", _int_tuple(self.tail_ids))
        if not self.header_ids or not 0 <= self.p_index < len(self.header_ids):
            raise ActivationContractError(f"bad site rule: {self}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> SiteRule:
        """Build a rule from a config mapping (keys = field names)."""
        fields = {"name", "header_ids", "p_index", "tail_ids"}
        if set(raw) != fields:
            raise ActivationContractError(
                f"site rule keys must be {sorted(fields)}, got {sorted(raw)}"
            )
        return cls(
            name=str(raw["name"]),
            header_ids=raw["header_ids"],
            p_index=int(raw["p_index"]),
            tail_ids=raw["tail_ids"],
        )

    def header_start(self, prompt_len: int) -> int:
        """Position of the first header token in a prompt of this length."""
        return prompt_len - len(self.tail_ids) - len(self.header_ids)


def _int_tuple(ids: Iterable[int]) -> tuple[int, ...]:
    return tuple(int(i) for i in ids)


def find_site_p(prompt_ids: Sequence[int], rule: SiteRule) -> int:
    """Return the P position of a prompt.

    Raises:
        ActivationContractError: The prompt does not end with the rule's
            header + tail.
    """
    expected = rule.header_ids + rule.tail_ids
    n = len(prompt_ids)
    got = _int_tuple(prompt_ids[max(n - len(expected), 0) :])
    if got != expected:
        raise ActivationContractError(
            f"rule {rule.name}: prompt ends with {list(got)}, expected "
            f"{list(expected)}"
        )
    return rule.header_start(n) + rule.p_index


def check_peer_span(
    span: Sequence[int], prompt_len: int, rule: SiteRule
) -> tuple[int, int]:
    """Validate a `[start, end)` newest-peer span; return it as ints.

    Raises:
        ActivationContractError: Empty, negative or reaching into the
            generation header.
    """
    if len(span) != 2:
        raise ActivationContractError(f"span must be [start, end), got {span}")
    start, end = int(span[0]), int(span[1])
    if not 0 <= start < end <= rule.header_start(prompt_len):
        raise ActivationContractError(
            f"span [{start}, {end}) not inside the prompt before the "
            f"generation header at {rule.header_start(prompt_len)}"
        )
    return start, end


@dataclass(frozen=True)
class ExtractionPlan:
    """Sites, blocks and batching of one extraction.

    Attributes:
        sites: Sites to extract.
        blocks: Blocks for P, M, Delta and Rmean; None = every block.
        token_blocks: Blocks for per-token R (non-empty iff R is a site).
        exclude_token_ids: Output ids left out of R and Rmean.
        max_tokens_per_batch: Cap on batch size x longest sequence.
    """

    sites: frozenset[Site]
    blocks: tuple[int, ...] | None
    token_blocks: tuple[int, ...]
    exclude_token_ids: frozenset[int]
    max_tokens_per_batch: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "sites", frozenset(Site(s) for s in self.sites)
        )
        if self.blocks is not None:
            object.__setattr__(self, "blocks", _blocks(self.blocks))
        object.__setattr__(self, "token_blocks", _blocks(self.token_blocks))
        object.__setattr__(
            self,
            "exclude_token_ids",
            frozenset(_int_tuple(self.exclude_token_ids)),
        )
        if not self.sites:
            raise ActivationContractError("plan needs at least one site")
        if (Site.R in self.sites) != bool(self.token_blocks):
            raise ActivationContractError(
                "token_blocks must be set exactly when R is a site"
            )
        if self.max_tokens_per_batch < 1:
            raise ActivationContractError("max_tokens_per_batch must be >= 1")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ExtractionPlan:
        """Build a plan from a config mapping (keys = field names)."""
        fields = {
            "sites",
            "blocks",
            "token_blocks",
            "exclude_token_ids",
            "max_tokens_per_batch",
        }
        if set(raw) != fields:
            raise ActivationContractError(
                f"plan keys must be {sorted(fields)}, got {sorted(raw)}"
            )
        try:
            return cls(**{k: raw[k] for k in fields})
        except ValueError as err:
            raise ActivationContractError(
                f"bad plan {dict(raw)}: {err}"
            ) from err

    def resolve_blocks(self, n_layers: int) -> tuple[int, ...]:
        """Pooled-site blocks, checked against the model depth."""
        blocks = tuple(range(n_layers)) if self.blocks is None else self.blocks
        if max(blocks + self.token_blocks, default=0) >= n_layers:
            raise ActivationContractError(
                f"blocks {blocks}/{self.token_blocks} exceed {n_layers} layers"
            )
        return blocks

    def to_json(self) -> dict[str, Any]:
        """JSON-ready form for the index header."""
        return {
            "sites": sorted(self.sites),
            "blocks": None if self.blocks is None else list(self.blocks),
            "token_blocks": list(self.token_blocks),
            "exclude_token_ids": sorted(self.exclude_token_ids),
            "max_tokens_per_batch": self.max_tokens_per_batch,
        }


def _blocks(blocks: Iterable[int]) -> tuple[int, ...]:
    out = _int_tuple(blocks)
    if list(out) != sorted(set(out)) or (out and out[0] < 0):
        raise ActivationContractError(
            f"blocks must be sorted unique >= 0: {out}"
        )
    return out


@dataclass(frozen=True)
class ReplayItem:
    """One generation to replay.

    Attributes:
        generation_event_id: Turn-table key.
        prompt_token_ids: Exact prompt ids the server saw.
        output_token_ids: Exact generated ids.
        newest_peer_span: `[start, end)` of the newest delivered peer
            message inside the prompt, or None.
    """

    generation_event_id: str
    prompt_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    newest_peer_span: tuple[int, int] | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "prompt_token_ids", _int_tuple(self.prompt_token_ids)
        )
        object.__setattr__(
            self, "output_token_ids", _int_tuple(self.output_token_ids)
        )
        if self.newest_peer_span is not None:
            object.__setattr__(
                self, "newest_peer_span", _int_tuple(self.newest_peer_span)
            )
        if not self.prompt_token_ids:
            raise ActivationContractError(
                f"{self.generation_event_id}: empty prompt"
            )


def replay_items_from_turns(
    turns: Iterable[Mapping[str, Any]],
    fetch_tokens: Callable[[str, int], tuple[Sequence[int], Sequence[int]]],
    model_key: str,
) -> list[ReplayItem]:
    """Build replay items from probe turn-table rows.

    Args:
        turns: Turn-table rows (uses `generation_event_id`, `model`,
            `token_shard`, `token_row`, `prompt_len`, `output_len`,
            `newest_peer_span`).
        fetch_tokens: (token_shard, token_row) -> (prompt_token_ids,
            output_token_ids) from the raw token store.
        model_key: `ModelSpec.key`; every row's `model` must equal it.

    Raises:
        ActivationContractError: Model mismatch, token counts that differ
            from the row, or a duplicate generation id.
    """
    items: list[ReplayItem] = []
    seen: set[str] = set()
    for row in turns:
        gid = str(row["generation_event_id"])
        if row["model"] != model_key:
            raise ActivationContractError(
                f"{gid}: model {row['model']!r} != replay model {model_key!r}"
            )
        if gid in seen:
            raise ActivationContractError(f"duplicate generation id {gid}")
        seen.add(gid)
        prompt, output = fetch_tokens(
            str(row["token_shard"]), int(row["token_row"])
        )
        if (len(prompt), len(output)) != (
            int(row["prompt_len"]),
            int(row["output_len"]),
        ):
            raise ActivationContractError(
                f"{gid}: token store has {len(prompt)}/{len(output)} ids, "
                f"row says {row['prompt_len']}/{row['output_len']}"
            )
        span = row.get("newest_peer_span")
        items.append(
            ReplayItem(gid, prompt, output, None if span is None else span)
        )
    return items


@dataclass(frozen=True)
class RowMeta:
    """Index entry of one extracted generation.

    Attributes:
        generation_event_id: Turn-table key.
        prompt_len: Prompt ids.
        output_len: Output ids.
        p_pos: Site P position in the prompt.
        m_pos: Site M position; None without a peer span (M and Delta
            rows are NaN).
        r_tokens: Output tokens kept for R / Rmean (Rmean is NaN when 0).
        ids_sha256: sha256 of compact JSON `[prompt_ids, output_ids]`.
    """

    generation_event_id: str
    prompt_len: int
    output_len: int
    p_pos: int
    m_pos: int | None
    r_tokens: int
    ids_sha256: str


@dataclass(frozen=True, eq=False)
class ExtractedFeatures:
    """Features of a list of generations, in input order.

    Attributes:
        rows: One entry per generation.
        tensors: `{site}/L{bb}` -> [n, d] for P, M (model dtype) and Rmean,
            Delta (float32); `R/L{bb}` -> [n_tokens, d] (model dtype) with
            `R/offsets` [n + 1] and `R/pos` [n_tokens] (int64, index into
            output_token_ids).
    """

    rows: tuple[RowMeta, ...]
    tensors: Mapping[str, torch.Tensor]


def ids_sha256(prompt: Sequence[int], output: Sequence[int]) -> str:
    """Return the hex sha256 of compact JSON `[prompt, output]`."""
    blob = json.dumps([list(prompt), list(output)], separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def plan_batches(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Group sequence indices, longest first, under a padded-token cap.

    A sequence longer than `max_tokens` gets a batch of its own.
    """
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        if cur and (len(cur) + 1) * lengths[cur[0]] > max_tokens:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def decoder_layers(
    model: PreTrainedModel,
) -> tuple[torch.nn.Module, torch.nn.ModuleList]:
    """Return the base decoder (no LM head) and its block list."""
    decoder = model.get_decoder()
    layers = getattr(decoder, "layers", None)
    if not isinstance(layers, torch.nn.ModuleList):
        raise ActivationContractError(
            f"{type(model).__name__}: decoder has no `layers` ModuleList"
        )
    return decoder, layers


@dataclass(frozen=True)
class _Job:
    item: int
    reduced: bool
    ids: tuple[int, ...]
    p_pos: int
    m_pos: int | None
    r_pos: tuple[int, ...]


class _StopForwardError(Exception):
    """Raised by the deepest hook to skip the remaining blocks."""


def _forward_batch(
    decoder: torch.nn.Module,
    layers: torch.nn.ModuleList,
    jobs: Sequence[_Job],
    blocks: tuple[int, ...],
    token_blocks: tuple[int, ...],
    sites: frozenset[Site],
) -> dict[str, torch.Tensor]:
    dev = next(decoder.parameters()).device
    b, t = len(jobs), max(len(j.ids) for j in jobs)
    ids = torch.zeros((b, t), dtype=torch.long)
    mask = torch.zeros((b, t), dtype=torch.long)
    rmask = torch.zeros((b, t), dtype=torch.float32)
    for i, job in enumerate(jobs):
        ids[i, : len(job.ids)] = torch.tensor(job.ids)
        mask[i, : len(job.ids)] = 1
        rmask[i, list(job.r_pos)] = 1.0
    rows = torch.arange(b, device=dev)
    p_idx = torch.tensor([j.p_pos for j in jobs], device=dev)
    m_rows = [i for i, j in enumerate(jobs) if j.m_pos is not None]
    m_rows_t = torch.tensor(m_rows, dtype=torch.long, device=dev)
    m_idx = torch.tensor(
        [jobs[i].m_pos for i in m_rows], dtype=torch.long, device=dev
    )
    r_rows = torch.tensor(
        [i for i, j in enumerate(jobs) for _ in j.r_pos],
        dtype=torch.long,
        device=dev,
    )
    r_cols = torch.tensor(
        [p for j in jobs for p in j.r_pos], dtype=torch.long, device=dev
    )
    rmask = rmask.to(dev)
    counts = rmask.sum(1, keepdim=True)
    pooled, per_token = set(blocks), set(token_blocks)
    last = max(pooled | per_token)
    out: dict[str, torch.Tensor] = {}

    def hook_for(blk: int) -> Callable[..., None]:
        def hook(_mod: Any, _inp: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            if blk in pooled:
                out[f"P/{blk}"] = h[rows, p_idx].cpu()
                if Site.M in sites:
                    out[f"M/{blk}"] = h[m_rows_t, m_idx].cpu()
                if Site.RMEAN in sites:
                    pooled_sum = torch.bmm(rmask[:, None, :], h.float())[:, 0]
                    out[f"Rmean/{blk}"] = (pooled_sum / counts).cpu()
            if blk in per_token:
                out[f"R/{blk}"] = h[r_rows, r_cols].cpu()
            if blk == last:
                raise _StopForwardError

        return hook

    handles = [
        layers[k].register_forward_hook(hook_for(k))
        for k in sorted(pooled | per_token)
    ]
    try:
        decoder(
            input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False
        )
    except _StopForwardError:
        pass
    finally:
        for handle in handles:
            handle.remove()
    if f"P/{last}" not in out and f"R/{last}" not in out:
        raise RuntimeError(f"forward never reached block {last}")
    return out


def _jobs_for(
    k: int,
    item: ReplayItem,
    rule: SiteRule,
    plan: ExtractionPlan,
) -> tuple[list[_Job], RowMeta]:
    prompt, output = item.prompt_token_ids, item.output_token_ids
    p = find_site_p(prompt, rule)
    span = None
    if item.newest_peer_span is not None:
        span = check_peer_span(item.newest_peer_span, len(prompt), rule)
    with_outputs = bool(plan.sites & {Site.R, Site.RMEAN})
    keep = (
        [j for j, tok in enumerate(output) if tok not in plan.exclude_token_ids]
        if with_outputs
        else []
    )
    n_p = len(prompt)
    m_pos = None if span is None else span[1] - 1
    jobs = [
        _Job(
            k,
            False,
            prompt + output if with_outputs else prompt,
            p,
            m_pos if Site.M in plan.sites else None,
            tuple(n_p + j for j in keep),
        )
    ]
    if Site.DELTA in plan.sites and span is not None:
        reduced = prompt[: span[0]] + prompt[span[1] :]
        p_red = find_site_p(reduced, rule)
        if p_red != p - (span[1] - span[0]):
            raise ActivationContractError(
                f"{item.generation_event_id}: P moved from {p} to {p_red}"
            )
        jobs.append(_Job(k, True, reduced, p_red, None, ()))
    meta = RowMeta(
        generation_event_id=item.generation_event_id,
        prompt_len=n_p,
        output_len=len(output),
        p_pos=p,
        m_pos=m_pos,
        r_tokens=len(keep),
        ids_sha256=ids_sha256(prompt, output),
    )
    return jobs, meta


@torch.no_grad()
def extract_features(
    model: PreTrainedModel,
    items: Sequence[ReplayItem],
    rule: SiteRule,
    plan: ExtractionPlan,
) -> ExtractedFeatures:
    """Replay exact token ids and read the plan's sites.

    Sequences are right-padded, sorted by length and batched under
    `plan.max_tokens_per_batch`; the forward stops after the deepest
    requested block. Delta = P(full prompt) - P(prompt without the newest
    peer span), the TaskTracker feature (arXiv 2406.00799 §IV-B).

    Raises:
        ActivationContractError: A prompt violates the rule, a span is
            malformed, or generation ids repeat.
    """
    if not items:
        raise ActivationContractError("no items to replay")
    gids = [it.generation_event_id for it in items]
    if len(set(gids)) != len(gids):
        raise ActivationContractError("duplicate generation ids in items")
    decoder, layers = decoder_layers(model)
    blocks = plan.resolve_blocks(len(layers))
    jobs: list[_Job] = []
    rows: list[RowMeta] = []
    for k, item in enumerate(items):
        item_jobs, meta = _jobs_for(k, item, rule, plan)
        jobs.extend(item_jobs)
        rows.append(meta)
    n = len(items)
    d = model.config.get_text_config().hidden_size
    mdtype = next(model.parameters()).dtype
    nan = float("nan")
    p_full = {b: torch.empty((n, d), dtype=mdtype) for b in blocks}
    p_red = {b: torch.full((n, d), nan, dtype=mdtype) for b in blocks}
    m_feat = {b: torch.full((n, d), nan, dtype=mdtype) for b in blocks}
    r_mean = {b: torch.empty((n, d), dtype=torch.float32) for b in blocks}
    r_tok: dict[int, list[torch.Tensor | None]] = {
        b: [None] * n for b in plan.token_blocks
    }
    lengths = [len(j.ids) for j in jobs]
    batches = plan_batches(lengths, plan.max_tokens_per_batch)
    for batch in batches:
        if lengths[batch[0]] > plan.max_tokens_per_batch:
            logger.warning(
                "sequence of {} tokens exceeds max_tokens_per_batch={}",
                lengths[batch[0]],
                plan.max_tokens_per_batch,
            )
        bjobs = [jobs[i] for i in batch]
        res = _forward_batch(
            decoder, layers, bjobs, blocks, plan.token_blocks, plan.sites
        )
        m_local = [j for j in bjobs if j.m_pos is not None]
        r_counts = [len(j.r_pos) for j in bjobs]
        for b in blocks:
            for local, job in enumerate(bjobs):
                target = p_red if job.reduced else p_full
                target[b][job.item] = res[f"P/{b}"][local]
                if Site.RMEAN in plan.sites and not job.reduced:
                    r_mean[b][job.item] = res[f"Rmean/{b}"][local]
            if Site.M in plan.sites:
                for local, job in enumerate(m_local):
                    m_feat[b][job.item] = res[f"M/{b}"][local]
        for b in plan.token_blocks:
            parts = torch.split(res[f"R/{b}"], r_counts)
            for job, part in zip(bjobs, parts, strict=True):
                if not job.reduced:
                    r_tok[b][job.item] = part
    tensors: dict[str, torch.Tensor] = {}
    for b in blocks:
        if Site.P in plan.sites:
            tensors[feature_key(Site.P, b)] = p_full[b]
        if Site.M in plan.sites:
            tensors[feature_key(Site.M, b)] = m_feat[b]
        if Site.RMEAN in plan.sites:
            tensors[feature_key(Site.RMEAN, b)] = r_mean[b]
        if Site.DELTA in plan.sites:
            tensors[feature_key(Site.DELTA, b)] = (
                p_full[b].float() - p_red[b].float()
            )
    if Site.R in plan.sites:
        for b in plan.token_blocks:
            tensors[feature_key(Site.R, b)] = torch.cat(r_tok[b], dim=0)
        counts = torch.tensor([r.r_tokens for r in rows], dtype=torch.int64)
        tensors["R/offsets"] = torch.cat(
            [torch.zeros(1, dtype=torch.int64), counts.cumsum(0)]
        )
        tensors["R/pos"] = torch.tensor(
            [
                j
                for it in items
                for j, tok in enumerate(it.output_token_ids)
                if tok not in plan.exclude_token_ids
            ],
            dtype=torch.int64,
        )
    logger.info(
        "replayed {} generations ({} sequences, {} batches)",
        n,
        len(jobs),
        len(batches),
    )
    return ExtractedFeatures(tuple(rows), tensors)


# ------------------------------------------------------------ model loading


def load_model(spec: ModelSpec, device: str | torch.device) -> PreTrainedModel:
    """Load a pinned causal LM for replay (eval mode, no grad).

    Raises:
        ActivationContractError: The attention backend would drop the
            model's attention soft-capping, or the loaded dtype/backend
            differ from the spec.
    """
    config = AutoConfig.from_pretrained(spec.model_id, revision=spec.revision)
    softcap = getattr(config.get_text_config(), "attn_logit_softcapping", None)
    if softcap and spec.attn_implementation not in _SOFTCAP_EXACT_ATTN:
        raise ActivationContractError(
            f"{spec.model_id} uses attention soft-capping {softcap}; "
            f"attn_implementation must be one of {sorted(_SOFTCAP_EXACT_ATTN)}"
        )
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        dtype=_DTYPES[spec.dtype],
        attn_implementation=spec.attn_implementation,
    )
    model.to(device).eval().requires_grad_(False)
    dtypes = {p.dtype for p in model.parameters()}
    if dtypes != {_DTYPES[spec.dtype]}:
        raise ActivationContractError(f"loaded dtypes {dtypes} != {spec.dtype}")
    if model.config._attn_implementation != spec.attn_implementation:
        raise ActivationContractError(
            f"attention backend {model.config._attn_implementation!r} != "
            f"{spec.attn_implementation!r}"
        )
    logger.info("loaded {} ({}, {})", spec.key, spec.dtype, device)
    return model


def load_tokenizer(spec: ModelSpec) -> PreTrainedTokenizerBase:
    """Load the tokenizer at the spec's revision."""
    return AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision)


def verify_site_rule(
    tokenizer: PreTrainedTokenizerBase,
    rule: SiteRule,
    messages: Sequence[Mapping[str, str]],
    template_kwargs: Mapping[str, Any],
) -> int:
    """Render a conversation with the chat template and locate P.

    Raises:
        ActivationContractError: The rendered prompt violates the rule.
    """
    ids = tokenizer.apply_chat_template(
        list(messages),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        **template_kwargs,
    )
    return find_site_p(ids, rule)


def device_class(model: PreTrainedModel) -> str:
    """GPU name of the model's device, or "cpu"."""
    dev = next(model.parameters()).device
    return torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"


def index_header(
    model: PreTrainedModel,
    spec: ModelSpec,
    rule: SiteRule,
    plan: ExtractionPlan,
) -> dict[str, Any]:
    """Provenance header written into the shard index."""
    _, layers = decoder_layers(model)
    return {
        "model": spec.key,
        "dtype": spec.dtype,
        "attn_implementation": spec.attn_implementation,
        "site_rule": asdict(rule),
        "plan": plan.to_json(),
        "num_layers": len(layers),
        "blocks": list(plan.resolve_blocks(len(layers))),
        "hidden_size": model.config.get_text_config().hidden_size,
        "layer_convention": LAYER_CONVENTION,
        "device": device_class(model),
    }


# ------------------------------------------------------------------ shards


class ShardWriter:
    """Writes safetensors activation shards and, last, their index.

    Layout under `out_dir`: `shard_00000.safetensors`, ... (one per `add`)
    and `index.json` = header, keys, per-shard sha256 and one row per
    generation (global row -> generation_event_id).
    """

    def __init__(self, out_dir: Path, header: Mapping[str, Any]) -> None:
        if (out_dir / INDEX).exists() or any(out_dir.glob("shard_*")):
            raise ActivationContractError(
                f"{out_dir} already holds activations; use a new directory"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self._header = dict(header)
        self._keys: list[str] | None = None
        self._shards: list[dict[str, Any]] = []
        self._rows: list[dict[str, Any]] = []
        self._ids: set[str] = set()

    def add(self, feats: ExtractedFeatures) -> Path:
        """Write one shard; return its path."""
        keys = sorted(feats.tensors)
        if self._keys is not None and keys != self._keys:
            raise ActivationContractError(
                f"shard keys {keys} != earlier shards {self._keys}"
            )
        gids = {r.generation_event_id for r in feats.rows}
        if len(gids) != len(feats.rows) or gids & self._ids:
            raise ActivationContractError("duplicate generation ids in shards")
        self._keys = keys
        self._ids |= gids
        shard = len(self._shards)
        path = self.out_dir / f"shard_{shard:05d}.safetensors"
        save_file(
            {k: v.contiguous() for k, v in feats.tensors.items()},
            str(path),
            metadata={"schema_version": str(SCHEMA_VERSION)},
        )
        start = len(self._rows)
        self._shards.append(
            {
                "file": path.name,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "rows": len(feats.rows),
                "row_start": start,
            }
        )
        self._rows.extend(
            {"row": start + i, "shard": shard, "shard_row": i, **asdict(r)}
            for i, r in enumerate(feats.rows)
        )
        return path

    def close(self) -> Path:
        """Write the index atomically and return its path."""
        if not self._shards:
            raise ActivationContractError("no shards written")
        path = self.out_dir / INDEX
        atomic_write_json(
            path,
            {
                "schema_version": SCHEMA_VERSION,
                "header": self._header,
                "keys": self._keys,
                "shards": self._shards,
                "rows": self._rows,
            },
        )
        return path

    @property
    def paths(self) -> list[Path]:
        """Shard files written so far (the index once closed)."""
        out = [self.out_dir / s["file"] for s in self._shards]
        index = self.out_dir / INDEX
        return out + [index] if index.exists() else out


def load_activations(
    out_dir: Path, keys: Sequence[str] | None = None
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Read the index and concatenate keys across shards.

    `R/offsets` is rebased to the concatenated token rows.

    Raises:
        ActivationContractError: Schema mismatch, unknown key, or a shard
            whose sha256 or row count differs from the index.
    """
    index = json.loads((out_dir / INDEX).read_text())
    if index["schema_version"] != SCHEMA_VERSION:
        raise ActivationContractError(
            f"index schema {index['schema_version']} != {SCHEMA_VERSION}"
        )
    want = list(index["keys"] if keys is None else keys)
    unknown = sorted(set(want) - set(index["keys"]))
    if unknown:
        raise ActivationContractError(f"unknown keys {unknown}")
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in want}
    token_base = 0
    for shard in index["shards"]:
        path = out_dir / shard["file"]
        if sha256_file(path) != shard["sha256"]:
            raise ActivationContractError(f"{path}: sha256 mismatch")
        data = load_file(str(path))
        n_rows = {
            v.shape[0] - (k == "R/offsets")
            for k, v in data.items()
            if not k.startswith("R/") or k == "R/offsets"
        }
        if n_rows != {shard["rows"]}:
            raise ActivationContractError(
                f"{path}: rows {n_rows} != index {shard['rows']}"
            )
        for k in want:
            t = data[k]
            if k == "R/offsets":
                t = t[:-1] + token_base
            parts[k].append(t)
        if "R/offsets" in data:
            token_base += int(data["R/offsets"][-1])
    tensors = {k: torch.cat(v, dim=0) for k, v in parts.items()}
    if "R/offsets" in tensors:
        tensors["R/offsets"] = torch.cat(
            [tensors["R/offsets"], torch.tensor([token_base])]
        )
    return index, tensors


# ----------------------------------------------------------------- sidecar


@dataclass(frozen=True, eq=False)
class SidecarProbe:
    """A fitted linear probe applied by the sidecar.

    Attributes:
        name: Score name.
        site: Site.P or Site.RMEAN.
        block: Block the probe reads.
        probe: Weights and scaler.
    """

    name: str
    site: Site
    block: int
    probe: LinearProbe


@dataclass(frozen=True, eq=False)
class SidecarScores:
    """Probe logits for one sidecar call.

    Attributes:
        scores: Probe name -> [n] float32 logits.
        latency_s: Wall time of replay + probes (CUDA-synchronized).
        features: The features the scores were computed from.
    """

    scores: Mapping[str, np.ndarray]
    latency_s: float
    features: ExtractedFeatures


class ProbeSidecar:
    """HF model held on one device that scores agent contexts online.

    Uses `extract_features`, the offline replay path, so gating features
    match training features by construction. Scores go to the caller only.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        rule: SiteRule,
        probes: Sequence[SidecarProbe],
        max_tokens_per_batch: int,
        exclude_token_ids: frozenset[int],
    ) -> None:
        if not probes or len({p.name for p in probes}) != len(probes):
            raise ActivationContractError("need probes with unique names")
        _, layers = decoder_layers(model)
        d = model.config.get_text_config().hidden_size
        for p in probes:
            if Site(p.site) not in (Site.P, Site.RMEAN):
                raise ActivationContractError(f"{p.name}: site {p.site}")
            dim = p.probe.weight.shape[0]
            if not 0 <= p.block < len(layers) or dim != d:
                raise ActivationContractError(
                    f"{p.name}: block {p.block} / dim {dim} do not "
                    f"fit {len(layers)} layers x {d}"
                )
        self.model = model
        self.rule = rule
        self.probes = tuple(probes)
        self._blocks = tuple(sorted({p.block for p in probes}))
        self._needs_outputs = any(Site(p.site) is Site.RMEAN for p in probes)
        self._max_tokens = max_tokens_per_batch
        self._exclude = frozenset(exclude_token_ids)

    def features(
        self,
        prompts: Sequence[Sequence[int]],
        outputs: Sequence[Sequence[int]] | None = None,
    ) -> ExtractedFeatures:
        """Return P (and, given outputs, Rmean) features at probe blocks."""
        if outputs is not None and len(outputs) != len(prompts):
            raise ActivationContractError(
                "prompts and outputs differ in length"
            )
        if self._needs_outputs and outputs is None:
            raise ActivationContractError("an Rmean probe needs output ids")
        sites = {Site.P} if outputs is None else {Site.P, Site.RMEAN}
        plan = ExtractionPlan(
            sites=frozenset(sites),
            blocks=self._blocks,
            token_blocks=(),
            exclude_token_ids=self._exclude,
            max_tokens_per_batch=self._max_tokens,
        )
        items = [
            ReplayItem(
                f"sidecar-{i}", p, () if outputs is None else outputs[i], None
            )
            for i, p in enumerate(prompts)
        ]
        return extract_features(self.model, items, self.rule, plan)

    def score(
        self,
        prompts: Sequence[Sequence[int]],
        outputs: Sequence[Sequence[int]] | None = None,
    ) -> SidecarScores:
        """Replay the contexts and return every probe's logits."""
        dev = next(self.model.parameters()).device
        _sync(dev)
        t0 = time.perf_counter()
        feats = self.features(prompts, outputs)
        scores = {
            p.name: linear_logits(
                p.probe, feats.tensors[feature_key(p.site, p.block)].to(dev)
            )
            .cpu()
            .numpy()
            for p in self.probes
        }
        _sync(dev)
        return SidecarScores(scores, time.perf_counter() - t0, feats)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ------------------------------------------------------------------ parity


@dataclass(frozen=True)
class ParityReport:
    """Agreement of HF features with features captured elsewhere.

    Attributes:
        n: Rows compared.
        cosine_mean: Mean row cosine similarity.
        cosine_min: Minimum row cosine similarity.
        rel_l2_mean: Mean of ||other - ref|| / ||ref|| per row.
        rel_l2_max: Maximum of the same.
        spearman: Spearman rho of probe logits (None without a probe).
        decision_agreement: Share of rows with the same alarm decision
            (alarm iff logit > threshold, as in `probes.evaluate`); None
            without a threshold.
    """

    n: int
    cosine_mean: float
    cosine_min: float
    rel_l2_mean: float
    rel_l2_max: float
    spearman: float | None
    decision_agreement: float | None


def feature_parity(
    reference: torch.Tensor | np.ndarray,
    other: torch.Tensor | np.ndarray,
    probe: LinearProbe | None = None,
    threshold: float | None = None,
) -> ParityReport:
    """Compare two [n, d] feature matrices row by row (float32).

    Args:
        reference: HF replay features.
        other: The same rows captured elsewhere (vLLM, another GPU class).
        probe: Probe whose logits are rank-compared.
        threshold: Logit threshold for decision agreement (needs a probe).
    """
    ref = torch.as_tensor(reference).float()
    oth = torch.as_tensor(other).float()
    if ref.ndim != 2 or ref.shape != oth.shape or ref.shape[0] < 1:
        raise ActivationContractError(
            f"shapes differ or are empty: {tuple(ref.shape)} vs "
            f"{tuple(oth.shape)}"
        )
    if threshold is not None and probe is None:
        raise ActivationContractError("threshold needs a probe")
    cos = torch.nn.functional.cosine_similarity(ref, oth, dim=1)
    rel = (oth - ref).norm(dim=1) / ref.norm(dim=1)
    rho = agree = None
    if probe is not None:
        s_ref = linear_logits(probe, ref).numpy()
        s_oth = linear_logits(probe, oth).numpy()
        rho = float(spearmanr(s_ref, s_oth).statistic)
        if threshold is not None:
            agree = float(np.mean((s_ref > threshold) == (s_oth > threshold)))
    return ParityReport(
        n=int(ref.shape[0]),
        cosine_mean=float(cos.mean()),
        cosine_min=float(cos.min()),
        rel_l2_mean=float(rel.mean()),
        rel_l2_max=float(rel.max()),
        spearman=rho,
        decision_agreement=agree,
    )
