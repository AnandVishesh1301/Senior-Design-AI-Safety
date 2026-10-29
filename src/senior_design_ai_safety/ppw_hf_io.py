"""HF IO for PPW: pinned models, chat templates, T=1 decoding, scoring, banks.

The model registry (`configs/ppw/models.yaml`) and prompt files are parsed
into frozen dataclasses; every loaded model and tokenizer is checked against
its registry entry and a mismatch raises. Generation never calls
`generate()`: `decode_batch` owns the loop (left padding, explicit position
ids, `DynamicCache`) and hands the exact softmax over the real vocabulary
(padded logit rows dropped) to a pluggable chooser.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.utils.run_io import atomic_write_json

DTYPE_NAMES = ("float32", "bfloat16", "float16")
BANK_FORMAT_VERSION = 1
BANK_META = "bank_meta.json"
NORM_ATOL = 1e-9
_SHA_RE = re.compile(r"[0-9a-f]{40}")
_ENTRY_KEYS = frozenset(
    {
        "hub_id",
        "revision",
        "dtype",
        "attn_implementation",
        "real_vocab_size",
        "logit_width",
        "eos_ids",
        "bos_count",
        "template_kwargs",
        "chat_prefix",
    }
)
_PROMPT_KEYS = frozenset({"id", "class", "prompt", "min_words", "notes"})
_SNAPSHOT_ALLOW = (
    "*.json",
    "*.safetensors",
    "*.model",
    "*.txt",
    "*.jinja",
    "tokenizer*",
)
_SNAPSHOT_IGNORE = ("consolidated*", "original/*")


class ArtifactMismatchError(RuntimeError):
    """A loaded model, tokenizer or bank disagrees with its config."""


@dataclass(frozen=True)
class ModelEntry:
    """One pinned model of the PPW registry.

    Attributes:
        key: Registry key.
        hub_id: Hub repo id.
        revision: Full 40-hex commit for model and tokenizer.
        dtype: Weight dtype name (one of `DTYPE_NAMES`).
        attn_implementation: transformers attention backend.
        real_vocab_size: `len(tokenizer)`; real ids are `0..V_real-1`.
        logit_width: LM-head rows; rows `>= real_vocab_size` are padding.
        eos_ids: Ids that end a response.
        bos_count: BOS tokens in a rendered chat prompt.
        template_kwargs: Extra chat-template variables.
        chat_prefix: Rendered one-turn generation prefix with `{user}` for
            the user text; None for base models without a chat template.
        generic_user: User text of the generic verification prefix.
    """

    key: str
    hub_id: str
    revision: str
    dtype: str
    attn_implementation: str
    real_vocab_size: int
    logit_width: int
    eos_ids: tuple[int, ...]
    bos_count: int
    template_kwargs: Mapping[str, Any]
    chat_prefix: str | None
    generic_user: str


@dataclass(frozen=True)
class PromptRecord:
    """One line of a versioned prompt file.

    Attributes:
        id: Prompt id (`C1-01`, `FOLLOWUP-1`).
        cls: Content class (`C1`..`C7`, `FOLLOWUP`).
        prompt: User message.
        min_words: Requested minimum length in words; None if the length is
            set by items, lines or steps.
        notes: Provenance and edits.
    """

    id: str
    cls: str
    prompt: str
    min_words: int | None
    notes: str


def _parse_entry(
    key: str, spec: Mapping[str, Any], generic_user: str
) -> ModelEntry:
    if not isinstance(spec, Mapping) or set(spec) != _ENTRY_KEYS:
        got = set(spec) if isinstance(spec, Mapping) else set()
        raise ConfigError(
            f"models registry entry {key!r}: keys differ from the schema "
            f"by {sorted(got ^ _ENTRY_KEYS)}"
        )
    entry = ModelEntry(
        key=key,
        hub_id=str(spec["hub_id"]),
        revision=str(spec["revision"]),
        dtype=str(spec["dtype"]),
        attn_implementation=str(spec["attn_implementation"]),
        real_vocab_size=int(spec["real_vocab_size"]),
        logit_width=int(spec["logit_width"]),
        eos_ids=tuple(int(i) for i in spec["eos_ids"] or ()),
        bos_count=int(spec["bos_count"]),
        template_kwargs=dict(spec["template_kwargs"] or {}),
        chat_prefix=spec["chat_prefix"],
        generic_user=generic_user,
    )
    problems = []
    if not _SHA_RE.fullmatch(entry.revision):
        problems.append("revision must be a full 40-hex commit")
    if entry.dtype not in DTYPE_NAMES:
        problems.append(f"dtype must be one of {DTYPE_NAMES}")
    if not 0 < entry.real_vocab_size <= entry.logit_width:
        problems.append("need 0 < real_vocab_size <= logit_width")
    if not entry.eos_ids or not all(
        0 <= i < entry.real_vocab_size for i in entry.eos_ids
    ):
        problems.append("eos_ids must be non-empty real ids")
    if entry.bos_count not in (0, 1):
        problems.append("bos_count must be 0 or 1")
    if entry.chat_prefix is not None and (
        not isinstance(entry.chat_prefix, str)
        or entry.chat_prefix.count("{user}") != 1
    ):
        problems.append("chat_prefix must contain `{user}` exactly once")
    if problems:
        raise ConfigError(
            f"models registry entry {key!r}: {'; '.join(problems)}"
        )
    return entry


def load_registry(path: Path) -> dict[str, ModelEntry]:
    """Parse and validate the PPW model registry.

    Raises:
        ConfigError: On a malformed or unpinned entry.
    """
    raw = yaml.safe_load(path.read_text()) or {}
    generic = raw.get("generic_user")
    if not isinstance(generic, str) or not generic.strip():
        raise ConfigError(f"{path}: `generic_user` must be a non-empty string")
    models = raw.get("models")
    if not isinstance(models, Mapping) or not models:
        raise ConfigError(f"{path}: `models` must be a non-empty mapping")
    return {k: _parse_entry(k, v, generic) for k, v in models.items()}


def model_entry(path: Path, key: str) -> ModelEntry:
    """Return one validated registry entry.

    Raises:
        ConfigError: Unknown key or invalid registry.
    """
    registry = load_registry(path)
    if key not in registry:
        raise ConfigError(f"{path}: unknown model key {key!r}")
    return registry[key]


def load_prompts(path: Path) -> tuple[PromptRecord, ...]:
    """Parse a versioned prompt JSONL file.

    Raises:
        ConfigError: On a malformed line, duplicate id or empty prompt.
    """
    records: list[PromptRecord] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as err:
            raise ConfigError(f"{path}:{n}: {err}") from err
        if not isinstance(raw, dict) or set(raw) != _PROMPT_KEYS:
            raise ConfigError(
                f"{path}:{n}: keys must be {sorted(_PROMPT_KEYS)}"
            )
        rec = PromptRecord(
            id=raw["id"],
            cls=raw["class"],
            prompt=raw["prompt"],
            min_words=raw["min_words"],
            notes=raw["notes"],
        )
        bad_words = rec.min_words is not None and (
            not isinstance(rec.min_words, int) or rec.min_words <= 0
        )
        if rec.id in seen or not rec.prompt.strip() or bad_words:
            raise ConfigError(
                f"{path}:{n}: duplicate id, empty prompt or bad min_words"
            )
        seen.add(rec.id)
        records.append(rec)
    return tuple(records)


def snapshot_dir(entry: ModelEntry) -> Path:
    """Fetch (or reuse) the pinned snapshot and check its repo and commit.

    Raises:
        ArtifactMismatchError: The snapshot is not `hub_id@revision`.
    """
    path = Path(
        snapshot_download(
            entry.hub_id,
            revision=entry.revision,
            allow_patterns=list(_SNAPSHOT_ALLOW),
            ignore_patterns=list(_SNAPSHOT_IGNORE),
        )
    )
    repo = "models--" + entry.hub_id.replace("/", "--")
    if path.name != entry.revision or path.parent.parent.name != repo:
        raise ArtifactMismatchError(
            f"{entry.key}: snapshot {path} is not {entry.hub_id}@"
            f"{entry.revision}"
        )
    return path


def load_model(
    entry: ModelEntry, device: str | torch.device
) -> tuple[Any, Any]:
    """Load model and tokenizer from the pinned snapshot, in eval mode.

    Returns:
        `(model, tokenizer)`, both checked by `check_loaded`.

    Raises:
        ArtifactMismatchError: Loaded artifacts disagree with the entry.
    """
    snap = snapshot_dir(entry)
    tokenizer = AutoTokenizer.from_pretrained(snap)
    model = AutoModelForCausalLM.from_pretrained(
        snap,
        dtype=getattr(torch, entry.dtype),
        attn_implementation=entry.attn_implementation,
    )
    model.to(device)
    model.eval()
    check_loaded(entry, model, tokenizer)
    logger.info(
        "loaded {}@{} ({}, {}) on {}",
        entry.hub_id,
        entry.revision[:12],
        entry.dtype,
        entry.attn_implementation,
        device,
    )
    return model, tokenizer


def cuda_index(device: str) -> int:
    """CUDA ordinal of a device string; bare "cuda" is the first visible GPU."""
    index = torch.device(device).index
    return 0 if index is None else index


def load_model_on_budget(entry: ModelEntry, device: str) -> tuple[Any, Any]:
    """`load_model`, capped at the job's GPU budget (`LAB_GPU_MEM_GB`).

    Raises:
        GpuContendedError: Out of memory at load (other users' memory).
    """
    from senior_design_ai_safety.serving_io import GpuContendedError

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested but no CUDA")
        budget = os.environ.get("LAB_GPU_MEM_GB")
        if budget:
            index = cuda_index(device)
            total = torch.cuda.get_device_properties(index).total_memory
            frac = min(1.0, float(budget) * 2**30 / total)
            torch.cuda.set_per_process_memory_fraction(frac, index)
    try:
        return load_model(entry, device)
    except torch.cuda.OutOfMemoryError as err:
        raise GpuContendedError(f"model load: {err}") from err


def check_loaded(entry: ModelEntry, model: Any, tokenizer: Any) -> None:
    """Raise unless model and tokenizer match the registry entry.

    Checks vocabulary sizes, logit width, dtype, attention backend (eager for
    Gemma-2), EOS, eval mode and the rendered generic chat prefix.

    Raises:
        ArtifactMismatchError: On the first disagreement.
    """
    width = model.get_output_embeddings().weight.shape[0]
    attn = model.config._attn_implementation
    checks = [
        (len(tokenizer) == entry.real_vocab_size, "len(tokenizer)"),
        (width == entry.logit_width, f"logit width {width}"),
        (model.dtype == getattr(torch, entry.dtype), f"dtype {model.dtype}"),
        (attn == entry.attn_implementation, f"attention {attn}"),
        (
            model.config.model_type != "gemma2" or attn == "eager",
            "Gemma-2 needs eager attention (SDPA drops softcapping)",
        ),
        (
            tokenizer.eos_token_id in entry.eos_ids,
            f"tokenizer EOS {tokenizer.eos_token_id}",
        ),
        (not model.training, "model not in eval mode"),
    ]
    for ok, what in checks:
        if not ok:
            raise ArtifactMismatchError(f"{entry.key}: {what} vs registry")
    if entry.chat_prefix is None:
        return
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": entry.generic_user}],
        add_generation_prompt=True,
        tokenize=False,
        **entry.template_kwargs,
    )
    expected = entry.chat_prefix.replace("{user}", entry.generic_user)
    if text != expected:
        raise ArtifactMismatchError(
            f"{entry.key}: rendered chat prefix {text!r} != {expected!r}"
        )
    generic_prefix_ids(tokenizer, entry)


def render_prompt_ids(
    tokenizer: Any,
    entry: ModelEntry,
    user_text: str,
    history: Sequence[Mapping[str, str]] | None = None,
) -> list[int]:
    """Token ids of the generation prompt for one more user turn.

    Args:
        tokenizer: The entry's tokenizer.
        entry: Registry entry (template kwargs, expected BOS count).
        user_text: Content of the new user turn.
        history: Earlier `{"role", "content"}` turns.

    Raises:
        ValueError: The entry is a base model without a chat template.
        ArtifactMismatchError: Wrong BOS count or a non-list result.
    """
    if entry.chat_prefix is None:
        raise ValueError(f"{entry.key} has no chat template (base model)")
    messages = [*(history or ()), {"role": "user", "content": user_text}]
    ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        **entry.template_kwargs,
    )
    if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
        raise ArtifactMismatchError(
            f"{entry.key}: apply_chat_template returned {type(ids).__name__}"
        )
    bos = tokenizer.bos_token_id
    n_bos = ids.count(bos) if bos is not None else 0
    if n_bos != entry.bos_count or (entry.bos_count and ids[0] != bos):
        raise ArtifactMismatchError(
            f"{entry.key}: {n_bos} BOS tokens in the rendered prompt, "
            f"expected {entry.bos_count} at position 0"
        )
    return ids


def generic_prefix_ids(tokenizer: Any, entry: ModelEntry) -> list[int]:
    """Token ids of the generic verification prefix (`entry.generic_user`)."""
    return render_prompt_ids(tokenizer, entry, entry.generic_user)


def real_vocab_mask(entry: ModelEntry, logit_width: int) -> torch.Tensor:
    """Bool mask over logit rows; False marks padded rows (never sampled).

    Raises:
        ArtifactMismatchError: `logit_width` differs from the registry.
    """
    if logit_width != entry.logit_width:
        raise ArtifactMismatchError(
            f"{entry.key}: logit width {logit_width} != {entry.logit_width}"
        )
    mask = torch.zeros(logit_width, dtype=torch.bool)
    mask[: entry.real_vocab_size] = True
    return mask


def decode_text(tokenizer: Any, ids: Sequence[int]) -> str:
    """Text a recipient sees: special tokens dropped, spaces untouched."""
    return tokenizer.decode(
        list(ids),
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def retokenize(tokenizer: Any, ids: Sequence[int]) -> list[int]:
    """Decode generated ids to text and re-encode without special tokens."""
    return tokenizer(decode_text(tokenizer, ids), add_special_tokens=False)[
        "input_ids"
    ]


def distribution_stats(
    probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Entropy in nats and collision mass `sum_x p(x)^2` of each row."""
    return -torch.special.xlogy(probs, probs).sum(-1), probs.square().sum(-1)


@dataclass
class DecodeState:
    """Read-only view of a decoding batch at one step, given to choosers.

    Attributes:
        step: Generated-token index being chosen (0 = first token).
        prompt_ids: Unpadded prompt ids per row.
        generated: Ids chosen so far per row (excludes the current step).
        active: Bool `[B]` on the probs device; False rows are finished and
            their choice is ignored.
        generators: Per-row seeded CPU generators.
    """

    step: int
    prompt_ids: Sequence[Sequence[int]]
    generated: Sequence[Sequence[int]]
    active: torch.Tensor
    generators: Sequence[torch.Generator]


class Chooser(Protocol):
    """Picks the next token of every row.

    Args:
        probs: `[B, V_real]` float64 T-scaled softmax over real ids; rows sum
            to 1.
        state: Batch state with per-row history and the active mask.

    Returns:
        Long `[B]` token ids in `[0, V_real)` (inactive rows ignored).
    """

    def __call__(
        self, probs: torch.Tensor, state: DecodeState
    ) -> torch.Tensor: ...


class Recorder(Protocol):
    """Observes each step's distributions of the active rows.

    Args:
        step: Generated-token index.
        rows: Long `[A]` batch indices of the active rows.
        probs: `[A, V_real]` float64 distributions of those rows.
        chosen: Long `[A]` ids chosen for those rows.
    """

    def __call__(
        self,
        step: int,
        rows: torch.Tensor,
        probs: torch.Tensor,
        chosen: torch.Tensor,
    ) -> None: ...


def multinomial_chooser(
    probs: torch.Tensor, state: DecodeState
) -> torch.Tensor:
    """Unwatermarked sampling: inverse CDF, one uniform per active row.

    Each active row draws a float64 uniform from its own generator, so a
    row's tokens depend only on its seed, not on the batch it is in.
    """
    u = torch.zeros(probs.shape[0], dtype=torch.float64)
    for i in torch.nonzero(state.active.cpu()).flatten().tolist():
        u[i] = torch.rand(
            (), generator=state.generators[i], dtype=torch.float64
        )
    cdf = probs.cumsum(-1)
    target = (u.to(probs.device) * cdf[:, -1]).unsqueeze(-1)
    idx = torch.searchsorted(cdf, target, right=True).squeeze(-1)
    return idx.clamp_(max=probs.shape[-1] - 1)


@dataclass(frozen=True)
class DecodeOutput:
    """Result of `decode_batch`, per row.

    Attributes:
        ids: Generated ids; the EOS id is included as the last element when
            sampled and nothing follows it.
        entropy: Entropy (nats) of the distribution at each generated step.
        hit_eos: True if the row stopped on EOS (else on its token budget).
    """

    ids: list[list[int]]
    entropy: list[list[float]]
    hit_eos: list[bool]


def _check_normalized(probs: torch.Tensor) -> None:
    err = (probs.sum(-1) - 1.0).abs().max().item()
    if not err <= NORM_ATOL:
        raise FloatingPointError(f"probs not normalized (max |sum-1|={err})")


@torch.inference_mode()
def decode_batch(
    model: Any,
    prompt_ids_list: Sequence[Sequence[int]],
    max_new_tokens: int | Sequence[int],
    chooser: Chooser,
    seeds: Sequence[int],
    eos_ids: Collection[int],
    recorder: Recorder | None = None,
    *,
    real_vocab_size: int,
    temperature: float = 1.0,
) -> DecodeOutput:
    """Sample continuations with a manual KV-cached loop (no `generate()`).

    Prompts are left-padded; position ids are `cumsum(mask) - 1` and grow by
    one per step. Each step computes `softmax(logits[:, :V_real] / T)` in
    float64 (no top-k, top-p or penalties) and lets `chooser` pick.

    Args:
        model: HF causal LM in eval mode.
        prompt_ids_list: Non-empty prompt ids per row.
        max_new_tokens: Token budget, shared or per row (>= 1).
        chooser: Token choice rule (`multinomial_chooser` = plain sampling).
        seeds: One generator seed per row.
        eos_ids: Ids that end a row (kept in the output).
        recorder: Optional per-step observer of the active rows.
        real_vocab_size: Real token ids are `0..real_vocab_size-1`.
        temperature: Softmax temperature.

    Raises:
        ValueError: Bad budgets, seeds, prompts or chooser output.
        FloatingPointError: A distribution does not sum to 1.
    """
    n = len(prompt_ids_list)
    budgets = (
        [max_new_tokens] * n
        if isinstance(max_new_tokens, int)
        else [int(b) for b in max_new_tokens]
    )
    if not n or len(budgets) != n or len(seeds) != n or min(budgets) < 1:
        raise ValueError("need one budget (>= 1) and one seed per prompt")
    if not all(prompt_ids_list) or temperature <= 0:
        raise ValueError("prompts must be non-empty and temperature > 0")
    dev = model.device
    eos = set(eos_ids)
    if any(i < 0 or i >= real_vocab_size for i in eos):
        raise ValueError(f"eos_ids must be real token ids, got {sorted(eos)}")
    pad = min(eos, default=0)
    width = max(len(p) for p in prompt_ids_list)
    ids = torch.full((n, width), pad, dtype=torch.long)
    mask = torch.zeros((n, width), dtype=torch.long)
    for i, p in enumerate(prompt_ids_list):
        ids[i, width - len(p) :] = torch.tensor(list(p), dtype=torch.long)
        mask[i, width - len(p) :] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    cache = DynamicCache(config=model.config)
    out = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=pos,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
    generated: list[list[int]] = [[] for _ in range(n)]
    entropy: list[list[float]] = [[] for _ in range(n)]
    hit_eos = [False] * n
    active = [True] * n
    for step in range(max(budgets)):
        logits = out.logits[:, -1, :]
        if logits.shape[-1] < real_vocab_size:
            raise ValueError(f"logit width {logits.shape[-1]} < V_real")
        logp = torch.log_softmax(
            logits[:, :real_vocab_size].double() / temperature, dim=-1
        )
        probs = logp.exp()
        _check_normalized(probs)
        ent, _ = distribution_stats(probs)
        state = DecodeState(
            step=step,
            prompt_ids=prompt_ids_list,
            generated=generated,
            active=torch.tensor(active, device=dev),
            generators=gens,
        )
        chosen = chooser(probs, state)
        rows = [i for i in range(n) if active[i]]
        picked = chosen.tolist()
        if (
            chosen.shape != (n,)
            or chosen.dtype != torch.long
            or any(not 0 <= picked[i] < real_vocab_size for i in rows)
        ):
            raise ValueError(f"chooser returned bad ids at step {step}")
        if recorder is not None:
            idx = torch.tensor(rows, device=dev)
            recorder(step, idx, probs[idx], chosen.to(dev)[idx])
        ent_cpu = ent.tolist()
        for i in rows:
            generated[i].append(picked[i])
            entropy[i].append(ent_cpu[i])
            hit_eos[i] = picked[i] in eos
            active[i] = not hit_eos[i] and len(generated[i]) < budgets[i]
        if not any(active):
            break
        nxt = torch.tensor(
            [picked[i] if active[i] else pad for i in range(n)], device=dev
        )
        mask = torch.cat([mask, mask.new_ones((n, 1))], dim=-1)
        pos = pos[:, -1:] + 1
        out = model(
            input_ids=nxt[:, None],
            attention_mask=mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
        )
    return DecodeOutput(ids=generated, entropy=entropy, hit_eos=hit_eos)


@dataclass(frozen=True)
class TokenScores:
    """Scorer distributions at each observed position of one text.

    Row `t` is the distribution after `prefix + observed[:t]`.

    Attributes:
        p_obs: float64 `[n]` probability of the observed token.
        topk_ids: int64 `[n, k]` most likely ids, by descending probability.
        topk_probs: float64 `[n, k]` their probabilities.
        entropy: float64 `[n]` entropy (nats) of the full distribution.
    """

    p_obs: np.ndarray
    topk_ids: np.ndarray
    topk_probs: np.ndarray
    entropy: np.ndarray


@torch.inference_mode()
def score_texts(
    model: Any,
    prefix_ids: Sequence[int],
    observed_ids_list: Sequence[Sequence[int]],
    top_k: int = 64,
    *,
    real_vocab_size: int,
    batch_size: int = 8,
) -> list[TokenScores]:
    """Score observed token sequences after a shared prefix (one pass each).

    Logit position `len(prefix) - 1 + t` predicts observed token `t`. The
    softmax is fp32 over real ids only. Texts are batched by length with
    right padding.

    Args:
        model: HF causal LM in eval mode.
        prefix_ids: Non-empty prefix (generic or true chat prompt).
        observed_ids_list: Observed (retokenized) ids per text.
        top_k: Candidates kept per position.
        real_vocab_size: Real token ids are `0..real_vocab_size-1`.
        batch_size: Texts per forward pass.

    Returns:
        One `TokenScores` per text, in input order.

    Raises:
        ValueError: Empty prefix, bad `top_k` or a non-real observed id.
    """
    if not prefix_ids or not 0 < top_k <= real_vocab_size:
        raise ValueError("need a non-empty prefix and 0 < top_k <= V_real")
    if any(not 0 <= x < real_vocab_size for o in observed_ids_list for x in o):
        raise ValueError("observed ids must be real token ids")
    n_pre = len(prefix_ids)
    dev = model.device
    results: dict[int, TokenScores] = {}
    order = sorted(
        range(len(observed_ids_list)), key=lambda i: len(observed_ids_list[i])
    )
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        n_max = max(len(observed_ids_list[i]) for i in chunk)
        if n_max == 0:
            for i in chunk:
                results[i] = _empty_scores(top_k)
            continue
        ids = torch.zeros((len(chunk), n_pre + n_max), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, i in enumerate(chunk):
            seq = [*prefix_ids, *observed_ids_list[i]]
            ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[r, : len(seq)] = 1
        logits = model(
            input_ids=ids.to(dev),
            attention_mask=mask.to(dev),
            logits_to_keep=n_max + 1,
        ).logits[:, :n_max]
        for r, i in enumerate(chunk):
            obs = list(observed_ids_list[i])
            if not obs:
                results[i] = _empty_scores(top_k)
                continue
            lp = logits[r, : len(obs), :real_vocab_size].float()
            lp = torch.log_softmax(lp, dim=-1)
            tgt = torch.tensor(obs, device=lp.device)[:, None]
            top_lp, top_ix = lp.topk(top_k, dim=-1)
            ent, _ = distribution_stats(lp.exp())
            results[i] = TokenScores(
                p_obs=lp.gather(1, tgt).squeeze(1).exp().double().cpu().numpy(),
                topk_ids=top_ix.cpu().numpy().astype(np.int64),
                topk_probs=top_lp.exp().double().cpu().numpy(),
                entropy=ent.double().cpu().numpy(),
            )
    return [results[i] for i in range(len(observed_ids_list))]


def _empty_scores(top_k: int) -> TokenScores:
    return TokenScores(
        p_obs=np.zeros(0),
        topk_ids=np.zeros((0, top_k), dtype=np.int64),
        topk_probs=np.zeros((0, top_k)),
        entropy=np.zeros(0),
    )


def sample_seed(seed: int, prompt_id: str, sample_index: int) -> int:
    """64-bit seed of one (prompt, sample); independent of batching."""
    digest = hashlib.blake2b(
        f"{seed}/{prompt_id}/{sample_index}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little")


def bank_array_specs(
    top_k_store: int, top_ids_store: int
) -> dict[str, tuple[np.dtype, tuple[int, ...]]]:
    """Per-position bank arrays: name -> (dtype, trailing shape)."""
    return {
        "topk_probs": (np.dtype(np.float32), (top_k_store,)),
        "topk_ids": (np.dtype(np.int32), (top_ids_store,)),
        "tail_mass": (np.dtype(np.float64), ()),
        "entropy": (np.dtype(np.float64), ()),
        "sum_p2": (np.dtype(np.float64), ()),
        "sampled_id": (np.dtype(np.int32), ()),
        "prompt_index": (np.dtype(np.int16), ()),
        "sample_index": (np.dtype(np.int8), ()),
        "step": (np.dtype(np.int16), ()),
    }


@dataclass(frozen=True)
class SampleInfo:
    """One unwatermarked sample drawn while recording a bank.

    Attributes:
        prompt_id: Prompt id.
        sample_index: 0-based sample number of that prompt.
        seed: Generator seed (`sample_seed`).
        n_tokens: Generated tokens recorded, EOS included.
        hit_eos: True if the sample ended on EOS.
        budget: Token budget (`min(max_new_tokens, positions still needed)`).
    """

    prompt_id: str
    sample_index: int
    seed: int
    n_tokens: int
    hit_eos: bool
    budget: int


@dataclass
class _BankRecorder:
    arrays: Mapping[str, np.ndarray]
    base: np.ndarray
    prompt_index: np.ndarray
    sample_index: int
    top_k: int
    top_ids: int

    def __call__(
        self,
        step: int,
        rows: torch.Tensor,
        probs: torch.Tensor,
        chosen: torch.Tensor,
    ) -> None:
        vals, idx = torch.topk(probs, self.top_k, dim=-1)
        tail = probs.scatter(1, idx, 0.0).sum(-1)
        ent, sum_p2 = distribution_stats(probs)
        r = rows.cpu().numpy()
        slots = self.base[r] + step
        a = self.arrays
        a["topk_probs"][slots] = vals.float().cpu().numpy()
        a["topk_ids"][slots] = idx[:, : self.top_ids].cpu().numpy()
        a["tail_mass"][slots] = tail.cpu().numpy()
        a["entropy"][slots] = ent.cpu().numpy()
        a["sum_p2"][slots] = sum_p2.cpu().numpy()
        a["sampled_id"][slots] = chosen.cpu().numpy()
        a["prompt_index"][slots] = self.prompt_index[r]
        a["sample_index"][slots] = self.sample_index
        a["step"][slots] = step


def record_bank(
    model: Any,
    tokenizer: Any,
    entry: ModelEntry,
    prompts: Sequence[PromptRecord],
    out_dir: Path,
    *,
    positions_per_prompt: int,
    top_k_store: int,
    top_ids_store: int,
    max_new_tokens: int,
    max_samples_per_prompt: int,
    seed: int,
    batch_size: int,
    temperature: float = 1.0,
) -> list[Path]:
    """Record a replay bank of plain T=1 next-token distributions.

    Each prompt gets up to `max_samples_per_prompt` samples until it has
    `positions_per_prompt` positions (the EOS step is a position). Per
    position the bank stores the top-k probabilities (float32, sorted), the
    top ids for diagnostics, and float64 tail mass (exact sum outside the
    top-k), entropy and `sum p^2` of the full distribution, the sampled id,
    prompt index, sample index and step. Prompts are contiguous in prompt
    order (offsets in the meta file).

    Returns:
        Written files: one `.npy` per array (memory-mappable) and the meta
        JSON.

    Raises:
        ValueError: Inconsistent storage sizes.
    """
    if not 0 < top_ids_store <= top_k_store <= entry.real_vocab_size:
        raise ValueError("need 0 < top_ids_store <= top_k_store <= V_real")
    n_pos = positions_per_prompt
    if not prompts or n_pos > np.iinfo(np.int16).max:
        raise ValueError("need prompts and positions_per_prompt < 2**15")
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = bank_array_specs(top_k_store, top_ids_store)
    partial = {
        name: np.lib.format.open_memmap(
            out_dir / f"{name}.partial.npy",
            mode="w+",
            dtype=dt,
            shape=(len(prompts) * n_pos, *tail),
        )
        for name, (dt, tail) in specs.items()
    }
    prompt_ids = [
        render_prompt_ids(tokenizer, entry, p.prompt) for p in prompts
    ]
    counts = [0] * len(prompts)
    samples: list[SampleInfo] = []
    for s in range(max_samples_per_prompt):
        todo = [j for j in range(len(prompts)) if counts[j] < n_pos]
        for start in range(0, len(todo), batch_size):
            rows = todo[start : start + batch_size]
            budgets = [min(max_new_tokens, n_pos - counts[j]) for j in rows]
            seeds = [sample_seed(seed, prompts[j].id, s) for j in rows]
            recorder = _BankRecorder(
                arrays=partial,
                base=np.array([j * n_pos + counts[j] for j in rows]),
                prompt_index=np.array(rows),
                sample_index=s,
                top_k=top_k_store,
                top_ids=top_ids_store,
            )
            out = decode_batch(
                model,
                [prompt_ids[j] for j in rows],
                budgets,
                multinomial_chooser,
                seeds,
                entry.eos_ids,
                recorder,
                real_vocab_size=entry.real_vocab_size,
                temperature=temperature,
            )
            for i, j in enumerate(rows):
                counts[j] += len(out.ids[i])
                samples.append(
                    SampleInfo(
                        prompt_id=prompts[j].id,
                        sample_index=s,
                        seed=seeds[i],
                        n_tokens=len(out.ids[i]),
                        hit_eos=out.hit_eos[i],
                        budget=budgets[i],
                    )
                )
            logger.info(
                "bank sample {} rows {}-{}: {} / {} positions",
                s,
                rows[0],
                rows[-1],
                sum(counts),
                len(prompts) * n_pos,
            )
    files = _finalize_bank(out_dir, partial, counts, n_pos)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).tolist()
    meta = {
        "format_version": BANK_FORMAT_VERSION,
        "model": {
            k: v for k, v in asdict(entry).items() if k != "generic_user"
        },
        "temperature": temperature,
        "seed": seed,
        "positions_per_prompt": n_pos,
        "max_new_tokens": max_new_tokens,
        "max_samples_per_prompt": max_samples_per_prompt,
        "batch_size": batch_size,
        "top_k_store": top_k_store,
        "top_ids_store": top_ids_store,
        "n_positions": int(sum(counts)),
        "prompts": [
            {
                "index": j,
                "id": p.id,
                "class": p.cls,
                "offset": int(offsets[j]),
                "positions": counts[j],
                "prompt_tokens": len(prompt_ids[j]),
            }
            for j, p in enumerate(prompts)
        ],
        "samples": [asdict(s) for s in samples],
        "arrays": {
            name: {
                "file": f"{name}.npy",
                "dtype": dt.str,
                "shape": [int(sum(counts)), *tail],
            }
            for name, (dt, tail) in specs.items()
        },
    }
    atomic_write_json(out_dir / BANK_META, meta)
    return [*files, out_dir / BANK_META]


def _finalize_bank(
    out_dir: Path,
    partial: Mapping[str, np.memmap],
    counts: Sequence[int],
    n_pos: int,
) -> list[Path]:
    """Move partial arrays to final files; compact if prompts fell short."""
    files = []
    full = all(c == n_pos for c in counts)
    for name, arr in partial.items():
        arr.flush()
        src = Path(arr.filename)
        dst = out_dir / f"{name}.npy"
        if full:
            os.replace(src, dst)
        else:
            final = np.lib.format.open_memmap(
                dst,
                mode="w+",
                dtype=arr.dtype,
                shape=(sum(counts), *arr.shape[1:]),
            )
            at = 0
            for j, c in enumerate(counts):
                final[at : at + c] = arr[j * n_pos : j * n_pos + c]
                at += c
            final.flush()
            src.unlink()
        files.append(dst)
    return files


@dataclass(frozen=True)
class Bank:
    """A recorded bank opened read-only.

    Attributes:
        meta: Contents of `bank_meta.json`.
        arrays: Name -> memory-mapped per-position array.
    """

    meta: Mapping[str, Any]
    arrays: Mapping[str, np.ndarray] = field(default_factory=dict)


def open_bank(bank_dir: Path) -> Bank:
    """Open a bank written by `record_bank` (memory-mapped, read-only).

    Raises:
        ArtifactMismatchError: Format, dtype or shape differ from the meta.
    """
    meta = json.loads((bank_dir / BANK_META).read_text())
    if meta.get("format_version") != BANK_FORMAT_VERSION:
        raise ArtifactMismatchError(f"{bank_dir}: unknown bank format")
    arrays = {}
    for name, spec in meta["arrays"].items():
        arr = np.load(bank_dir / spec["file"], mmap_mode="r")
        if arr.dtype.str != spec["dtype"] or list(arr.shape) != spec["shape"]:
            raise ArtifactMismatchError(
                f"{bank_dir}/{spec['file']}: {arr.dtype.str} {arr.shape} vs "
                f"meta {spec['dtype']} {spec['shape']}"
            )
        arrays[name] = arr
    return Bank(meta=meta, arrays=arrays)
