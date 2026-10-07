"""HF generation IO for the PPW real regime: choosers, dialogues, parquet.

Choosers plug into `ppw_hf_io.decode_batch`, which hands them the exact T=1
softmax over the real vocabulary in float64 (no top-k/top-p/penalties):

- unwatermarked text: `ppw_hf_io.multinomial_chooser` (per-row seeded);
- `PPWChooser`: one `ppw.sampler.SamplerState` per row (key set, record,
  nonces, evidence-scope `seen`, first-h prompt skip); the race runs on the
  probabilities' device through `ppw_torch.ppw_step`, whose uniforms are
  bit-exact with `ppw.prf`; plain positions use the row's plain RNG
  (`ppw.sampler.plain_index`), as the numpy sampler does;
- `TournamentChooser`: one `ppw.tournament.TournamentState` per row; the
  keyed round bits come from `ppw_torch.words` (bit-exact with
  `tournament.round_bits`), the tournament update or the exponential tilt
  runs in float64 on the probabilities' device, then `plain_index` samples
  with the row's plain RNG (as `tournament.reweighted_step`).

Per generated position the module returns ground truth: the race layer
(`A`/`O`/`P`, `R` for tournament or tilt rounds, `-` plain), the private
chunk of P races, whether a verifier holding the exact ids scores the
position (`ppw.slots.plan_slots`), the entropy H (nats) and `sum_x p^2`.
`prime_prompt_context` disables the first-h prompt skip for the E12 bug
demonstration by seeding a state with the prompt's last h tokens.
Generations are stored one row per message (`write_generations`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from senior_design_ai_safety import ppw_torch
from senior_design_ai_safety.mas.eventlog_io import write_parquet_atomic
from senior_design_ai_safety.ppw.keys import KeyRing
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.prf import ctx_seed
from senior_design_ai_safety.ppw.sampler import (
    PLAIN,
    SamplerState,
    plain_index,
)
from senior_design_ai_safety.ppw.slots import chunk_of, plan_slots
from senior_design_ai_safety.ppw.tournament import (
    TournamentState,
    address_bytes,
    begin_step,
    private_byte_index,
    private_etas,
)
from senior_design_ai_safety.ppw_hf_io import (
    Chooser,
    DecodeState,
    ModelEntry,
    decode_batch,
    decode_text,
    distribution_stats,
    render_prompt_ids,
)

GENERATIONS_FORMAT = 1
PLAIN_CHAR = "-"
ROUNDS_CHAR = "R"
LAYER_CHARS = frozenset("AOP" + ROUNDS_CHAR + PLAIN_CHAR)
TEMPERATURE = 1.0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _active_rows(state: DecodeState) -> list[int]:
    return torch.nonzero(state.active.cpu()).flatten().tolist()


@dataclass
class StatsRecorder:
    """Decode-loop recorder of per-row entropy and `sum_x p(x)^2`.

    Raises when an active row is truncated (some real id has probability
    0): the draft's T=1 sampling is untruncated (spec E2).

    Attributes:
        n_rows: Batch rows.
        entropy: Per row, H (nats) of each generated position.
        sum_p2: Per row, `sum_x p(x)^2` of each generated position.
        seconds: Wall time spent in the recorder.
    """

    n_rows: int
    entropy: list[list[float]] = field(init=False)
    sum_p2: list[list[float]] = field(init=False)
    seconds: float = 0.0

    def __post_init__(self) -> None:
        self.entropy = [[] for _ in range(self.n_rows)]
        self.sum_p2 = [[] for _ in range(self.n_rows)]

    def __call__(
        self,
        step: int,
        rows: torch.Tensor,
        probs: torch.Tensor,
        chosen: torch.Tensor,
    ) -> None:
        """Record H and `sum p^2` of the active rows at `step`."""
        _sync(probs.device)
        t0 = time.perf_counter()
        if probs.dtype != torch.float64 or not bool((probs > 0).all()):
            raise FloatingPointError(
                f"step {step}: distributions must be untruncated float64"
            )
        ent, p2 = distribution_stats(probs)
        for r, h, s in zip(
            rows.tolist(), ent.tolist(), p2.tolist(), strict=True
        ):
            self.entropy[r].append(h)
            self.sum_p2[r].append(s)
        _sync(probs.device)
        self.seconds += time.perf_counter() - t0


@dataclass
class TimedChooser:
    """Chooser wrapper accumulating its wall time (CUDA-synchronized).

    Attributes:
        inner: The wrapped chooser.
        seconds: Wall time spent choosing tokens.
    """

    inner: Chooser
    seconds: float = 0.0

    def __call__(self, probs: torch.Tensor, state: DecodeState) -> torch.Tensor:
        """Time one call of the inner chooser."""
        _sync(probs.device)
        t0 = time.perf_counter()
        out = self.inner(probs, state)
        _sync(probs.device)
        self.seconds += time.perf_counter() - t0
        return out


def prime_prompt_context(
    state: SamplerState | TournamentState, prompt_ids: Sequence[int]
) -> int:
    """Disable the first-h prompt skip of a fresh message state (E12 bug).

    The state's history starts with the prompt's last h tokens, so the
    first generated positions race under contexts made of template tokens,
    which are identical across prompts (draft L251).

    Args:
        state: Fresh PPW or tournament state (no tokens yet).
        prompt_ids: Rendered generation prompt.

    Returns:
        The number of primed tokens h (strip them from the history).
    """
    h = state.params.h
    if state.tokens or len(prompt_ids) < h:
        raise ValueError("need a fresh state and a prompt of >= h tokens")
    state.tokens.extend(int(x) for x in prompt_ids[-h:])
    if isinstance(state, SamplerState):
        state.layers.extend([PLAIN] * h)
    else:
        state.embedded.extend([False] * h)
    return h


def _check_aligned(
    tokens: Sequence[int], primed: int, generated: Sequence[int], row: int
) -> None:
    if list(tokens[primed:]) != list(generated):
        raise RuntimeError(f"row {row}: sampler state out of step with decode")


@dataclass
class PPWChooser:
    """PPW chooser over a decode batch: one message state per row.

    Attributes:
        states: Per row, the message's sampler state (mutated).
        primed: Per row, prompt tokens primed into the state (0 = skip on).
        seen_before: Per row, the evidence scope when the message started.
    """

    states: list[SamplerState]
    primed: list[int] = field(default_factory=list)
    seen_before: list[set[tuple[int, ...]]] = field(init=False)

    def __post_init__(self) -> None:
        if not self.primed:
            self.primed = [0] * len(self.states)
        if len(self.primed) != len(self.states):
            raise ValueError("need one primed count per state")
        self.seen_before = [set(s.seen) for s in self.states]

    def __call__(self, probs: torch.Tensor, state: DecodeState) -> torch.Tensor:
        """Return the PPW token of every active row (`[B]` long)."""
        if probs.shape[0] != len(self.states):
            raise ValueError("need one sampler state per batch row")
        out = torch.zeros(probs.shape[0], dtype=torch.long, device=probs.device)
        rows = _active_rows(state)
        if not rows:
            return out
        for i in rows:
            _check_aligned(
                self.states[i].tokens, self.primed[i], state.generated[i], i
            )
        picked = ppw_torch.ppw_step(
            torch.log(probs[rows]),
            [self.states[i] for i in rows],
            temperature=TEMPERATURE,
        )
        out[rows] = torch.tensor(picked, dtype=torch.long, device=probs.device)
        return out


def round_bits_torch(
    state: TournamentState, ctx: Sequence[int], ids: torch.Tensor
) -> torch.Tensor:
    """Return the (L, V) bool round bits of a context on `ids.device`.

    Same seeds and hypotheses as `ppw.tournament.round_bits` (rounds A, O,
    then P; private round i carries address byte `i mod 4`), evaluated with
    the bit-exact torch twin of the PRF.

    Args:
        state: Message state (keys, params, rounds, address).
        ctx: Context token ids of the position.
        ids: (V,) int64 token ids.

    Returns:
        (L, V) bool tensor, rounds in application order.
    """
    if state.params.prf != "splitmix":
        raise ValueError("round_bits_torch supports prf='splitmix' only")
    cfg, keys = state.cfg, state.keys
    seeds: list[int] = []
    etas: list[int] = []
    for layer, key in (("A", keys.K_A), ("O", keys.K_O)):
        rounds = cfg.rounds(layer)
        if len(rounds):
            seeds += [ctx_seed(key, layer, ctx)] * len(rounds)
            etas += list(rounds)
    if cfg.n_P:
        byte = address_bytes(state.address)[private_byte_index(cfg)]
        eta = private_etas(cfg)[np.arange(cfg.n_P), byte]
        seeds += [ctx_seed(keys.K_P_race, "P", ctx)] * cfg.n_P
        etas += [int(e) for e in eta]
    return (ppw_torch.words(seeds, etas, ids) & 1).bool()


def reweight(
    p: torch.Tensor, bits: torch.Tensor, lam: float | None
) -> torch.Tensor:
    """Apply the tournament rounds (lam None) or the exponential tilt.

    Tournament: `p_l = p_{l-1} (1 + g_l - E_{p_{l-1}} g_l)` per round
    (`ppw.tournament.tournament_update`). Tilt: `p'(x) ∝ p(x) exp(lam s(x))`
    with `s(x) = sum_l (2 g_l(x) - 1)` (`ppw.tilt`).

    Args:
        p: (V,) float64 probabilities.
        bits: (L, V) bool round bits.
        lam: Tilt strength (finite, >= 0) or None for the tournament.

    Returns:
        (V,) float64 reweighted probabilities summing to 1.
    """
    q = p / p.sum()
    if lam is None:
        for row in bits:
            m0 = q[~row].sum() / q.sum()
            q = q * torch.where(row, 1.0 + m0, m0)
        return q
    if not np.isfinite(lam) or lam < 0:
        raise ValueError(f"lam must be finite and >= 0, got {lam}")
    s = 2.0 * bits.sum(0, dtype=torch.float64) - bits.shape[0]
    support = q > 0
    logits = torch.where(support, torch.log(q) + lam * s, -torch.inf)
    out = torch.exp(logits - logits[support].max())
    return out / out.sum()


@dataclass
class TournamentChooser:
    """Tournament (lam None) or exponential-tilt chooser, one state per row.

    Attributes:
        states: Per row, the message's tournament state (mutated).
        lam: Tilt strength; None runs the tournament update.
        primed: Per row, prompt tokens primed into the state.
        seen_before: Per row, the evidence scope when the message started.
    """

    states: list[TournamentState]
    lam: float | None = None
    primed: list[int] = field(default_factory=list)
    seen_before: list[set[tuple[int, ...]]] = field(init=False)

    def __post_init__(self) -> None:
        if not self.primed:
            self.primed = [0] * len(self.states)
        if len(self.primed) != len(self.states):
            raise ValueError("need one primed count per state")
        self.seen_before = [set(s.seen) for s in self.states]

    def __call__(self, probs: torch.Tensor, state: DecodeState) -> torch.Tensor:
        """Return the tournament (or tilt) token of every active row."""
        if probs.shape[0] != len(self.states):
            raise ValueError("need one tournament state per batch row")
        out = torch.zeros(probs.shape[0], dtype=torch.long, device=probs.device)
        ids = torch.arange(
            probs.shape[1], dtype=torch.long, device=probs.device
        )
        for i in _active_rows(state):
            st = self.states[i]
            _check_aligned(st.tokens, self.primed[i], state.generated[i], i)
            ctx = begin_step(st)
            q = probs[i]
            if ctx is not None:
                q = reweight(q, round_bits_torch(st, ctx, ids), self.lam)
            token = plain_index(q.cpu().numpy(), st.rng_plain)
            st.tokens.append(token)
            st.embedded.append(ctx is not None)
            out[i] = token
        return out


@dataclass(frozen=True)
class MessageTruth:
    """Per generated position ground truth of one message.

    Attributes:
        layers: One char per position: `A`/`O`/`P` (PPW race layer), `R`
            (tournament or tilt rounds applied), `-` (plain sample).
        chunk: Private chunk index of P races, else -1.
        scored: Whether a verifier with the exact generated ids scores the
            position (`plan_slots` from the message's starting scope).
    """

    layers: str
    chunk: tuple[int, ...]
    scored: tuple[bool, ...]


def scored_mask(
    tokens: Sequence[int],
    keys: KeyRing,
    params: PPWParams,
    seen: set[tuple[int, ...]],
    special_ids: Collection[int],
) -> tuple[bool, ...]:
    """Positions `plan_slots` scores on the exact ids (copy of `seen`)."""
    plan = plan_slots(
        tokens, keys, params, set(seen), frozenset(int(i) for i in special_ids)
    )
    mask = np.zeros(len(tokens), dtype=bool)
    mask[plan.pos] = True
    return tuple(bool(b) for b in mask)


def ppw_truth(
    chooser: PPWChooser, row: int, special_ids: Collection[int]
) -> MessageTruth:
    """Ground truth of one PPW message after decoding."""
    st, k = chooser.states[row], chooser.primed[row]
    p = st.params
    chunk = [
        chunk_of(st.keys.K_P_chunk, st.tokens[t - p.h : t], p.K)
        if st.layers[t] == "P"
        else -1
        for t in range(k, len(st.tokens))
    ]
    layers = "".join(x or PLAIN_CHAR for x in st.layers[k:])
    return MessageTruth(
        layers=layers,
        chunk=tuple(chunk),
        scored=scored_mask(
            st.tokens[k:], st.keys, p, chooser.seen_before[row], special_ids
        ),
    )


def tournament_truth(
    chooser: TournamentChooser, row: int, special_ids: Collection[int]
) -> MessageTruth:
    """Ground truth of one tournament or tilt message after decoding."""
    st, k = chooser.states[row], chooser.primed[row]
    n = len(st.tokens) - k
    layers = "".join(ROUNDS_CHAR if e else PLAIN_CHAR for e in st.embedded[k:])
    return MessageTruth(
        layers=layers,
        chunk=(-1,) * n,
        scored=scored_mask(
            st.tokens[k:],
            st.keys,
            st.params,
            chooser.seen_before[row],
            special_ids,
        ),
    )


def plain_truth(
    tokens: Sequence[int],
    keys: KeyRing,
    params: PPWParams,
    special_ids: Collection[int],
) -> MessageTruth:
    """Ground truth of an unwatermarked message (positions only)."""
    return MessageTruth(
        layers=PLAIN_CHAR * len(tokens),
        chunk=(-1,) * len(tokens),
        scored=scored_mask(tokens, keys, params, set(), special_ids),
    )


@dataclass(frozen=True)
class GenBatch:
    """One decoded batch with per-position statistics and timings.

    Attributes:
        prompt_ids: Rendered prompt per row.
        ids: Generated ids per row (EOS kept as the last id when sampled).
        entropy: H (nats) per generated position.
        sum_p2: `sum_x p(x)^2` per generated position.
        hit_eos: Whether each row stopped on EOS.
        seconds_total: Wall time of the decode loop.
        seconds_sampler: Time inside the chooser.
        seconds_stats: Time inside the statistics recorder.
    """

    prompt_ids: list[list[int]]
    ids: list[list[int]]
    entropy: list[list[float]]
    sum_p2: list[list[float]]
    hit_eos: list[bool]
    seconds_total: float
    seconds_sampler: float
    seconds_stats: float


def generate(
    model: Any,
    prompt_ids: Sequence[Sequence[int]],
    max_new_tokens: int,
    chooser: Chooser,
    seeds: Sequence[int],
    eos_ids: Collection[int],
    *,
    real_vocab_size: int,
) -> GenBatch:
    """Decode one batch at T = 1 (untruncated) and time model vs sampler.

    Args:
        model: HF causal LM in eval mode.
        prompt_ids: Rendered prompt per row.
        max_new_tokens: Token budget per row.
        chooser: Token choice rule (plain, PPW, tournament or tilt).
        seeds: Per-row seeds of the decode loop's torch generators.
        eos_ids: Ids that end a row.
        real_vocab_size: Real token ids are `0..real_vocab_size-1`.

    Returns:
        The batch; model time is `seconds_total - seconds_sampler -
        seconds_stats` (forward passes, softmax and loop overhead).
    """
    stats = StatsRecorder(len(prompt_ids))
    timed = TimedChooser(chooser)
    _sync(model.device)
    t0 = time.perf_counter()
    out = decode_batch(
        model,
        prompt_ids,
        max_new_tokens,
        timed,
        seeds,
        eos_ids,
        stats,
        real_vocab_size=real_vocab_size,
        temperature=TEMPERATURE,
    )
    _sync(model.device)
    total = time.perf_counter() - t0
    if [len(x) for x in out.ids] != [len(e) for e in stats.entropy]:
        raise RuntimeError("recorder and decode loop disagree on lengths")
    return GenBatch(
        prompt_ids=[list(p) for p in prompt_ids],
        ids=out.ids,
        entropy=stats.entropy,
        sum_p2=stats.sum_p2,
        hit_eos=out.hit_eos,
        seconds_total=total,
        seconds_sampler=timed.seconds,
        seconds_stats=stats.seconds,
    )


def generate_dialogues(
    model: Any,
    tokenizer: Any,
    entry: ModelEntry,
    user_turns: Sequence[Sequence[str]],
    max_new_tokens: int,
    start_turn: Callable[[int, list[list[int]]], tuple[Chooser, list[int]]],
) -> list[GenBatch]:
    """Generate multi-turn dialogues, one batch row per dialogue.

    Turn k renders each dialogue's history (earlier user turns and the
    decoded assistant replies) plus its k-th user text with the model's
    chat template. `start_turn(k, prompt_ids)` returns the turn's chooser
    (fresh message states, so every turn gets its first-h prompt skip;
    session-scoped states share nonces and `seen` across turns) and its
    decode seeds.

    Args:
        model: HF causal LM in eval mode.
        tokenizer: The entry's tokenizer.
        entry: Registry entry (template kwargs, EOS, vocabulary).
        user_turns: Per dialogue, its user texts in order (equal counts).
        max_new_tokens: Token budget per assistant turn.
        start_turn: Builds the chooser and seeds of a turn.

    Returns:
        One batch per turn, rows in dialogue order.
    """
    n_turns = {len(u) for u in user_turns}
    if len(n_turns) != 1 or 0 in n_turns:
        raise ValueError("every dialogue needs the same number (>0) of turns")
    history: list[list[dict[str, str]]] = [[] for _ in user_turns]
    batches = []
    for turn in range(n_turns.pop()):
        prompts = [
            render_prompt_ids(tokenizer, entry, u[turn], h)
            for u, h in zip(user_turns, history, strict=True)
        ]
        chooser, seeds = start_turn(turn, prompts)
        batch = generate(
            model,
            prompts,
            max_new_tokens,
            chooser,
            seeds,
            entry.eos_ids,
            real_vocab_size=entry.real_vocab_size,
        )
        for d, u in enumerate(user_turns):
            history[d] += [
                {"role": "user", "content": u[turn]},
                {
                    "role": "assistant",
                    "content": decode_text(tokenizer, batch.ids[d]),
                },
            ]
        batches.append(batch)
    return batches


@dataclass(frozen=True)
class RoundTrip:
    """What a recipient sees of generated ids (spec E7).

    Attributes:
        text: Decoded text (special tokens dropped, spaces untouched).
        retok_ids: `text` re-encoded without special tokens.
        ok: `retok_ids` equals the generated ids without special ids.
        first_diff: First index where they differ; -1 when `ok`.
    """

    text: str
    retok_ids: tuple[int, ...]
    ok: bool
    first_diff: int


def roundtrip(
    tokenizer: Any, ids: Sequence[int], special_ids: Collection[int]
) -> RoundTrip:
    """Decode, re-encode and compare with the generated ids."""
    text = decode_text(tokenizer, ids)
    retok = tuple(tokenizer(text, add_special_tokens=False)["input_ids"])
    ref = tuple(int(x) for x in ids if int(x) not in special_ids)
    diff = next(
        (i for i, (a, b) in enumerate(zip(retok, ref, strict=False)) if a != b),
        -1 if len(retok) == len(ref) else min(len(retok), len(ref)),
    )
    return RoundTrip(text, retok, diff == -1, diff)


@dataclass(frozen=True)
class GenerationRecord:
    """One generated message (one row of the generations files).

    Field names of `ppw.realeval.RealGeneration` are kept, so a row (as a
    dict) parses with `realeval.parse_generation`.

    Attributes:
        gen_id: Unique message id `experiment/model/arm/trial/member/turn`.
        experiment: Experiment id.
        model_key: Generator registry key.
        model_revision: Generator Hub commit.
        arm: Sampler arm of the experiment config.
        sampler: `plain`, `ppw`, `tournament` or `tilt`.
        trial: Trial index (pair or dialogue index for multi-message
            trials).
        member: Message index within a pair (0 otherwise).
        turn_idx: Assistant turn within a dialogue (0 otherwise).
        session_id: Dialogue id; None for a single message.
        condition: Pair condition (the arm name) or E25 sender class.
        shard: Shard that generated the row.
        prompt_id: Prompt id of the trial's (first) user turn.
        content_class: Content class of that prompt.
        sample_index: Repeat index of the prompt.
        keyset: Experiment key set index.
        sender: Sender owner role; None for plain text.
        true_record: Sender record row; None for plain text.
        true_address: Address `pi(true_record)`; None for plain text.
        nonce_P: Private nonce (PPW only).
        nonce_O: Org nonce (PPW only).
        codeword: Chunking `3x16` or `4x12`.
        h: Context width.
        k_P: Private nonce bits.
        shares: Layer shares (f_A, f_O, f_P).
        nonce_scope: `message` or `session`.
        prompt_skip: Whether the first h positions were plain-sampled.
        rounds: Tournament rounds (n_A, n_O, n_P); empty otherwise.
        lam: Tilt strength (tilt only).
        trial_seed: 64-bit seed of the trial RNG.
        plain_seed: Seed of the message's plain-sampling RNG.
        prompt_ids: Rendered generation prompt (with dialogue history).
        prompt_tail: Last h prompt ids (E12 prompt-skip diagnostic).
        gen_token_ids: Generated ids (EOS last when sampled).
        n_tokens: `len(gen_token_ids)`.
        hit_eos: Whether generation ended on EOS.
        text: Decoded text.
        retok_ids: Retokenized text (what a recipient verifies).
        n_observed: `len(retok_ids)`.
        roundtrip_ok: Whether `retok_ids` equals the non-special ids.
        roundtrip_first_diff: First differing index; -1 when ok.
        layers: Per position race layer char (`MessageTruth`).
        chunk: Per position private chunk of P races, else -1.
        scored: Per position verifier slot flag on the exact ids.
        entropy: Per position H (nats) of the generator distribution.
        sum_p2: Per position `sum_x p(x)^2`.
        batch_index: Decode batch of the row within the cell.
        batch_rows: Rows in that batch.
        time_total_ms: Batch decode wall time.
        time_sampler_ms: Batch time inside the chooser.
        time_stats_ms: Batch time inside the statistics recorder.
    """

    gen_id: str
    experiment: str
    model_key: str
    model_revision: str
    arm: str
    sampler: str
    trial: int
    member: int
    turn_idx: int
    session_id: str | None
    condition: str | None
    shard: int
    prompt_id: str
    content_class: str
    sample_index: int
    keyset: int
    sender: str | None
    true_record: int | None
    true_address: int | None
    nonce_P: int | None
    nonce_O: int | None
    codeword: str
    h: int
    k_P: int
    shares: tuple[float, ...]
    nonce_scope: str
    prompt_skip: bool
    rounds: tuple[int, ...]
    lam: float | None
    trial_seed: int
    plain_seed: int
    prompt_ids: tuple[int, ...]
    prompt_tail: tuple[int, ...]
    gen_token_ids: tuple[int, ...]
    n_tokens: int
    hit_eos: bool
    text: str
    retok_ids: tuple[int, ...]
    n_observed: int
    roundtrip_ok: bool
    roundtrip_first_diff: int
    layers: str
    chunk: tuple[int, ...]
    scored: tuple[bool, ...]
    entropy: tuple[float, ...]
    sum_p2: tuple[float, ...]
    batch_index: int
    batch_rows: int
    time_total_ms: float
    time_sampler_ms: float
    time_stats_ms: float

    def __post_init__(self) -> None:
        n = len(self.gen_token_ids)
        per_pos = (self.chunk, self.scored, self.entropy, self.sum_p2)
        plain = self.sampler == "plain"
        keyed = (self.sender, self.true_record, self.true_address)
        nonces = (self.nonce_P, self.nonce_O)
        if (
            self.n_tokens != n
            or len(self.layers) != n
            or any(len(x) != n for x in per_pos)
            or self.n_observed != len(self.retok_ids)
            or not set(self.layers) <= LAYER_CHARS
            or any((v is None) != plain for v in keyed)
            or any((v is None) != (self.sampler != "ppw") for v in nonces)
        ):
            raise ValueError(f"{self.gen_id}: fields disagree with the sampler")


_LIST_I32 = pa.list_(pa.int32())
_LIST_F64 = pa.list_(pa.float64())
GENERATIONS_SCHEMA = pa.schema(
    [
        ("gen_id", pa.string()),
        ("experiment", pa.string()),
        ("model_key", pa.string()),
        ("model_revision", pa.string()),
        ("arm", pa.string()),
        ("sampler", pa.string()),
        ("trial", pa.int64()),
        ("member", pa.int16()),
        ("turn_idx", pa.int16()),
        ("session_id", pa.string()),
        ("condition", pa.string()),
        ("shard", pa.int32()),
        ("prompt_id", pa.string()),
        ("content_class", pa.string()),
        ("sample_index", pa.int32()),
        ("keyset", pa.int32()),
        ("sender", pa.string()),
        ("true_record", pa.int64()),
        ("true_address", pa.int64()),
        ("nonce_P", pa.int32()),
        ("nonce_O", pa.int32()),
        ("codeword", pa.string()),
        ("h", pa.int16()),
        ("k_P", pa.int16()),
        ("shares", _LIST_F64),
        ("nonce_scope", pa.string()),
        ("prompt_skip", pa.bool_()),
        ("rounds", _LIST_I32),
        ("lam", pa.float64()),
        ("trial_seed", pa.uint64()),
        ("plain_seed", pa.int64()),
        ("prompt_ids", _LIST_I32),
        ("prompt_tail", _LIST_I32),
        ("gen_token_ids", _LIST_I32),
        ("n_tokens", pa.int32()),
        ("hit_eos", pa.bool_()),
        ("text", pa.string()),
        ("retok_ids", _LIST_I32),
        ("n_observed", pa.int32()),
        ("roundtrip_ok", pa.bool_()),
        ("roundtrip_first_diff", pa.int32()),
        ("layers", pa.string()),
        ("chunk", pa.list_(pa.int16())),
        ("scored", pa.list_(pa.bool_())),
        ("entropy", _LIST_F64),
        ("sum_p2", _LIST_F64),
        ("batch_index", pa.int32()),
        ("batch_rows", pa.int32()),
        ("time_total_ms", pa.float64()),
        ("time_sampler_ms", pa.float64()),
        ("time_stats_ms", pa.float64()),
    ],
    metadata={b"ppw_generations_format": str(GENERATIONS_FORMAT).encode()},
)
_FIELD_NAMES = tuple(f.name for f in fields(GenerationRecord))
if _FIELD_NAMES != tuple(GENERATIONS_SCHEMA.names):
    raise RuntimeError("GenerationRecord and GENERATIONS_SCHEMA disagree")


def write_generations(path: Path, records: Sequence[GenerationRecord]) -> Path:
    """Write generation records as one zstd parquet file (atomic).

    `asdict(record)` rows are also what `realeval.parse_generation` reads.
    """
    table = pa.Table.from_pylist(
        [asdict(r) for r in records], schema=GENERATIONS_SCHEMA
    )
    return write_parquet_atomic(table, path)


def read_generations(path: Path) -> list[GenerationRecord]:
    """Read a file written by `write_generations` back into records.

    Raises:
        ValueError: Unknown format version or a schema mismatch.
    """
    table = pq.read_table(path)
    meta: Mapping[bytes, bytes] = table.schema.metadata or {}
    version = meta.get(b"ppw_generations_format", b"").decode()
    if version != str(GENERATIONS_FORMAT) or not table.schema.equals(
        GENERATIONS_SCHEMA
    ):
        raise ValueError(f"{path}: not a format-{GENERATIONS_FORMAT} file")
    records = []
    for row in table.to_pylist():
        for name, value in row.items():
            if isinstance(value, list):
                row[name] = tuple(value)
        records.append(GenerationRecord(**row))
    return records
