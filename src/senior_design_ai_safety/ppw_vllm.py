"""vLLM 0.30.0 V1 logits processors: served PPW and a no-op baseline.

`PPWLogitsProcessor` runs the PPW exponential race of `ppw.sampler` inside
vLLM's V1 sampler, before penalties and temperature (non-argmax-invariant
stage), with the bit-exact torch PRF and race of `ppw_torch`. At a race
slot it keeps only the winner's logit (0) and sets every other to -inf;
at every other position vLLM samples normally with its own (seeded)
generator. Slots follow `sampler.begin_step` on the request's live output
ids: prompt skip (t < h), first occurrence of each context within the
request (message scope), layer, key and hypothesis. Ids >= len(tokenizer)
(padded LM-head rows) are masked for PPW and PLAIN requests and never take
part in a race.

Server launch (through `serving_io.vllm_server`, which passes `os.environ`
to the server):

- env `PYTHONPATH=<code root>/src:<code root>` (labkit sets it for jobs)
  and `PPW_KEYRING_PATH=<keyring file>` (`ppw_keyfile_io`, mode 0600);
- `extra_args=["--logits-processors",
  "senior_design_ai_safety.ppw_vllm:PPWLogitsProcessor",
  "--generation-config", "vllm"]` (or `...:NoopLogitsProcessor` for the
  overhead baseline). Do not set `VLLM_USE_V2_MODEL_RUNNER=1`: custom
  processors need Model Runner V1.

Requests carry flat `vllm_xargs` (`PPWRequest.to_xargs`): key-set handle,
record index, nonce seed, codeword, h; never key material. PPW requests
must sample the untruncated distribution: T > 0, top_p = 1, top_k = 0,
min_p = 0, no penalties, logit edits, min_tokens, thinking budget,
structured outputs or n > 1 (`validate_params`, HTTP 400 otherwise).
Session-scoped nonces are unsupported here: the processor sees one
request at a time. The keyring is read once at server start. Race scratch
memory (about 10 x `ROW_CHUNK` x vocab x 8 bytes, ~0.4 GB at 152k ids)
is outside vLLM's memory profile: include it in `gpu_mem_gb`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from loguru import logger
from vllm import SamplingParams
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor
from vllm.v1.sample.logits_processor.builtin import process_dict_updates

from senior_design_ai_safety import ppw_torch
from senior_design_ai_safety.ppw import sampler
from senior_design_ai_safety.ppw.codeword import feistel_tables, permute
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw_keyfile_io import (
    KeysetEntry,
    keyring_path,
    read_keyring,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

XARG_PREFIX = "ppw_"
XARG_FIELDS = MappingProxyType(
    {
        "ppw_mode": "mode",
        "ppw_keyset": "keyset",
        "ppw_record": "record",
        "ppw_nonce_seed": "nonce_seed",
        "ppw_codeword": "codeword",
        "ppw_h": "h",
        "ppw_scope": "scope",
    }
)
XARG_OPTIONAL = frozenset({"ppw_scope"})
CODEWORDS = MappingProxyType({"3x16": (3, 16), "4x12": (4, 12)})
SCOPES = ("message",)
ROW_CHUNK = 32
SAMPLING_EPS = 1e-5
_NONCE_PERSON = b"ppw1.nonce"
_NEG_INF = float("-inf")


class Mode(StrEnum):
    """What the PPW processor does with a request.

    PPW embeds; PLAIN is the unwatermarked control (padded ids masked
    only); NOOP computes every race but leaves the logits untouched
    (overhead attribution).
    """

    PPW = "ppw"
    PLAIN = "plain"
    NOOP = "noop"


def _uint(value: Any, name: str, bits: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if not 0 <= value < 2**bits:
        raise ValueError(f"{name}={value} outside [0, 2^{bits})")
    return value


@lru_cache(maxsize=32)
def request_params(codeword: str, h: int) -> PPWParams:
    """Return the PPW parameters of a request (draft defaults otherwise)."""
    if codeword not in CODEWORDS:
        raise ValueError(f"codeword {codeword!r} not in {sorted(CODEWORDS)}")
    n_chunks, width = CODEWORDS[codeword]
    return PPWParams(h=h, K=n_chunks, width=width)


def derive_nonces(nonce_seed: int, p: PPWParams) -> tuple[int, int]:
    """Return the message nonces (nu_P, nu_O) of a nonce seed. [novel]

    `d = u64le(BLAKE2b-64(u64le(seed), person="ppw1.nonce"))`;
    `nu_P = d mod 2^k_P`, `nu_O = (d >> 16) mod 2^k_O`. Reproducible per
    trial; deployments draw the seed with `secrets`.

    Args:
        nonce_seed: Seed in [0, 2^63).
        p: Parameters (`k_P`, `k_O`).

    Returns:
        The private and org nonces.
    """
    _uint(nonce_seed, "nonce_seed", 63)
    digest = hashlib.blake2b(
        nonce_seed.to_bytes(8, "little"), digest_size=8, person=_NONCE_PERSON
    ).digest()
    d = int.from_bytes(digest, "little")
    return d & ((1 << p.k_P) - 1), (d >> 16) & ((1 << p.k_O) - 1)


@dataclass(frozen=True)
class PPWRequest:
    """Per-request PPW settings, carried as flat `vllm_xargs`.

    Attributes:
        mode: PPW, PLAIN or NOOP.
        keyset: Keyring handle of the sender's key set.
        record: Sender record index in [0, N); its address is
            `pi_KR(record)` (`codeword.synthetic_addresses`).
        nonce_seed: Seed of the message nonces (`derive_nonces`).
        codeword: '3x16' or '4x12'.
        h: Context width.
        scope: Nonce and dedup scope; only 'message'.
    """

    mode: Mode
    keyset: int
    record: int
    nonce_seed: int
    codeword: str = "3x16"
    h: int = 2
    scope: str = "message"

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", Mode(self.mode))
        _uint(self.keyset, "ppw_keyset", 32)
        _uint(self.record, "ppw_record", 32)
        _uint(self.nonce_seed, "ppw_nonce_seed", 63)
        if self.scope not in SCOPES:
            raise ValueError(
                f"ppw_scope={self.scope!r} unsupported in the server path "
                f"(one request at a time); use {SCOPES}"
            )
        if not isinstance(self.h, int) or isinstance(self.h, bool):
            raise ValueError(f"ppw_h must be an int, got {self.h!r}")
        if not isinstance(self.codeword, str):
            raise ValueError(f"ppw_codeword must be a str: {self.codeword!r}")
        request_params(self.codeword, self.h)

    @classmethod
    def from_xargs(cls, xargs: Mapping[str, Any] | None) -> PPWRequest | None:
        """Parse the `ppw_*` keys of `vllm_xargs`; None if there are none."""
        ppw = {
            k: v for k, v in (xargs or {}).items() if k.startswith(XARG_PREFIX)
        }
        if not ppw:
            return None
        unknown = set(ppw) - set(XARG_FIELDS)
        missing = set(XARG_FIELDS) - XARG_OPTIONAL - set(ppw)
        if unknown or missing:
            raise ValueError(
                f"ppw xargs: unknown {sorted(unknown)}, missing "
                f"{sorted(missing)}"
            )
        return cls(**{XARG_FIELDS[k]: v for k, v in ppw.items()})

    def to_xargs(self) -> dict[str, str | int]:
        """Return the flat `vllm_xargs` of this request."""
        return {
            k: getattr(self, f).value if f == "mode" else getattr(self, f)
            for k, f in XARG_FIELDS.items()
        }

    @property
    def params(self) -> PPWParams:
        """The PPW parameters."""
        return request_params(self.codeword, self.h)

    @property
    def nonces(self) -> tuple[int, int]:
        """The message nonces (nu_P, nu_O)."""
        return derive_nonces(self.nonce_seed, self.params)


def sampling_violations(sp: SamplingParams) -> list[str]:
    """Return why `sp` does not sample the untruncated softmax at T > 0."""
    checks = (
        (sp.temperature < SAMPLING_EPS, "temperature must be > 0"),
        (sp.top_p != 1.0, "top_p must be 1"),
        (sp.top_k not in (0, -1), "top_k must be 0"),
        (sp.min_p != 0.0, "min_p must be 0"),
        (
            sp.repetition_penalty != 1.0
            or sp.frequency_penalty != 0.0
            or sp.presence_penalty != 0.0,
            "no repetition/frequency/presence penalty",
        ),
        (
            bool(sp.logit_bias)
            or sp.allowed_token_ids is not None
            or bool(sp.bad_words),
            "no logit_bias, allowed_token_ids or bad_words",
        ),
        (sp.n != 1, "n must be 1"),
        (sp.min_tokens != 0, "min_tokens must be 0"),
        (sp.thinking_token_budget is not None, "no thinking_token_budget"),
        (sp.structured_outputs is not None, "no structured outputs"),
    )
    return [msg for bad, msg in checks if bad]


def real_vocab_size(model_config: ModelConfig) -> int:
    """Return `len(tokenizer)` of the served model (its real token ids)."""
    tok = cached_tokenizer_from_config(model_config)
    if tok is None:
        raise ValueError("PPW needs the tokenizer; skip_tokenizer_init is set")
    return len(tok)


@lru_cache(maxsize=4)
def _records_by_handle(path: Path) -> Mapping[int, int]:
    return MappingProxyType(
        {h: e.n_records for h, e in read_keyring(path).items()}
    )


def _context(out: list[int], t: int, h: int) -> tuple[int, ...]:
    ctx = tuple(out[t - h : t])
    if -1 in ctx:
        raise RuntimeError(f"unrepaired async placeholder in context {ctx}")
    return ctx


@dataclass(eq=False)
class _Row:
    """PPW state of one request; `state.tokens` is vLLM's live output list."""

    mode: Mode
    temperature: float
    state: sampler.SamplerState | None
    scanned: int = 0
    planned_t: int = -1
    plan: sampler.StepPlan | None = None

    def step_plan(self) -> sampler.StepPlan:
        """Plan position `len(output)`; repeated calls reuse the plan."""
        st = self.state
        t, h = len(st.tokens), st.params.h
        if t == self.planned_t:
            return self.plan
        if t < self.planned_t:
            st.seen.clear()
            self.scanned = 0
        for j in range(max(self.scanned, h), t):
            st.seen.add(_context(st.tokens, j, h))
        if t >= h:
            _context(st.tokens, t, h)
        self.plan = sampler.begin_step(st)
        self.planned_t, self.scanned = t, t + 1
        return self.plan


class PPWLogitsProcessor(LogitsProcessor):
    """PPW exponential-race sampler as a vLLM V1 batch logits processor."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        """Reject malformed PPW requests at admission (HTTP 400)."""
        req = PPWRequest.from_xargs(sampling_params.extra_args)
        if req is None:
            return
        bad = sampling_violations(sampling_params)
        if bad:
            raise ValueError(f"PPW request rejected: {'; '.join(bad)}")
        if req.mode is Mode.PLAIN:
            return
        path = keyring_path()
        if path is None:
            raise ValueError("server has no PPW keyring (PPW_KEYRING_PATH)")
        n_records = _records_by_handle(path).get(req.keyset)
        if n_records is None:
            raise ValueError(f"unknown ppw_keyset {req.keyset}")
        if req.record >= n_records:
            raise ValueError(
                f"ppw_record {req.record} outside the {n_records}-record DB"
            )

    def __init__(
        self, vllm_config: VllmConfig, device: torch.device, is_pin_memory: bool
    ) -> None:
        model_config = vllm_config.model_config
        self._width = model_config.get_vocab_size()
        self._real = real_vocab_size(model_config)
        if not 1 <= self._real <= self._width:
            raise ValueError(
                f"tokenizer has {self._real} ids, logits have {self._width}"
            )
        path = keyring_path()
        self._keysets: dict[int, KeysetEntry] = (
            {} if path is None else read_keyring(path)
        )
        self._tables: dict[int, np.ndarray] = {}
        self._rows: dict[int, _Row] = {}
        logger.info(
            "PPW processor: {} real of {} logit ids, {} key sets from {}",
            self._real,
            self._width,
            len(self._keysets),
            path,
        )

    def is_argmax_invariant(self) -> bool:
        """False: the race changes greedy and random outcomes alike."""
        return False

    def _address(self, entry: KeysetEntry, record: int) -> int:
        if record >= entry.n_records:
            raise RuntimeError(
                f"record {record} outside key set {entry.handle}"
            )
        tabs = self._tables.get(entry.handle)
        if tabs is None:
            tabs = self._tables[entry.handle] = feistel_tables(
                entry.keyring.K_R
            )
        return int(permute(tabs, record))

    def _new_row(
        self, params: SamplingParams, _prompt: list[int] | None, out: list[int]
    ) -> _Row | None:
        req = PPWRequest.from_xargs(params.extra_args)
        if req is None:
            return None
        if req.mode is Mode.PLAIN:
            return _Row(req.mode, params.temperature, None)
        entry = self._keysets.get(req.keyset)
        if entry is None:
            raise RuntimeError(f"ppw_keyset {req.keyset} not in the keyring")
        nu_p, nu_o = req.nonces
        state = sampler.SamplerState(
            keys=entry.keyring,
            params=req.params,
            address=self._address(entry, req.record),
            nu_P=nu_p,
            nu_O=nu_o,
            rng_plain=np.random.default_rng(0),
            tokens=out,
        )
        return _Row(req.mode, params.temperature, state)

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        """Track added, removed and moved requests by batch index."""
        process_dict_updates(self._rows, batch_update, self._new_row)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """Race PPW slots on `[num_reqs, vocab]` float32 logits in place."""
        if not self._rows:
            return logits
        n_rows = logits.shape[0]
        masked: list[int] = []
        races: dict[float, list[tuple[int, sampler.StepPlan, bool]]] = {}
        for i, row in self._rows.items():
            if i >= n_rows:
                raise RuntimeError(f"tracked row {i} >= batch size {n_rows}")
            if row.mode is not Mode.NOOP:
                masked.append(i)
            if row.mode is Mode.PLAIN:
                continue
            plan = row.step_plan()
            if plan.embeds:
                races.setdefault(row.temperature, []).append(
                    (i, plan, row.mode is Mode.PPW)
                )
        for temperature, items in races.items():
            for s in range(0, len(items), ROW_CHUNK):
                part = items[s : s + ROW_CHUNK]
                idx = torch.tensor(
                    [i for i, _, _ in part], device=logits.device
                )
                winners, _ = ppw_torch.race_step(
                    logits[idx],
                    [plan.seed for _, plan, _ in part],
                    [plan.eta for _, plan, _ in part],
                    temperature,
                    self._real,
                )
                hot = [k for k, (_, _, embed) in enumerate(part) if embed]
                if hot:
                    hot_t = torch.tensor(hot, device=logits.device)
                    rows, win = idx[hot_t], winners[hot_t]
                    logits[rows] = _NEG_INF
                    logits[rows, win] = 0.0
        if masked and self._real < self._width:
            rows = torch.tensor(masked, device=logits.device)
            logits[rows, self._real :] = _NEG_INF
        return logits


class NoopLogitsProcessor(LogitsProcessor):
    """Identity processor: V1-runner plumbing baseline of the overhead study."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        """Reject `ppw_*` xargs, which this server would silently ignore."""
        xargs = sampling_params.extra_args or {}
        if any(k.startswith(XARG_PREFIX) for k in xargs):
            raise ValueError("no-op processor server: drop the ppw_* xargs")

    def __init__(
        self, vllm_config: VllmConfig, device: torch.device, is_pin_memory: bool
    ) -> None:
        pass

    def is_argmax_invariant(self) -> bool:
        """False, so it runs where `PPWLogitsProcessor` runs."""
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        """Do nothing."""

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """Return the logits unchanged."""
        return logits
