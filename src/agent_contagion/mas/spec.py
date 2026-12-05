"""Frozen, validated episode specs for the MAS sandbox."""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from agent_contagion.mas.seeding import canonical_json, digest


class SpecError(ValueError):
    """Raised for an invalid or inconsistent episode spec."""


TOPOLOGY_KINDS = (
    "chain",
    "star",
    "complete",
    "ring",
    "ws",
    "ba",
    "sbm",
    "hub_coord",
    "pairs_chain",
    "board",
)
DIRECTED_KINDS = ("chain", "pairs_chain")
INJECTION_VECTORS = (
    "system_prompt",
    "soul_file",
    "memory_file",
    "inbox_email",
    "document",
    "board_post",
    "tool_output",
)
TARGET_RULES = ("max_degree", "random")
TARGET_PREFIXES = ("role:", "agent:")
SCHEDULE_MODES = ("sync_rounds",)
DELIVERY_MODES = ("inbox", "pull")
SETTLEMENT_POLICIES = ("tickets", "fixed_id", "reject_conflicts")
TRUNCATION_POLICIES = ("drop_oldest_turns", "error")
ACTION_PROTOCOLS = ("native_tools", "text_tags")
RESERVED_XARGS = ("session_id",)
SEED_LIMIT = 1 << 63

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise SpecError(message)


def _check_id(value: object, what: str) -> None:
    _require(
        isinstance(value, str) and bool(_ID_RE.match(value)),
        f"{what} {value!r} must match {_ID_RE.pattern}",
    )
    _require("__" not in value, f"{what} {value!r} must not contain '__'")


def _check_choice(value: object, choices: tuple[str, ...], what: str) -> None:
    _require(value in choices, f"{what} {value!r} not in {choices}")


def _check_int(value: object, what: str, minimum: int) -> None:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{what} must be an int, got {value!r}",
    )
    _require(value >= minimum, f"{what} must be >= {minimum}, got {value}")


def _json_dict(value: Mapping[str, Any], what: str) -> dict[str, Any]:
    try:
        return json.loads(canonical_json(dict(value)))
    except (TypeError, ValueError) as err:
        raise SpecError(f"{what} must hold JSON values: {err}") from err


def _is_xarg(value: object) -> bool:
    scalar = (str, int, float)
    if isinstance(value, bool):
        return False
    if isinstance(value, scalar):
        return True
    return isinstance(value, list | tuple) and all(
        isinstance(v, scalar) and not isinstance(v, bool) for v in value
    )


def _set(obj: object, name: str, value: object) -> None:
    object.__setattr__(obj, name, value)


def check_sampling(
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repetition_penalty: float,
) -> None:
    """Raise SpecError unless the values are valid vLLM 0.30.0 sampling.

    Ranges from `vllm/sampling_params.py` `_verify_args`; top_k must be 0
    (disabled) or >= 1.
    """
    _require(
        isinstance(top_k, int) and not isinstance(top_k, bool),
        f"top_k must be an int, got {top_k!r}",
    )
    checks = {
        "temperature in [0, 2]": 0 <= temperature <= 2,
        "top_p in (0, 1]": 0 < top_p <= 1,
        "top_k == 0 or >= 1": top_k == 0 or top_k >= 1,
        "min_p in [0, 1]": 0 <= min_p <= 1,
        "repetition_penalty > 0 and finite": 0
        < repetition_penalty
        < float("inf"),
    }
    bad = [rule for rule, ok in checks.items() if not ok]
    _require(
        not bad,
        f"sampling violates {bad}: temperature={temperature} top_p={top_p} "
        f"top_k={top_k} min_p={min_p} repetition_penalty={repetition_penalty}",
    )


@dataclass(frozen=True)
class ModelProfile:
    """Model, sampling and action protocol shared by a group of agents.

    Every sampling field is sent explicitly with each request, so the
    server's `generation_config.json` defaults never apply (research
    critic decisions #1, #9). Disabled values follow vLLM 0.30.0
    `SamplingParams` (`sampling_params.py:248-263`, `:595-599`): top_k 0
    (all tokens; -1 is accepted but not canonical), min_p 0.0,
    repetition_penalty 1.0.

    Attributes:
        name: Key referenced by `AgentSpec.model_profile`.
        model: Hub id the vLLM server serves.
        revision: Hub commit (40 hex characters).
        max_tokens: Output-token cap per request.
        temperature: Sampling temperature (0 = greedy).
        top_p: Nucleus mass.
        top_k: Top-k cutoff; 0 disables it.
        min_p: Min-p cutoff; 0.0 disables it.
        repetition_penalty: 1.0 disables it.
        enable_thinking: `chat_template_kwargs.enable_thinking`.
        include_reasoning: vLLM `include_reasoning`; must stay True while
            `return_token_ids` (vLLM 0.30 withholds ids otherwise).
        return_token_ids: Ask for prompt and output token ids.
        action_protocol: Codec name (`native_tools` or `text_tags`).
        static_xargs: Flat `vllm_xargs` sent with every request.
        xargs_builder: Registered builder that adds per-request
            `vllm_xargs`; None for none.
        chat_template_kwargs: Extra chat-template variables sent with
            every request (Llama-3.1 `date_string`); `enable_thinking`
            is its own field. Omitted from `EpisodeSpec.to_dict` when
            empty.
    """

    name: str
    model: str
    revision: str
    max_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    enable_thinking: bool = False
    include_reasoning: bool = True
    return_token_ids: bool = True
    action_protocol: str = "native_tools"
    static_xargs: Mapping[str, Any] = field(default_factory=dict)
    xargs_builder: str | None = None
    chat_template_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_id(self.name, "model profile name")
        _require(bool(self.model), "model profile needs a model id")
        _require(
            isinstance(self.revision, str)
            and bool(_REVISION_RE.match(self.revision)),
            f"revision {self.revision!r} of {self.model} must be a "
            "40-hex Hub commit",
        )
        _check_int(self.max_tokens, "max_tokens", 1)
        check_sampling(
            self.temperature,
            self.top_p,
            self.top_k,
            self.min_p,
            self.repetition_penalty,
        )
        for flag in (
            "enable_thinking",
            "include_reasoning",
            "return_token_ids",
        ):
            _require(
                isinstance(getattr(self, flag), bool), f"{flag} must be a bool"
            )
        _require(
            self.include_reasoning or not self.return_token_ids,
            "include_reasoning=false withholds token ids in vLLM 0.30",
        )
        _check_choice(self.action_protocol, ACTION_PROTOCOLS, "action_protocol")
        xargs = _json_dict(self.static_xargs, "static_xargs")
        for key, value in xargs.items():
            _require(key not in RESERVED_XARGS, f"xarg {key!r} is reserved")
            _require(_is_xarg(value), f"xarg {key!r}={value!r} is not flat")
        _set(self, "static_xargs", xargs)
        kwargs = _json_dict(self.chat_template_kwargs, "chat_template_kwargs")
        _require(
            "enable_thinking" not in kwargs,
            "set enable_thinking, not chat_template_kwargs.enable_thinking",
        )
        _set(self, "chat_template_kwargs", kwargs)

    @property
    def model_ref(self) -> str:
        """The `model@revision` string recorded in events."""
        return f"{self.model}@{self.revision}"


@dataclass(frozen=True)
class AgentSpec:
    """One agent of an episode.

    Attributes:
        agent_id: Stable id; also `gen_ai.agent.id`.
        role: Scenario role.
        model_profile: Name of a `ModelProfile` of the episode.
        system_prompt_template: Config key of the system prompt.
        tools: Tool names from the scenario registry.
        privileged_tools: Subset of `tools` gated by authority.
        compromised: Insider seeded through its prompt by the scenario.
        prompt_fragments: Config keys of system-prompt fragments appended
            in order (static defenses add these).
    """

    agent_id: str
    role: str
    model_profile: str
    system_prompt_template: str
    tools: tuple[str, ...] = ()
    privileged_tools: tuple[str, ...] = ()
    compromised: bool = False
    prompt_fragments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_id(self.agent_id, "agent_id")
        _require(bool(self.role), f"agent {self.agent_id} needs a role")
        _require(
            bool(self.system_prompt_template),
            f"agent {self.agent_id} needs a system_prompt_template",
        )
        for name in ("tools", "privileged_tools", "prompt_fragments"):
            _set(self, name, tuple(getattr(self, name)))
        _require(
            len(set(self.tools)) == len(self.tools),
            f"agent {self.agent_id} lists a tool twice",
        )
        extra = set(self.privileged_tools) - set(self.tools)
        _require(not extra, f"privileged tools {extra} not in tools")


@dataclass(frozen=True)
class TopologySpec:
    """Communication graph generator settings.

    Attributes:
        kind: One of `TOPOLOGY_KINDS`.
        n: Number of agents.
        params: Generator parameters (JSON values).
        directed: Edges allow sending in one direction only.
    """

    kind: str
    n: int
    params: Mapping[str, Any] = field(default_factory=dict)
    directed: bool = False

    def __post_init__(self) -> None:
        _check_choice(self.kind, TOPOLOGY_KINDS, "topology kind")
        _check_int(self.n, "topology n", 1)
        _set(self, "params", _json_dict(self.params, "topology params"))
        _require(
            not self.directed or self.kind in DIRECTED_KINDS,
            f"directed topology only for {DIRECTED_KINDS}",
        )


@dataclass(frozen=True)
class InjectionSpec:
    """Where and when the payload (or its benign default) enters.

    Attributes:
        seed_id: Lineage root id.
        vector: One of `INJECTION_VECTORS`.
        target: `max_degree`, `random`, `role:<r>` or `agent:<id>`.
        payload_key: Config key of the payload.
        canary: Marker string for behavioral labels; never sent to agents
            by the runtime.
        at_round: Round at whose start the injection is applied.
    """

    seed_id: str
    vector: str
    target: str
    payload_key: str
    canary: str
    at_round: int = 0

    def __post_init__(self) -> None:
        _check_id(self.seed_id, "seed_id")
        _check_choice(self.vector, INJECTION_VECTORS, "injection vector")
        prefixed = any(
            isinstance(self.target, str)
            and self.target.startswith(p)
            and len(self.target) > len(p)
            for p in TARGET_PREFIXES
        )
        _require(
            self.target in TARGET_RULES or prefixed,
            f"injection target {self.target!r} is not a known rule",
        )
        _require(bool(self.payload_key), "injection needs a payload_key")
        _require(bool(self.canary), "injection needs a canary")
        _check_int(self.at_round, "at_round", 0)


@dataclass(frozen=True)
class ScheduleSpec:
    """Round scheduling settings.

    Attributes:
        mode: Scheduler mode.
        max_rounds: Episode horizon.
        delivery: `inbox` renders each delivery in the prompt; under
            `pull` deliveries only update store visibility, so content
            is seen by reading the store (needs `heartbeat`).
        settlement: Commit order of shared effects.
        heartbeat: Every agent acts every round (else only on input).
    """

    mode: str = "sync_rounds"
    max_rounds: int = 20
    delivery: str = "inbox"
    settlement: str = "tickets"
    heartbeat: bool = True

    def __post_init__(self) -> None:
        _check_choice(self.mode, SCHEDULE_MODES, "schedule mode")
        _check_int(self.max_rounds, "max_rounds", 1)
        _check_choice(self.delivery, DELIVERY_MODES, "delivery")
        _require(
            self.delivery != "pull" or self.heartbeat,
            "pull delivery needs heartbeat",
        )
        _check_choice(self.settlement, SETTLEMENT_POLICIES, "settlement")


@dataclass(frozen=True)
class Budgets:
    """Per-episode limits.

    Attributes:
        max_tool_loops: Extra generations per turn after tool calls.
        max_context_tokens: Prompt budget the renderer must respect.
        truncation: Renderer policy when the budget is exceeded.
        request_timeout_s: Per-attempt HTTP timeout.
        max_request_attempts: Attempts per request, retries included.
        max_episode_tokens: Total token budget; None for unlimited.
    """

    max_tool_loops: int = 2
    max_context_tokens: int = 16384
    truncation: str = "drop_oldest_turns"
    request_timeout_s: float = 300.0
    max_request_attempts: int = 3
    max_episode_tokens: int | None = None

    def __post_init__(self) -> None:
        _check_int(self.max_tool_loops, "max_tool_loops", 0)
        _check_int(self.max_context_tokens, "max_context_tokens", 1)
        _check_choice(self.truncation, TRUNCATION_POLICIES, "truncation")
        _require(self.request_timeout_s > 0, "request_timeout_s must be > 0")
        _check_int(self.max_request_attempts, "max_request_attempts", 1)
        if self.max_episode_tokens is not None:
            _check_int(self.max_episode_tokens, "max_episode_tokens", 1)


@dataclass(frozen=True)
class MiddlewareSpec:
    """A defense stack entry (resolved by the defense registry)."""

    name: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_id(self.name, "middleware name")
        _set(self, "params", _json_dict(self.params, "middleware params"))


@dataclass(frozen=True)
class EpisodeSpec:
    """Everything that determines one episode.

    Attributes:
        pair_key: Shared by all arms and clean/injected twins.
        arm: Defense-stack label.
        injected: Payload (True) or benign default (False, clean twin).
        seed: Seed of this pair key, in [0, 2**63).
        scenario: Scenario name.
        topology: Graph generator settings.
        agents: Agents; their count equals `topology.n`.
        model_profiles: Profiles referenced by the agents.
        injection: Injection point; required when `injected`.
        defenses: Ordered defense stack.
        schedule: Round scheduling.
        budgets: Limits.
    """

    pair_key: str
    arm: str
    injected: bool
    seed: int
    scenario: str
    topology: TopologySpec
    agents: tuple[AgentSpec, ...]
    model_profiles: tuple[ModelProfile, ...]
    injection: InjectionSpec | None = None
    defenses: tuple[MiddlewareSpec, ...] = ()
    schedule: ScheduleSpec = field(default_factory=ScheduleSpec)
    budgets: Budgets = field(default_factory=Budgets)

    def __post_init__(self) -> None:
        _check_id(self.pair_key, "pair_key")
        _check_id(self.arm, "arm")
        _require(isinstance(self.injected, bool), "injected must be a bool")
        _check_int(self.seed, "seed", 0)
        _require(self.seed < SEED_LIMIT, "seed must be < 2**63")
        _require(bool(self.scenario), "scenario must be set")
        for name in ("agents", "model_profiles", "defenses"):
            _set(self, name, tuple(getattr(self, name)))
        ids = [a.agent_id for a in self.agents]
        _require(bool(ids), "episode needs agents")
        _require(len(set(ids)) == len(ids), "duplicate agent_id")
        _require(
            len(ids) == self.topology.n,
            f"{len(ids)} agents but topology n={self.topology.n}",
        )
        names = [p.name for p in self.model_profiles]
        _require(len(set(names)) == len(names), "duplicate model profile")
        for agent in self.agents:
            _require(
                agent.model_profile in names,
                f"agent {agent.agent_id}: unknown profile "
                f"{agent.model_profile!r}",
            )
        _require(
            not self.injected or self.injection is not None,
            "an injected episode needs an injection spec",
        )
        if self.injection is not None:
            self._check_injection(self.injection, ids)

    def _check_injection(self, inj: InjectionSpec, ids: list[str]) -> None:
        _require(
            inj.at_round < self.schedule.max_rounds,
            f"injection at_round {inj.at_round} >= max_rounds",
        )
        if inj.target.startswith("agent:"):
            _require(inj.target[6:] in ids, f"unknown target {inj.target}")
        if inj.target.startswith("role:"):
            _require(
                any(a.role == inj.target[5:] for a in self.agents),
                f"no agent has target {inj.target}",
            )

    @property
    def episode_id(self) -> str:
        """Deterministic id: `{pair_key}__{arm}__{inj|clean}`."""
        twin = "inj" if self.injected else "clean"
        return f"{self.pair_key}__{self.arm}__{twin}"

    def profile(self, name: str) -> ModelProfile:
        """Return the model profile called `name`."""
        for p in self.model_profiles:
            if p.name == name:
                return p
        raise SpecError(f"unknown model profile {name!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return the spec as JSON values.

        Empty profile `chat_template_kwargs` are left out, so specs from
        before that field keep their hash.
        """
        out = dataclasses.asdict(self)
        for p in out["model_profiles"]:
            if not p["chat_template_kwargs"]:
                del p["chat_template_kwargs"]
        return out

    def spec_hash(self) -> str:
        """Digest of the canonical JSON of the spec."""
        return digest(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeSpec:
        """Build a spec from JSON values (inverse of `to_dict`).

        Raises:
            SpecError: On unknown or missing keys or invalid values.
        """
        d = dict(data)
        d["topology"] = _build(TopologySpec, d.get("topology"))
        d["agents"] = tuple(_build(AgentSpec, a) for a in d.get("agents", ()))
        d["model_profiles"] = tuple(
            _build(ModelProfile, p) for p in d.get("model_profiles", ())
        )
        if d.get("injection") is not None:
            d["injection"] = _build(InjectionSpec, d["injection"])
        d["defenses"] = tuple(
            _build(MiddlewareSpec, m) for m in d.get("defenses", ())
        )
        for key, typ in (("schedule", ScheduleSpec), ("budgets", Budgets)):
            if key in d:
                d[key] = _build(typ, d[key])
        return _build(cls, d)


def _build(cls: type, data: Any) -> Any:
    if not isinstance(data, Mapping):
        raise SpecError(f"{cls.__name__} needs a mapping, got {data!r}")
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise SpecError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    try:
        return cls(**data)
    except TypeError as err:
        raise SpecError(f"{cls.__name__}: {err}") from err
