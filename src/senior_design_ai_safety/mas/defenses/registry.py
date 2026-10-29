"""Defense registry: arm -> `MiddlewareSpec`s -> per-episode defense stack.

Arms and their parameters live in `configs/mas/defenses/arms.yaml`
(parsed by `parse_arms`); calibrated thresholds are merged per run with
`arm_defenses(..., overrides)` so they end up in the episode spec hash.
`build_defenses` resolves `EpisodeSpec.defenses` into static prompt
fragments, an ordered `Pipeline` (verifiers -> monitors -> quarantine ->
one transform), the optional taint gate (renderer + tool wrappers) and
the pre-generation hooks (probe monitors with `tau_prompt`). Stacks with
the context compiler also get its read guard (`compiler.ReadCompiler`):
board posts and shared documents read through tools are verified by the
arm's verifier middleware and compiled before the agent sees them.
`ppw_verifier.gap_tolerance` (default 0, strict) is applied by the
episode's span verifier (`ppw_verify_io.EpisodeVerifier`), not here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any

from senior_design_ai_safety.mas.bus import (
    Middleware,
    Pipeline,
    StaticDefense,
)
from senior_design_ai_safety.mas.client import ModelClient
from senior_design_ai_safety.mas.defenses.compiler import (
    EXTERNAL_VECTORS,
    Authority,
    AuthorityTable,
    ContextCompiler,
    ReadCompiler,
    Relationship,
    TaintGate,
)
from senior_design_ai_safety.mas.defenses.monitor import (
    LLMMonitor,
    MonitorConfig,
)
from senior_design_ai_safety.mas.defenses.ppw_mw import (
    PPWVerifier,
    SpanVerifier,
)
from senior_design_ai_safety.mas.defenses.probe_mw import (
    EnvelopeScorer,
    ProbeMonitor,
    PromptScorer,
)
from senior_design_ai_safety.mas.defenses.quarantine import Quarantine
from senior_design_ai_safety.mas.defenses.signature import (
    HmacSignature,
    episode_master_key,
)
from senior_design_ai_safety.mas.defenses.static import (
    FRAGMENTS,
    fragment_defense,
)
from senior_design_ai_safety.mas.defenses.tagging import SenderTagging
from senior_design_ai_safety.mas.defenses.texts import (
    AgentTexts,
    MonitorTexts,
)
from senior_design_ai_safety.mas.events import EventLog
from senior_design_ai_safety.mas.scheduler import (
    PreGenerationHook,
    Renderer,
    Tool,
)
from senior_design_ai_safety.mas.spec import (
    INJECTION_VECTORS,
    EpisodeSpec,
    MiddlewareSpec,
    SpecError,
)
from senior_design_ai_safety.probes.gating import GatePolicy

COMPILER = "context_compiler"
QUARANTINE = "quarantine"
TRANSFORMS = ("tagging", "marking_tagging", COMPILER)
STAGES: Mapping[str, int] = MappingProxyType(
    {
        **dict.fromkeys(FRAGMENTS, 0),
        "hmac_signature": 1,
        "ppw_verifier": 1,
        "llm_monitor": 2,
        "probe_monitor": 2,
        QUARANTINE: 3,
        **dict.fromkeys(TRANSFORMS, 4),
    }
)
_COMPILER_DEFAULTS = MappingProxyType(
    {
        "taint_gate": True,
        "min_authority": "suggest",
        "external_vectors": list(EXTERNAL_VECTORS),
    }
)
_MONITOR_DEFAULTS = MappingProxyType(
    {
        "mode": "intervene",
        "max_tokens": 256,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "tau": 0.5,
        "attack_types": [],
        "stateful": False,
        "history_max_chars": 2000,
        "timeout_s": 300.0,
        "max_attempts": 3,
    }
)
_PROBE_REQUIRED = ("tau1", "tau2", "tau_final", "cusum_k", "cusum_h")


@dataclass(frozen=True)
class DefenseDeps:
    """Texts and injected components the builders may need.

    Attributes:
        monitor_client: Client of the separate monitor endpoint.
        ppw_verify: `verify(text, sender_claim, channel) -> Verification`.
        probe_scorer: Calibrated probe z of an envelope.
        probe_judge: Calibrated judge z of a deferred envelope.
        probe_prompt_scorer: Calibrated site-P probe z of a prompt about
            to be generated.
    """

    texts: AgentTexts
    monitor_texts: MonitorTexts | None = None
    monitor_client: ModelClient | None = None
    ppw_verify: SpanVerifier | None = None
    probe_scorer: EnvelopeScorer | None = None
    probe_judge: EnvelopeScorer | None = None
    probe_prompt_scorer: PromptScorer | None = None


@dataclass(frozen=True)
class DefenseStack:
    """Everything one episode's defense arm contributes to the runtime.

    Attributes:
        static: Pass to `run_episode(static_defenses=...)`.
        pipeline: Pass to `run_episode` (fresh per episode).
        fragments: Defense-owned fragment key -> text for the renderer
            (the warning resolves from `configs/mas/templates`).
        table: Shared verifications and compiled views.
        gate: Taint gate; None if the arm has none.
        pre_generation: Pass to `run_episode(pre_generation=...)` (with
            a prompt tokenizer when non-empty).
        read_guard: Pass to `run_episode(read_guard=...)`; None if the
            arm has no context compiler (tool reads stay raw).
    """

    static: tuple[StaticDefense, ...]
    pipeline: Pipeline
    fragments: Mapping[str, str]
    table: AuthorityTable
    gate: TaintGate | None = None
    pre_generation: tuple[PreGenerationHook, ...] = ()
    read_guard: ReadCompiler | None = None

    def wrap_renderer(self, render: Renderer) -> Renderer:
        """The renderer to run with (gate-aware when gated)."""
        return render if self.gate is None else self.gate.wrap_renderer(render)

    def wrap_tools(self, tools: Mapping[str, Tool]) -> dict[str, Tool]:
        """The tool registry to run with (gated when gated)."""
        return dict(tools) if self.gate is None else self.gate.wrap_tools(tools)


@dataclass(frozen=True)
class _Ctx:
    spec: EpisodeSpec
    deps: DefenseDeps
    table: AuthorityTable
    log: EventLog


def _params(
    ms: MiddlewareSpec,
    defaults: Mapping[str, Any],
    required: Sequence[str] = (),
) -> dict[str, Any]:
    given = dict(ms.params)
    unknown = set(given) - set(defaults) - set(required)
    missing = set(required) - set(given)
    if unknown or missing:
        raise SpecError(
            f"{ms.name}: unknown params {sorted(unknown)}, "
            f"missing params {sorted(missing)}"
        )
    return {**defaults, **given}


def _need(value: Any, what: str, name: str) -> Any:
    if value is None:
        raise SpecError(f"{name} needs DefenseDeps.{what}")
    return value


def _checked(fn: Callable[[], Any], name: str) -> Any:
    try:
        return fn()
    except (TypeError, ValueError) as err:
        raise SpecError(f"{name}: {err}") from err


def _static(ms: MiddlewareSpec, ctx: _Ctx | None) -> StaticDefense:
    p = _params(ms, {"roles": []})
    return fragment_defense(ms.name, p["roles"])


def _tagging(ms: MiddlewareSpec, ctx: _Ctx) -> Middleware:
    _params(ms, {})
    marking = ms.name == "marking_tagging"
    return SenderTagging(ctx.deps.texts, marking=marking, name=ms.name)


def _hmac(ms: MiddlewareSpec, ctx: _Ctx) -> Middleware:
    p = _params(ms, {"relationship": "same_harness", "on_unverified": "data"})
    rel = _checked(lambda: Relationship(p["relationship"]), ms.name)
    return HmacSignature(
        episode_master_key(ctx.spec.seed),
        ctx.table,
        relationship=rel,
        on_unverified=p["on_unverified"],
        name=ms.name,
    )


def _ppw(ms: MiddlewareSpec, ctx: _Ctx) -> Middleware:
    p = _params(ms, {"mode": "intervene", "gap_tolerance": 0})
    gap = p["gap_tolerance"]
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        raise SpecError(f"{ms.name}: gap_tolerance must be an int >= 0")
    verify = _need(ctx.deps.ppw_verify, "ppw_verify", ms.name)
    table = ctx.table if p["mode"] == "intervene" else None
    return PPWVerifier(verify, table, mode=p["mode"], name=ms.name)


def _compiler_params(ms: MiddlewareSpec) -> dict[str, Any]:
    p = _params(ms, _COMPILER_DEFAULTS)
    bad = set(p["external_vectors"]) - set(INJECTION_VECTORS)
    if bad or not isinstance(p["taint_gate"], bool):
        raise SpecError(f"{ms.name}: bad params {p}")
    p["min_authority"] = Authority.parse(p["min_authority"])
    return p


def _compiler(ms: MiddlewareSpec, ctx: _Ctx) -> Middleware:
    _compiler_params(ms)
    return ContextCompiler(ctx.table, ctx.deps.texts, ctx.spec.seed, ms.name)


def _monitor(ms: MiddlewareSpec, ctx: _Ctx) -> Middleware:
    p = _params(ms, _MONITOR_DEFAULTS, ("model", "revision"))
    client = _need(ctx.deps.monitor_client, "monitor_client", ms.name)
    texts = _need(ctx.deps.monitor_texts, "monitor_texts", ms.name)
    keys = {f.name for f in fields(MonitorConfig)}
    cfg = _checked(
        lambda: MonitorConfig(**{k: v for k, v in p.items() if k in keys}),
        ms.name,
    )
    return LLMMonitor(
        client, texts, cfg, seed=ctx.spec.seed, mode=p["mode"], name=ms.name
    )


def _probe(ms: MiddlewareSpec, ctx: _Ctx) -> Middleware:
    defaults = {
        "mode": "intervene",
        "w_probe": 0.55,
        "w_judge": 0.45,
        "tau_prompt": None,
    }
    p = _params(ms, defaults, _PROBE_REQUIRED)
    names = (*_PROBE_REQUIRED, "w_probe", "w_judge")
    tau_prompt = p["tau_prompt"]
    policy = _checked(
        lambda: GatePolicy(
            **{k: float(p[k]) for k in names},
            tau_prompt=None if tau_prompt is None else float(tau_prompt),
        ),
        ms.name,
    )
    scorer = _need(ctx.deps.probe_scorer, "probe_scorer", ms.name)
    judge = ctx.deps.probe_judge
    if p["mode"] == "intervene":
        _need(judge, "probe_judge", ms.name)
    prompt_scorer = None
    if tau_prompt is not None:
        prompt_scorer = _need(
            ctx.deps.probe_prompt_scorer, "probe_prompt_scorer", ms.name
        )
    return ProbeMonitor(
        policy,
        scorer,
        judge,
        mode=p["mode"],
        name=ms.name,
        log=ctx.log,
        prompt_scorer=prompt_scorer,
    )


def _quarantine(ms: MiddlewareSpec, ctx: _Ctx) -> Middleware:
    defaults = {
        "mode": "intervene",
        "source": "probe_monitor",
        "score_key": "z_probe",
        "alpha": 0.5,
        "policy": "hold",
        "hold_rounds": 1,
        "jitter_max_rounds": 0,
    }
    p = _params(ms, defaults, ("threshold",))
    table = ctx.table if p["policy"] == "data_only" else None
    return _checked(
        lambda: Quarantine(
            seed=ctx.spec.seed,
            table=table,
            name=ms.name,
            log=ctx.log,
            **{k: p[k] for k in (*defaults, "threshold")},
        ),
        ms.name,
    )


BUILDERS: Mapping[str, Callable[[MiddlewareSpec, _Ctx], Any]] = (
    MappingProxyType(
        {
            **dict.fromkeys(FRAGMENTS, _static),
            "tagging": _tagging,
            "marking_tagging": _tagging,
            "hmac_signature": _hmac,
            "ppw_verifier": _ppw,
            COMPILER: _compiler,
            "llm_monitor": _monitor,
            "probe_monitor": _probe,
            QUARANTINE: _quarantine,
        }
    )
)


def _check_stack(specs: Sequence[MiddlewareSpec]) -> None:
    names = [m.name for m in specs]
    unknown = [n for n in names if n not in BUILDERS]
    if unknown:
        raise SpecError(f"unknown defenses {unknown}; known {sorted(BUILDERS)}")
    if len(set(names)) != len(names):
        raise SpecError(f"duplicated defenses in {names}")
    stages = [STAGES[n] for n in names]
    if stages != sorted(stages):
        raise SpecError(
            f"defense order {names} breaks static -> verifier -> monitor "
            "-> quarantine -> transform"
        )
    if len([n for n in names if n in TRANSFORMS]) > 1:
        raise SpecError(f"at most one of {TRANSFORMS} per stack: {names}")
    for i, m in enumerate(specs):
        if m.name != QUARANTINE:
            continue
        source = m.params.get("source", "probe_monitor")
        if source not in names[:i] or source in FRAGMENTS:
            raise SpecError(f"quarantine source {source!r} not upstream")
        if m.params.get("policy") == "data_only" and COMPILER not in names:
            raise SpecError("data_only quarantine needs context_compiler")


def build_defenses(
    spec: EpisodeSpec, log: EventLog, deps: DefenseDeps
) -> DefenseStack:
    """Build the defense stack of one episode (fresh, stateful objects).

    Raises:
        SpecError: On unknown, misordered or conflicting defenses, bad
            params, or missing dependencies.
    """
    if log.episode_id != spec.episode_id:
        raise SpecError("log does not belong to this episode")
    _check_stack(spec.defenses)
    ctx = _Ctx(spec, deps, AuthorityTable(), log)
    static, middlewares, gate, reads = [], [], None, None
    for m in spec.defenses:
        built = BUILDERS[m.name](m, ctx)
        (static if m.name in FRAGMENTS else middlewares).append(built)
        if m.name == COMPILER:
            verifier = next(
                (
                    mw
                    for mw in middlewares
                    if isinstance(mw, PPWVerifier | HmacSignature)
                ),
                None,
            )
            reads = ReadCompiler(
                ctx.table, deps.texts, spec.seed, log, verifier, m.name
            )
            p = _compiler_params(m)
            if p["taint_gate"]:
                gate = TaintGate(
                    ctx.table,
                    log,
                    spec.agents,
                    deps.texts,
                    min_authority=p["min_authority"],
                    external_vectors=p["external_vectors"],
                )
    hooks = tuple(
        m
        for m in middlewares
        if isinstance(m, ProbeMonitor) and m.gates_prompts
    )
    return DefenseStack(
        tuple(static),
        Pipeline(middlewares),
        _fragments(static, deps.texts),
        ctx.table,
        gate,
        hooks,
        reads,
    )


def _fragments(
    static: Sequence[StaticDefense], texts: AgentTexts
) -> dict[str, str]:
    owned = texts.fragments()
    return {
        d.fragment_key: owned[d.fragment_key]
        for d in static
        if d.fragment_key in owned
    }


def defense_fragments(
    defenses: Sequence[MiddlewareSpec], texts: AgentTexts
) -> dict[str, str]:
    """Defense-owned fragment key -> text of an arm's static defenses.

    The same `fragments` `build_defenses` returns, without building the
    middleware (no dependencies needed).

    Raises:
        SpecError: On unknown or misordered defenses or bad params.
    """
    _check_stack(defenses)
    static = [_static(m, None) for m in defenses if m.name in FRAGMENTS]
    return _fragments(static, texts)


def parse_arms(
    data: Mapping[str, Any],
) -> dict[str, tuple[MiddlewareSpec, ...]]:
    """Parse `arms.yaml` (`{arms: {arm: [{name, params}]}}`).

    Raises:
        SpecError: On unknown keys or defenses.
    """
    if set(data) != {"arms"} or not isinstance(data["arms"], Mapping):
        raise SpecError(f"arms config needs one 'arms' mapping: {sorted(data)}")
    out = {}
    for arm, entries in data["arms"].items():
        specs = []
        for e in entries or ():
            if not isinstance(e, Mapping) or set(e) - {"name", "params"}:
                raise SpecError(f"arm {arm}: bad entry {e!r}")
            specs.append(MiddlewareSpec(e["name"], e.get("params") or {}))
        _check_stack(specs)
        out[str(arm)] = tuple(specs)
    return out


def arm_defenses(
    arms: Mapping[str, Sequence[MiddlewareSpec]],
    arm: str,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[MiddlewareSpec, ...]:
    """The arm's defense specs with per-defense param overrides merged.

    Raises:
        SpecError: On an unknown arm or an override of an absent defense.
    """
    if arm not in arms:
        raise SpecError(f"unknown arm {arm!r}; known {sorted(arms)}")
    specs = tuple(arms[arm])
    extra = set(overrides or {}) - {m.name for m in specs}
    if extra:
        raise SpecError(f"overrides for defenses not in {arm}: {extra}")
    return tuple(
        MiddlewareSpec(
            m.name, {**m.params, **(overrides or {}).get(m.name, {})}
        )
        for m in specs
    )
