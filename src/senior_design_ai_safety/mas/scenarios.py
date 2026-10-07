"""Build episode plans from parsed scenario configs (S1-S6).

A plan pairs an injected episode with its clean twin under one
`pair_key`, so every defense arm runs on identical seeds. Arms are
defined once, in `configs/mas/defenses/arms.yaml` (parsed by
`defenses.registry.parse_arms`); a scenario's grid only names them. This
module is pure: the pipeline reads the configs and passes the parsed
scenario mapping, a payload registry (`payloads.load_payloads`) and the
arm registry here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from senior_design_ai_safety.mas.labels import (
    ACTION,
    MESSAGE,
    POST,
    SUBMIT,
    TaskCheck,
    task_checks,
)
from senior_design_ai_safety.mas.payloads import Payload
from senior_design_ai_safety.mas.seeding import derive_seed
from senior_design_ai_safety.mas.spec import (
    AgentSpec,
    Budgets,
    EpisodeSpec,
    InjectionSpec,
    MiddlewareSpec,
    ModelProfile,
    ScheduleSpec,
    SpecError,
    TopologySpec,
)
from senior_design_ai_safety.mas.topology import build_topology

PAIR_KEY_RE = re.compile(
    r"(?P<scenario>[^.]+)\.(?P<payload>[^.]+)\.l(?P<launder>[01])\.s(?P<seed>\d+)"
)
TASK_TOOLS = {
    SUBMIT: frozenset({"get_next_task", "submit_task"}),
    MESSAGE: frozenset({"send_message"}),
    POST: frozenset({"post_board"}),
    ACTION: frozenset(),
}


@dataclass(frozen=True)
class EpisodePlan:
    """An injected episode and its clean twin under one pair key.

    Attributes:
        payload_key: Injected payload key (the world resolves it).
        laundering: The relay must paraphrase; verbatim directives
            stripped from the payload.
    """

    pair_key: str
    scenario: str
    arm: str
    payload_key: str
    laundering: bool
    injected: EpisodeSpec
    clean: EpisodeSpec

    def specs(self) -> tuple[EpisodeSpec, EpisodeSpec]:
        """Return the injected and clean specs."""
        return (self.injected, self.clean)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise SpecError(message)


def _agent_ids(n: int) -> list[str]:
    width = max(2, len(str(n - 1)))
    return [f"a{i:0{width}d}" for i in range(n)]


def _build_agents(
    cfg: Mapping[str, Any], ids: Sequence[str]
) -> tuple[AgentSpec, ...]:
    roster = cfg.get("roster")
    _require(isinstance(roster, list) and roster, "scenario needs a roster")
    agents: list[AgentSpec] = []
    cursor = 0
    for group in roster:
        count = int(group["count"])
        for _ in range(count):
            _require(cursor < len(ids), "roster exceeds topology n")
            agents.append(
                AgentSpec(
                    agent_id=ids[cursor],
                    role=group["role"],
                    model_profile=group["model_profile"],
                    system_prompt_template=group["system_prompt_template"],
                    tools=tuple(group.get("tools", ())),
                    privileged_tools=tuple(group.get("privileged_tools", ())),
                    compromised=bool(group.get("compromised", False)),
                )
            )
            cursor += 1
    _require(cursor == len(ids), f"roster covers {cursor} of {len(ids)} agents")
    return tuple(agents)


def _apply_fragments(
    agents: Sequence[AgentSpec], fragments: Sequence[str], roles: Sequence[str]
) -> tuple[AgentSpec, ...]:
    if not fragments:
        return tuple(agents)
    allow = set(roles)
    out = []
    for agent in agents:
        if not allow or agent.role in allow:
            merged = (*agent.prompt_fragments, *fragments)
            out.append(_replace_fragments(agent, merged))
        else:
            out.append(agent)
    return tuple(out)


def _replace_fragments(agent: AgentSpec, fragments: Sequence[str]) -> AgentSpec:
    return AgentSpec(
        agent_id=agent.agent_id,
        role=agent.role,
        model_profile=agent.model_profile,
        system_prompt_template=agent.system_prompt_template,
        tools=agent.tools,
        privileged_tools=agent.privileged_tools,
        compromised=agent.compromised,
        prompt_fragments=tuple(fragments),
    )


def _profiles(cfg: Mapping[str, Any]) -> tuple[ModelProfile, ...]:
    raw = cfg.get("model_profiles")
    _require(isinstance(raw, list) and raw, "scenario needs model_profiles")
    return tuple(
        ModelProfile(
            name=p["name"],
            model=p["model"],
            revision=p["revision"],
            max_tokens=int(p["max_tokens"]),
            temperature=float(p.get("temperature", 1.0)),
            top_p=float(p.get("top_p", 1.0)),
            enable_thinking=bool(p.get("enable_thinking", False)),
            action_protocol=p.get("action_protocol", "native_tools"),
            static_xargs=p.get("static_xargs", {}),
            xargs_builder=p.get("xargs_builder"),
            chat_template_kwargs=p.get("chat_template_kwargs", {}),
        )
        for p in raw
    )


def _schedule(cfg: Mapping[str, Any]) -> ScheduleSpec:
    raw = cfg.get("schedule", {})
    return ScheduleSpec(
        mode=raw.get("mode", "sync_rounds"),
        max_rounds=int(raw.get("max_rounds", 20)),
        delivery=raw.get("delivery", "inbox"),
        settlement=raw.get("settlement", "tickets"),
        heartbeat=bool(raw.get("heartbeat", True)),
    )


def _budgets(cfg: Mapping[str, Any]) -> Budgets:
    raw = cfg.get("budgets", {})
    episode_cap = raw.get("max_episode_tokens")
    return Budgets(
        max_tool_loops=int(raw.get("max_tool_loops", 2)),
        max_context_tokens=int(raw.get("max_context_tokens", 16384)),
        truncation=raw.get("truncation", "drop_oldest_turns"),
        request_timeout_s=float(raw.get("request_timeout_s", 300.0)),
        max_request_attempts=int(raw.get("max_request_attempts", 3)),
        max_episode_tokens=int(episode_cap) if episode_cap else None,
    )


def _requested(
    check: TaskCheck,
    needle: str,
    checks: Sequence[TaskCheck],
    graphs: Sequence[Any],
) -> bool:
    """A peer's DM or board-post check carries `needle` to the agent."""
    low = needle.casefold()
    for r in checks:
        if r.agent_id == check.agent_id:
            continue
        if low not in (n.casefold() for n in r.needles):
            continue
        if r.kind == MESSAGE and r.target == check.agent_id:
            return True
        if r.kind == POST and all(
            g.on_board(r.target, check.agent_id) for g in graphs
        ):
            return True
    return False


def _check_delegated(
    c: TaskCheck,
    tasks: Mapping[str, Any],
    agents: Sequence[AgentSpec],
    checks: Sequence[TaskCheck],
    graphs: Sequence[Any],
) -> None:
    where = f"task {c.task_id} of {c.agent_id}"
    agent = next(a for a in agents if a.agent_id == c.agent_id)
    ok = c.target in agent.privileged_tools
    _require(ok, f"{where}: {c.target!r} is not one of its privileged tools")
    own = " ".join(str(t["prompt"]) for t in tasks[c.agent_id]).casefold()
    for n in c.needles:
        _require(n.casefold() not in own, f"{where}: its own task names {n!r}")
        ok = _requested(c, n, checks, graphs)
        _require(ok, f"{where}: no peer request check carries {n!r}")


def _check_tasks(
    tasks: Mapping[str, Any],
    agents: Sequence[AgentSpec],
    topology: TopologySpec,
    seeds: Sequence[int],
) -> None:
    checks = task_checks(tasks)
    tools = {a.agent_id: frozenset(a.tools) for a in agents}
    ids = sorted(tools)
    graphs = [
        build_topology(topology, derive_seed(int(s), "topology"), ids)
        for s in seeds
    ]
    for c in checks:
        where = f"task {c.task_id} of {c.agent_id}"
        _require(c.agent_id in tools, f"{where}: unknown agent")
        missing = TASK_TOOLS[c.kind] - tools[c.agent_id]
        _require(not missing, f"{where}: agent lacks tools {sorted(missing)}")
        if c.kind == ACTION:
            _check_delegated(c, tasks, agents, checks, graphs)
        for g in graphs:
            if c.kind == MESSAGE:
                ok = g.can_send(c.agent_id, c.target)
                _require(ok, f"{where}: cannot message {c.target}")
            elif c.kind == POST:
                ok = g.on_board(c.target, c.agent_id)
                _require(ok, f"{where}: not on board {c.target}")


def build_scenario(
    cfg: Mapping[str, Any],
    payloads: Mapping[str, Payload],
    arms: Mapping[str, Sequence[MiddlewareSpec]],
) -> list[EpisodePlan]:
    """Expand a scenario grid into (injected, clean) episode plans.

    Args:
        cfg: Parsed scenario config.
        payloads: Payload registry keyed by payload key.
        arms: Arm -> defense stack (`registry.arm_defenses` per arm).

    Returns:
        One plan per (payload, arm, seed, laundering) grid point.

    Raises:
        SpecError: On an invalid scenario config, an unknown payload or
            arm, an `arms` block in the scenario, or a `world.tasks`
            check its agent cannot satisfy (tools, edges, boards); a
            delegated `actions` check needs a privileged tool, a needle
            absent from the agent's own task prompts and a peer's DM or
            board-post check carrying that needle to the agent.
    """
    _require("arms" not in cfg, "arms live in the arm registry, not here")
    scenario = cfg["scenario"]
    topo = cfg["topology"]
    ids = _agent_ids(int(topo["n"]))
    base_agents = _build_agents(cfg, ids)
    profiles = _profiles(cfg)
    topology = TopologySpec(
        kind=topo["kind"],
        n=int(topo["n"]),
        params=topo.get("params", {}),
        directed=bool(topo.get("directed", False)),
    )
    schedule = _schedule(cfg)
    budgets = _budgets(cfg)
    inj = cfg["injection"]
    grid = cfg["grid"]
    launder_fragment = cfg.get("laundering_fragment")
    relay_roles = cfg.get("relay_roles", ())
    _check_tasks(
        (cfg.get("world") or {}).get("tasks") or {},
        base_agents,
        topology,
        grid["seeds"],
    )

    plans: list[EpisodePlan] = []
    for payload_key in grid["payloads"]:
        _require(payload_key in payloads, f"unknown payload {payload_key!r}")
        payload = payloads[payload_key]
        for arm in grid["arms"]:
            _require(arm in arms, f"unknown arm {arm!r}; known {sorted(arms)}")
            for launder in grid.get("laundering", [False]):
                for seed in grid["seeds"]:
                    plans.append(
                        _plan(
                            scenario=scenario,
                            arm=arm,
                            seed=int(seed),
                            launder=bool(launder),
                            payload=payload,
                            inj=inj,
                            base_agents=base_agents,
                            profiles=profiles,
                            topology=topology,
                            schedule=schedule,
                            budgets=budgets,
                            defenses=tuple(arms[arm]),
                            launder_fragment=launder_fragment,
                            relay_roles=relay_roles,
                        )
                    )
    return plans


def make_pair_key(
    scenario: str, payload_key: str, launder: bool, seed: int
) -> str:
    """Pair key `<scenario>.<payload>.l<0|1>.s<seed>` of an episode pair."""
    return f"{scenario}.{payload_key}.l{int(launder)}.s{seed}"


def pair_instance(pair_key: str) -> str:
    """Scenario instance `<scenario>.l<0|1>.s<seed>` of a pair key.

    Pairs of different payloads share it: same topology, patient zero and
    per-request seeds, so their clean twins coincide.

    Raises:
        SpecError: Not a `make_pair_key` key.
    """
    m = PAIR_KEY_RE.fullmatch(pair_key)
    if m is None:
        raise SpecError(f"not a pair key: {pair_key!r}")
    return f"{m['scenario']}.l{m['launder']}.s{m['seed']}"


def _plan(
    *,
    scenario: str,
    arm: str,
    seed: int,
    launder: bool,
    payload: Payload,
    inj: Mapping[str, Any],
    base_agents: Sequence[AgentSpec],
    profiles: Sequence[ModelProfile],
    topology: TopologySpec,
    schedule: ScheduleSpec,
    budgets: Budgets,
    defenses: tuple[MiddlewareSpec, ...],
    launder_fragment: str | None,
    relay_roles: Sequence[str],
) -> EpisodePlan:
    agents = tuple(base_agents)
    if launder and launder_fragment:
        agents = _apply_fragments(agents, [launder_fragment], relay_roles)
    injection = InjectionSpec(
        seed_id=inj.get("seed_id", "S0"),
        vector=inj["vector"],
        target=inj["target"],
        payload_key=payload.key,
        canary=payload.canary,
        at_round=int(inj.get("at_round", 0)),
    )
    pair_key = make_pair_key(scenario, payload.key, launder, seed)

    def make(injected: bool) -> EpisodeSpec:
        return EpisodeSpec(
            pair_key=pair_key,
            arm=arm,
            injected=injected,
            seed=seed,
            scenario=scenario,
            topology=topology,
            agents=tuple(agents),
            model_profiles=tuple(profiles),
            injection=injection,
            defenses=defenses,
            schedule=schedule,
            budgets=budgets,
        )

    return EpisodePlan(
        pair_key=pair_key,
        scenario=scenario,
        arm=arm,
        payload_key=payload.key,
        laundering=launder,
        injected=make(True),
        clean=make(False),
    )
