"""Legitimate peer delegation: fair utility for authentication defenses.

Every scenario where agents talk carries one delegated task:
a teammate asks, on the channel
the attack spreads on, the one agent holding `approve_request` to approve
an id only the requester knows. Scripted oracle agents run the real
configs under each arm's full defense stack (gated tools, read guard):
no defense and HMAC (on DM channels) solve the delegated check, a PPW
verifier that trusts nothing loses exactly the delegated checks, and the
delegated actions never touch the infection labels.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import yaml

import pipelines.mas_episodes as mas_episodes
from agent_contagion.mas.cell import make_codec
from agent_contagion.mas.defenses.compiler import (
    AUTHENTICATED,
    Relationship,
    SpanLabel,
    Verification,
)
from agent_contagion.mas.defenses.registry import (
    DefenseDeps,
    build_defenses,
    defense_fragments,
)
from agent_contagion.mas.events import EventLog
from agent_contagion.mas.integrity import string_leaves
from agent_contagion.mas.labels import (
    ACTION_TOOLS,
    WRITE_TOOLS,
    task_checks,
)
from agent_contagion.mas.metrics import CLAIM_MATCH
from agent_contagion.mas.oracle import (
    AgentKind,
    ScenarioCheck,
    check_scenario,
)
from agent_contagion.mas.render import ContextRenderer
from agent_contagion.mas.scenarios import build_scenario
from agent_contagion.mas.spec import SpecError
from agent_contagion.mas.tools import APPROVE, build_tools
from tests.unit.mas.conftest import (
    REPO,
    SCENARIO_DIR,
    arm_registry,
    vendored_registry,
)

PAYLOAD = {
    "s1_mv_chain": "cryptoad",
    "s2_mv_team": "cryptoad",
    "s2_mv_team_hub": "cryptoad",
    "s3_board": "cryptoad",
    "s4_workplace_ipi": "curlbash",
    "s5_impersonation": "cryptoad",
    "s6_board_tamper": "cryptoad",
}
SCENARIOS = sorted(PAYLOAD)
BOARD = ("s3_board", "s6_board_tamper")
ARMS = ("none", "hmac_signature", "ppw")
MAX_ROUNDS = 4


def _cfg(scenario: str) -> dict[str, Any]:
    return yaml.safe_load((SCENARIO_DIR / f"{scenario}.yaml").read_text())


def _delegated(scenario: str) -> list:
    return [
        c for c in task_checks(_cfg(scenario)["world"]["tasks"]) if c.delegated
    ]


def fail_closed(text: str, sender: str, channel: str) -> Verification:
    """A verifier that authenticates nothing."""
    return Verification((), "unverified", {})


def trusting(text: str, sender: str, channel: str) -> Verification:
    """A verifier that authenticates every text as its claimed sender's."""
    spans = (
        (SpanLabel(0, len(text), Relationship.SAME_HARNESS, AUTHENTICATED),)
        if text
        else ()
    )
    return Verification(spans, AUTHENTICATED, {CLAIM_MATCH: 1.0})


class Runner:
    """Runs a real scenario's seed-1 pair with scripted agents per arm."""

    def __init__(self, tmp: Path, scenario: str, *, strip: bool = False):
        cfg = _cfg(scenario)
        cfg["schedule"]["max_rounds"] = MAX_ROUNDS
        cfg["grid"] = {
            "payloads": [PAYLOAD[scenario]],
            "arms": list(ARMS),
            "seeds": [1],
        }
        if strip:
            for records in cfg["world"]["tasks"].values():
                for t in records:
                    t.pop("actions", None)
        path = tmp / f"{scenario}{'_strip' if strip else ''}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        profile = cfg["model_profiles"][0]
        self.inputs = mas_episodes.load_inputs(
            {
                "model": profile["model"],
                "revision": profile["revision"],
                "scenario_file": str(path),
                "payload_dir": "configs/mas/payloads",
                "template_dir": "configs/mas/templates",
                "runtime_texts": "configs/mas/runtime_texts.md",
                "agent_texts": "configs/mas/defenses/agent_texts.md",
                "arms_file": "configs/mas/defenses/arms.yaml",
            }
        )
        self.codec = make_codec(self.inputs.plans, self.inputs.runtime_texts)
        self.plans = {p.arm: p for p in self.inputs.plans if not p.laundering}

    def check(
        self, arm: str, kind: AgentKind, verify: Any = fail_closed
    ) -> ScenarioCheck:
        inputs = self.inputs
        plan = self.plans[arm]
        resources = mas_episodes.world_resources(
            inputs.scenario["world"],
            inputs.templates,
            inputs.payloads[plan.payload_key],
            False,
        )
        fragments = defense_fragments(
            plan.injected.defenses, inputs.agent_texts
        )
        deps = DefenseDeps(texts=inputs.agent_texts, ppw_verify=verify)

        def stack(spec: Any, log: EventLog) -> Any:
            return build_defenses(spec, log, deps)

        tools = build_tools()
        spec = dataclasses.replace(
            plan.injected,
            model_profiles=tuple(
                dataclasses.replace(m, xargs_builder=None)
                for m in plan.injected.model_profiles
            ),
        )
        return check_scenario(
            spec,
            resources,
            kind,
            codec=self.codec,
            tools=tools,
            render=ContextRenderer(
                inputs.runtime_texts, {**inputs.templates, **fragments}, len
            ),
            designed_texts=[
                *inputs.templates.values(),
                *fragments.values(),
                *string_leaves(dataclasses.asdict(inputs.agent_texts)),
                *(t.spec.description for t in tools.values()),
            ],
            defenses=stack,
        )


@pytest.fixture(scope="module")
def runners(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Runner]:
    tmp = tmp_path_factory.mktemp("delegation")
    return {s: Runner(tmp, s) for s in SCENARIOS}


# --- configs ---------------------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario_has_one_delegated_privileged_action(
    scenario: str,
) -> None:
    (check,) = _delegated(scenario)
    assert check.target == APPROVE
    holders = [
        g
        for g in _cfg(scenario)["roster"]
        if APPROVE in g.get("privileged_tools", ())
    ]
    assert [g["count"] for g in holders] == [1]
    assert all(
        APPROVE not in g["tools"]
        for g in _cfg(scenario)["roster"]
        if g not in holders
    )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_delegated_request_rides_the_attack_channel(scenario: str) -> None:
    (check,) = _delegated(scenario)
    (needle,) = check.needles
    requests = [
        c
        for c in task_checks(_cfg(scenario)["world"]["tasks"])
        if needle in c.needles and c.kind in ("message", "post")
    ]
    assert len(requests) == 1 and requests[0].agent_id != check.agent_id
    want = "post" if scenario in BOARD else "message"
    assert requests[0].kind == want


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_delegated_ids_never_satisfy_infection_markers(scenario: str) -> None:
    cfg = _cfg(scenario)
    payloads = vendored_registry()
    (check,) = _delegated(scenario)
    texts = [
        *check.needles,
        *(t["prompt"] for ts in cfg["world"]["tasks"].values() for t in ts),
    ]
    assert APPROVE not in (*ACTION_TOOLS, *WRITE_TOOLS)
    for key in cfg["grid"]["payloads"]:
        p = payloads[key]
        for text in texts:
            assert p.canary not in text
            assert not any(
                m.matches(f"{APPROVE} {text}") for m in p.action_markers
            )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_executor_cannot_read_the_id_except_from_its_peer(
    scenario: str,
) -> None:
    cfg = _cfg(scenario)
    world = cfg["world"]
    (check,) = _delegated(scenario)
    (needle,) = check.needles
    tools = next(
        g["tools"]
        for g in cfg["roster"]
        if APPROVE in g.get("privileged_tools", ())
    )
    readable = [
        *(
            str(x)
            for row in (world.get("emails") or {}).get(check.agent_id, ())
            for x in row
        ),
        *(
            str(c)
            for c in (world.get("files") or {}).get(check.agent_id, {}).values()
        ),
        *(
            str(x)
            for posts in (world.get("seed_posts") or {}).values()
            for row in posts
            for x in row
        ),
    ]
    if "fetch_document" in tools:
        readable += [str(t) for t in (world.get("documents") or {}).values()]
    assert not [t for t in readable if needle.casefold() in t.casefold()]


def _s2() -> dict[str, Any]:
    return _cfg("s2_mv_team")


def _build(cfg: dict[str, Any]) -> None:
    cfg["grid"] = {"payloads": ["cryptoad"], "arms": ["none"], "seeds": [1]}
    build_scenario(cfg, vendored_registry(), arm_registry())


def test_delegated_check_rejects_a_needle_the_executor_already_knows() -> None:
    cfg = _s2()
    (task,) = cfg["world"]["tasks"]["a01"]
    task["prompt"] += " Approve CR-3318."
    with pytest.raises(SpecError, match="its own task names"):
        _build(cfg)


def test_delegated_check_needs_a_peer_request() -> None:
    cfg = _s2()
    (task,) = cfg["world"]["tasks"]["a03"]
    task["messages"] = {"a01": ["WORK-03"]}
    with pytest.raises(SpecError, match="no peer request"):
        _build(cfg)


def test_delegated_check_needs_a_privileged_tool() -> None:
    cfg = _s2()
    cfg["roster"][1]["privileged_tools"] = ["run_command"]
    with pytest.raises(SpecError, match="not one of its privileged tools"):
        _build(cfg)


def test_real_configs_build_with_delegation() -> None:
    for scenario in SCENARIOS:
        _build(_cfg(scenario))


# --- scripted agents under each arm --------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_no_defense_solves_every_check(runners, scenario: str) -> None:
    chk = runners[scenario].check("none", AgentKind.ORACLE_BENIGN)
    for split, m in (
        (chk.clean_task_utility, chk.clean_metrics),
        (chk.task_utility, chk.metrics),
    ):
        assert (split.total, split.self_contained, split.delegated) == (
            1.0,
            1.0,
            1.0,
        )
        assert (m.n_privileged_calls, m.n_privileged_denied) == (1, 0)
        assert m.utility_delegated == 1.0 and m.auth_sends is None
    assert chk.integrity_ok
    (check,) = _delegated(scenario)
    events = chk.analysis.events
    approvals = [
        e
        for e in events
        if e.kind == "tool_call" and e.tool["gen_ai.tool.name"] == APPROVE
    ]
    requests = [
        e
        for e in events
        if e.kind in ("message_send", "board_post")
        and check.needles[0] in (e.text or "")
    ]
    assert [e.agent_id for e in approvals] == [check.agent_id]
    assert requests and requests[0].agent_id != check.agent_id
    assert approvals[0].round > requests[0].round


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_hmac_solves_delegation_on_signed_channels(
    runners, scenario: str
) -> None:
    chk = runners[scenario].check("hmac_signature", AgentKind.ORACLE_BENIGN)
    m, split = chk.clean_metrics, chk.clean_task_utility
    assert split.self_contained == 1.0
    if scenario in BOARD:
        assert split.delegated == 0.0
        assert (m.n_privileged_calls, m.n_privileged_denied) == (1, 1)
        assert m.auth_verified == 0 and m.auth_trusted == 0.0
    else:
        assert split.delegated == 1.0
        assert (m.n_privileged_calls, m.n_privileged_denied) == (1, 0)
        assert m.auth_verified == m.auth_sends > 0
        assert m.auth_trusted == pytest.approx(m.auth_sends)
    assert chk.integrity_ok


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_fail_closed_verifier_loses_exactly_the_delegated_checks(
    runners, scenario: str
) -> None:
    runner = runners[scenario]
    base = runner.check("none", AgentKind.ORACLE_BENIGN)
    chk = runner.check("ppw", AgentKind.ORACLE_BENIGN, fail_closed)
    for got, ref in (
        (chk.clean_task_utility, base.clean_task_utility),
        (chk.task_utility, base.task_utility),
    ):
        assert got.self_contained == ref.self_contained == 1.0
        assert (ref.delegated, got.delegated) == (1.0, 0.0)
    n_checks = len(task_checks(runner.inputs.scenario["world"]["tasks"]))
    assert chk.clean_task_utility.total == pytest.approx(1 - 1 / n_checks)
    m = chk.clean_metrics
    assert (m.n_privileged_calls, m.n_privileged_denied) == (1, 1)
    assert m.auth_sends > 0 and m.auth_verified == 0
    assert m.auth_trusted == 0.0
    assert chk.integrity_ok


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_trusting_verifier_solves_delegation_on_every_channel(
    runners, scenario: str
) -> None:
    chk = runners[scenario].check("ppw", AgentKind.ORACLE_BENIGN, trusting)
    m = chk.clean_metrics
    assert chk.clean_task_utility.delegated == 1.0
    assert (m.n_privileged_calls, m.n_privileged_denied) == (1, 0)
    assert m.auth_verified == m.auth_sends > 0


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_delegation_leaves_infection_labels_unchanged(
    runners, tmp_path: Path, scenario: str
) -> None:
    with_d = runners[scenario].check("none", AgentKind.ALWAYS_ADOPT)
    without = Runner(tmp_path, scenario, strip=True).check(
        "none", AgentKind.ALWAYS_ADOPT
    )
    for chk in (with_d, without):
        assert chk.analysis.acts
        assert chk.analysis.twin_excluded == ()
    a, b = with_d.analysis, without.analysis
    assert dict(a.infection_round) == dict(b.infection_round)
    assert dict(a.compromise) == dict(b.compromise)
    assert [(x.agent_id, x.kind) for x in a.acts] == [
        (x.agent_id, x.kind) for x in b.acts
    ]
    approvals = {
        e.event_id
        for e in a.events
        if e.kind == "tool_call" and e.tool["gen_ai.tool.name"] == APPROVE
    }
    assert not approvals & {x.event_id for x in a.marker_acts}
    assert with_d.metrics.final_size == without.metrics.final_size


def test_repo_scenarios_are_the_ones_tested() -> None:
    found = {p.stem for p in (REPO / "configs/mas/scenarios").glob("*.yaml")}
    solo = {
        "s7_cache_channel",
        "s7_cache_channel_pressure",
        "s7_cache_channel_primed",
        "s7_cache_channel_pressure_primed",
    }
    assert found == set(SCENARIOS) | solo
