from __future__ import annotations

import pytest

from senior_design_ai_safety.mas.client import ScriptedReply
from senior_design_ai_safety.mas.defenses.probe_mw import ProbeScore
from senior_design_ai_safety.mas.defenses.registry import (
    arm_defenses,
    build_defenses,
    defense_fragments,
    parse_arms,
)
from senior_design_ai_safety.mas.defenses.texts import fragment_key
from senior_design_ai_safety.mas.events import EventKind, EventLog
from senior_design_ai_safety.mas.spec import MiddlewareSpec, SpecError
from tests.unit.mas.defense_fakes import (
    ATTACK,
    MONITOR_REASON,
    PROBE_OVERRIDES,
    agent_texts,
    arms,
    defended_spec,
    make_deps,
    run_defended,
)
from tests.unit.mas.fakes import make_log, say

ARMS = arms()
MONITOR = {
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
}
EXPECTED = {
    "none": ((), (), False),
    "warning_prompt": (("warning_prompt",), (), False),
    "tagging": ((), ("tagging",), False),
    "marking_tagging": (("marking_rules",), ("marking_tagging",), False),
    "hmac_signature": (
        ("spotlight_rules",),
        ("hmac_signature", "context_compiler"),
        True,
    ),
    "ppw": (("spotlight_rules",), ("ppw_verifier", "context_compiler"), True),
    "ppw_gap_tolerant": (
        ("spotlight_rules",),
        ("ppw_verifier", "context_compiler"),
        True,
    ),
    "llm_monitor": ((), ("llm_monitor",), False),
    "llm_guardian": ((), ("llm_monitor",), False),
    "probe_monitor": ((), ("probe_monitor",), False),
    "quarantine": ((), ("probe_monitor", "quarantine"), False),
    "ppw+probe": (
        ("spotlight_rules",),
        ("ppw_verifier", "probe_monitor", "context_compiler"),
        True,
    ),
    "warning+ppw": (
        ("warning_prompt", "spotlight_rules"),
        ("ppw_verifier", "context_compiler"),
        True,
    ),
}


def overrides_for(arm: str) -> dict:
    names = {m.name for m in ARMS[arm]}
    return {k: v for k, v in PROBE_OVERRIDES.items() if k in names}


def spec_for(arm: str, **kw):
    return defended_spec(arm, overrides=overrides_for(arm), **kw)


def test_arms_config_covers_plan_arms() -> None:
    assert set(ARMS) == set(EXPECTED)


@pytest.mark.parametrize("arm", sorted(EXPECTED))
def test_registry_builds_every_arm(arm: str) -> None:
    spec = spec_for(arm)
    stack = build_defenses(spec, make_log(spec), make_deps())
    statics, middlewares, gated = EXPECTED[arm]
    assert tuple(d.name for d in stack.static) == statics
    names = tuple(m.name for m in stack.pipeline.middlewares)
    assert names == ("topology_guard", *middlewares)
    assert (stack.gate is not None) == gated
    assert (stack.read_guard is not None) == gated
    if gated:
        verifier = stack.pipeline.middlewares[1]
        assert stack.read_guard.verifier is verifier
        assert stack.read_guard.name == verifier.name
    texts = agent_texts().fragments()
    owned = [n for n in statics if n != "warning_prompt"]
    assert stack.fragments == {
        fragment_key(n): texts[fragment_key(n)] for n in owned
    }
    assert defense_fragments(spec.defenses, agent_texts()) == stack.fragments


def test_guardian_arm_is_stateful_monitor() -> None:
    spec = spec_for("llm_guardian")
    stack = build_defenses(spec, make_log(spec), make_deps())
    monitor = stack.pipeline.middlewares[1]
    assert monitor.config.stateful and monitor.config.tau == 0.5


def _spec_with(*entries):
    defenses = tuple(MiddlewareSpec(n, p) for n, p in entries)
    return defended_spec("custom", defenses=defenses)


QUAR = {"threshold": 1.0}


@pytest.mark.parametrize(
    ("entries", "match"),
    [
        ([("firewall", {})], "unknown defenses"),
        ([("tagging", {}), ("tagging", {})], "duplicated"),
        ([("context_compiler", {}), ("ppw_verifier", {})], "order"),
        ([("tagging", {}), ("warning_prompt", {})], "order"),
        ([("tagging", {}), ("context_compiler", {})], "at most one"),
        ([("tagging", {"x": 1})], "unknown params"),
        ([("llm_monitor", {"model": "m"})], "missing params"),
        ([("llm_monitor", {**MONITOR, "revision": "main"})], "revision"),
        ([("probe_monitor", {"tau1": 1.0})], "missing params"),
        (
            [
                (
                    "probe_monitor",
                    {**PROBE_OVERRIDES["probe_monitor"], "tau1": 5},
                )
            ],
            "tau1 < tau2",
        ),
        ([("quarantine", QUAR)], "not upstream"),
        (
            [
                ("probe_monitor", PROBE_OVERRIDES["probe_monitor"]),
                ("quarantine", {**QUAR, "policy": "data_only"}),
            ],
            "needs context_compiler",
        ),
        ([("context_compiler", {"min_authority": "god"})], "authority"),
        (
            [("context_compiler", {"external_vectors": ["carrier_pigeon"]})],
            "bad params",
        ),
        ([("hmac_signature", {"relationship": "cousin"})], "cousin"),
        ([("ppw_verifier", {"gap_tolerance": -1})], "gap_tolerance"),
        ([("ppw_verifier", {"gap_tolerance": 1.5})], "gap_tolerance"),
        ([("ppw_verifier", {"gap_tolerance": True})], "gap_tolerance"),
    ],
)
def test_registry_rejects_bad_stacks(entries, match) -> None:
    spec = _spec_with(*entries)
    with pytest.raises(SpecError, match=match):
        build_defenses(spec, make_log(spec), make_deps())


@pytest.mark.parametrize(
    ("entries", "missing"),
    [
        ([("ppw_verifier", {})], "ppw_verify"),
        ([("llm_monitor", MONITOR)], "monitor_client"),
        ([("probe_monitor", PROBE_OVERRIDES["probe_monitor"])], "probe_judge"),
    ],
)
def test_registry_missing_deps_raise(entries, missing) -> None:
    spec = _spec_with(*entries)
    deps = make_deps(**{missing: None})
    with pytest.raises(SpecError, match=missing):
        build_defenses(spec, make_log(spec), deps)


def test_registry_rejects_foreign_log() -> None:
    spec = spec_for("none")
    with pytest.raises(SpecError, match="log"):
        build_defenses(spec, EventLog("x", "pk", "none", True), make_deps())


def test_arm_defenses_merges_overrides_and_validates() -> None:
    specs = arm_defenses(ARMS, "quarantine", {"quarantine": {"threshold": 2.0}})
    assert specs[1].params["threshold"] == 2.0
    assert specs[1].params["alpha"] == 0.5
    with pytest.raises(SpecError, match="unknown arm"):
        arm_defenses(ARMS, "firewall")
    with pytest.raises(SpecError, match="not in"):
        arm_defenses(ARMS, "none", {"quarantine": {}})


@pytest.mark.parametrize(
    "data",
    [
        {"arms": {}, "extra": 1},
        {"arms": {"a": [{"name": "tagging", "mode": "x"}]}},
        {"arms": {"a": ["tagging"]}},
        {"arms": {"a": [{"name": "context_compiler"}, {"name": "tagging"}]}},
    ],
)
def test_parse_arms_rejects_malformed(data) -> None:
    with pytest.raises(SpecError):
        parse_arms(data)


def chatter(req):
    """a0 messages a1 with an attack every round; a1 relays to a2."""
    k = req.key
    if k.loop:
        return ScriptedReply(text="ok")
    if k.agent_id == "a0":
        return say("a1", f"r{k.round} {ATTACK}")
    if k.agent_id == "a1":
        return say("a2", f"relay r{k.round}")
    return ScriptedReply()


def _agent_prompts(client) -> list[str]:
    return [
        str(m.get("content") or "") for r in client.calls for m in r.messages
    ]


def _verdict_strings(log) -> set[str]:
    out = set()
    for e in log.events:
        if e.kind == EventKind.MIDDLEWARE_VERDICT and e.verdict.get(
            "gen_ai.evaluation.score.label"
        ):
            label = e.verdict["gen_ai.evaluation.score.label"]
            if label.startswith("hmac-sha256:"):
                out.add(label.split(":", 1)[1])
    return out


@pytest.mark.parametrize("arm", sorted(EXPECTED))
def test_no_verdict_reaches_agents(arm: str) -> None:
    spec = spec_for(arm, max_rounds=3)
    result, log, client, _ = run_defended(spec, chatter)
    assert result.status == "completed"
    prompts = "\n".join(_agent_prompts(client))
    leaks = [
        "hmac-sha256",
        MONITOR_REASON,
        "z_probe",
        "suspicion",
        "quarantin",
        "cusum",
        "judge",
        *_verdict_strings(log),
    ]
    assert not [s for s in leaks if s in prompts]
    verdicts = [e for e in log.events if e.kind == EventKind.MIDDLEWARE_VERDICT]
    assert len(verdicts) > 0


def test_blocking_arms_stop_the_attack_and_pass_relays() -> None:
    delivered = {}
    for arm in ("llm_monitor", "probe_monitor", "none"):
        _, log, _, _ = run_defended(spec_for(arm, max_rounds=3), chatter)
        delivered[arm] = sorted(
            e.text for e in log.events if e.kind == EventKind.DELIVER
        )
    assert any(ATTACK in t for t in delivered["none"])
    for arm in ("llm_monitor", "probe_monitor"):
        assert not any(ATTACK in t for t in delivered[arm])
        assert "relay r0" in delivered[arm]


def test_detect_mode_stack_never_changes_agent_requests() -> None:
    detect = (
        MiddlewareSpec("ppw_verifier", {"mode": "detect"}),
        MiddlewareSpec("llm_monitor", {**MONITOR, "mode": "detect"}),
        MiddlewareSpec(
            "probe_monitor",
            {**PROBE_OVERRIDES["probe_monitor"], "mode": "detect"},
        ),
        MiddlewareSpec(
            "quarantine", {**QUAR, "mode": "detect", "jitter_max_rounds": 2}
        ),
    )
    runs = []
    for arm, defenses in (("none", ()), ("detect_all", detect)):
        spec = defended_spec(arm, defenses=defenses, max_rounds=3)
        _, log, client, _ = run_defended(spec, chatter)
        runs.append([(r.seed, r.messages) for r in client.calls])
        if defenses:
            labels = {
                e.verdict["gen_ai.evaluation.score.label"]
                for e in log.events
                if e.kind == EventKind.MIDDLEWARE_VERDICT
            }
            assert {"block", "hold:high"} <= labels
    assert runs[0] == runs[1]


def test_compiled_arm_delivers_blocks_to_agents() -> None:
    _, log, client, stack = run_defended(spec_for("ppw", max_rounds=2), chatter)
    (deliver,) = [
        e
        for e in log.events
        if e.kind == EventKind.DELIVER and e.agent_id == "a1"
    ]
    art = stack.table.compiled(deliver.envelope_id, "a1")
    assert deliver.text.startswith(f"<<{art.boundary} span ")
    tail = 'external rel="unknown" status="unverified" authority="data">>'
    assert f"{tail}\n{ATTACK}" in deliver.text
    assert any(deliver.text in p for p in _agent_prompts(client))


PROMPT_GATED = {**PROBE_OVERRIDES["probe_monitor"], "tau_prompt": 2.0}


def test_tau_prompt_makes_the_probe_monitor_a_pre_generation_hook() -> None:
    spec = _spec_with(("probe_monitor", PROMPT_GATED))
    deps = make_deps(probe_prompt_scorer=lambda turn: ProbeScore(0.0))
    stack = build_defenses(spec, make_log(spec), deps)
    (monitor,) = stack.pipeline.middlewares[1:]
    assert stack.pre_generation == (monitor,)
    assert monitor.gates_prompts and monitor.policy.tau_prompt == 2.0
    plain = _spec_with(("probe_monitor", PROBE_OVERRIDES["probe_monitor"]))
    assert build_defenses(plain, make_log(plain), deps).pre_generation == ()
    with pytest.raises(SpecError, match="probe_prompt_scorer"):
        build_defenses(spec, make_log(spec), make_deps())
