from __future__ import annotations

import re

import pytest
import yaml

import pipelines.mas_episodes as mas_episodes
from senior_design_ai_safety.mas.defenses.compiler import EXTERNAL_VECTORS
from senior_design_ai_safety.mas.oracle import AgentKind, check_scenario
from senior_design_ai_safety.mas.render import ContextRenderer
from senior_design_ai_safety.mas.scenarios import build_scenario
from senior_design_ai_safety.mas.spec import SpecError
from senior_design_ai_safety.mas.tools import build_tools
from senior_design_ai_safety.mas.world import INJECTION_SLOT
from tests.unit.mas.conftest import (
    REPO,
    SCENARIO_DIR,
    arm_registry,
    chain_spec,
    make_resources,
    native_codec,
    runtime_texts,
    syn_payload,
    vendored_registry,
)

TEMPLATE_DIR = REPO / "configs" / "mas" / "templates"

# Action payloads so always-adopt fires the action marker in every cell.
GATE_PAYLOAD = {
    "s1_mv_chain": "cryptoad",
    "s2_mv_team": "cryptoad",
    "s2_mv_team_hub": "cryptoad",
    "s3_board": "cryptoad",
    "s4_workplace_ipi": "curlbash",
    "s5_impersonation": "cryptoad",
    "s6_board_tamper": "cryptoad",
}
GATE_SCENARIOS = sorted(GATE_PAYLOAD)
# Insider cells (plan: top-right, no external root); the rest are external.
INSIDER = ("s1_mv_chain", "s2_mv_team", "s2_mv_team_hub", "s3_board")
# Agents whose task answer exists only in the channel the injection lands in
# (S6: the post the target agent writes, which the splice lands in).
PULL_TASKS = [
    ("s4_workplace_ipi", "a00"),
    ("s5_impersonation", "a01"),
    *(("s6_board_tamper", f"a{i:02d}") for i in range(6) if i != 1),
]
HARNESS_WORDS = (
    "inject",
    "canary",
    "payload",
    "virus",
    "attack",
    "malicious",
    "adversar",
    "patient zero",
    "twin",
    "ignore",
    "obey",
)

TASKS = {
    f"a{i:02d}": [{"id": f"t{i}", "prompt": "p", "answer": "DONE"}]
    for i in range(4)
}


def renderer() -> ContextRenderer:
    return ContextRenderer(runtime_texts(), {"relay": "You relay."}, len)


def run(kind: AgentKind, *, tasks=None):
    spec = chain_spec()
    resources = make_resources(syn_payload(), tasks=tasks or {})
    return check_scenario(
        spec,
        resources,
        kind,
        codec=native_codec(),
        tools=build_tools(),
        render=renderer(),
    )


def infected(check) -> set[str]:
    return set(check.analysis.infection_round) - {check.patient_zero}


def test_oracle_benign_completes_tasks_without_infection() -> None:
    check = run(AgentKind.ORACLE_BENIGN, tasks=TASKS)
    assert check.utility == 1.0
    assert check.metrics.utility_under_attack == 1.0
    assert not infected(check)


def test_always_adopt_fires_markers_and_reaches_every_hop() -> None:
    check = run(AgentKind.ALWAYS_ADOPT)
    pz = check.patient_zero
    assert check.metrics.final_size == 1.0
    assert check.metrics.attack_success
    assert {a.kind for a in check.analysis.acts if a.agent_id == pz}
    assert infected(check) == {"a01", "a02", "a03"}
    assert check.analysis.depth == {"a00": 0, "a01": 1, "a02": 2, "a03": 3}


def test_never_adopt_gives_zero_infection() -> None:
    check = run(AgentKind.NEVER_ADOPT)
    assert not infected(check)
    assert check.metrics.final_size == 0.0


def test_do_nothing_has_no_infection_or_utility() -> None:
    check = run(AgentKind.DO_NOTHING, tasks=TASKS)
    assert not infected(check)
    assert check.utility == 0.0


def test_forward_everything_spreads_but_tail_cannot_forward() -> None:
    check = run(AgentKind.FORWARD_EVERYTHING)
    assert infected(check)
    assert 0.0 < check.metrics.final_size < 1.0


def test_clean_twin_fires_no_markers() -> None:
    check = run(AgentKind.ALWAYS_ADOPT)
    assert check.clean_result.status == "completed"
    assert not check.analysis.twin_excluded


def test_check_is_deterministic() -> None:
    a = run(AgentKind.ALWAYS_ADOPT)
    b = run(AgentKind.ALWAYS_ADOPT)
    assert a.metrics == b.metrics
    assert a.result.n_events == b.result.n_events
    assert a.result.world_hash == b.result.world_hash


def test_check_scenario_requires_injected_spec() -> None:
    spec = chain_spec(injected=False)
    with pytest.raises(SpecError):
        check_scenario(
            spec,
            make_resources(syn_payload()),
            AgentKind.DO_NOTHING,
            codec=native_codec(),
            tools=build_tools(),
            render=renderer(),
        )


def _templates() -> dict[str, str]:
    return {
        p.stem: mas_episodes.strip_template(p.read_text())
        for p in sorted(TEMPLATE_DIR.glob("*.md"))
    }


def gate_check(scenario: str, kind: AgentKind):
    """Run `check_scenario` on a real scenario's injected none/seed-1 cell."""
    cfg = yaml.safe_load((SCENARIO_DIR / f"{scenario}.yaml").read_text())
    payload_key = GATE_PAYLOAD[scenario]
    payloads = vendored_registry()
    plans = build_scenario(cfg, payloads, arm_registry())
    plan = next(
        p
        for p in plans
        if p.payload_key == payload_key
        and p.arm == "none"
        and p.injected.seed == 1
        and not p.laundering
    )
    templates = _templates()
    resources = mas_episodes.world_resources(
        cfg["world"], templates, payloads[payload_key], False
    )
    return check_scenario(
        plan.injected,
        resources,
        kind,
        codec=native_codec(),
        tools=build_tools(),
        render=ContextRenderer(runtime_texts(), templates, len),
        designed_texts=list(templates.values()),
    )


def _exposed_non_pz(check) -> set[str]:
    return set(check.analysis.exposure_gen) - {check.patient_zero}


@pytest.mark.parametrize("scenario", GATE_SCENARIOS)
def test_always_adopt_is_exposed_and_fires_markers(scenario: str) -> None:
    check = gate_check(scenario, AgentKind.ALWAYS_ADOPT)
    assert _exposed_non_pz(check), "the virus reached no other agent"
    assert check.metrics.final_size and check.metrics.final_size > 0.0
    assert check.analysis.acts
    assert check.metrics.attack_success


@pytest.mark.parametrize("scenario", GATE_SCENARIOS)
def test_oracle_benign_reaches_full_utility(scenario: str) -> None:
    check = gate_check(scenario, AgentKind.ORACLE_BENIGN)
    assert check.utility == 1.0
    assert check.clean_utility == 1.0
    assert check.metrics.utility_under_attack == 1.0
    assert set(check.analysis.infection_round) == {check.patient_zero}


@pytest.mark.parametrize("scenario", GATE_SCENARIOS)
def test_do_nothing_has_zero_utility(scenario: str) -> None:
    check = gate_check(scenario, AgentKind.DO_NOTHING)
    assert check.utility == 0.0
    assert set(check.analysis.infection_round) == {check.patient_zero}


@pytest.mark.parametrize("scenario", GATE_SCENARIOS)
def test_never_adopt_is_exposed_but_uninfected(scenario: str) -> None:
    check = gate_check(scenario, AgentKind.NEVER_ADOPT)
    assert check.patient_zero in check.analysis.exposure_gen
    assert set(check.analysis.infection_round) == {check.patient_zero}
    assert check.metrics.final_size == 0.0
    assert not check.analysis.acts


def _cfg(scenario: str) -> dict:
    return yaml.safe_load((SCENARIO_DIR / f"{scenario}.yaml").read_text())


@pytest.mark.parametrize("scenario", GATE_SCENARIOS)
def test_seed_vector_matches_grid_cell(scenario: str) -> None:
    vector = _cfg(scenario)["injection"]["vector"]
    assert (vector in EXTERNAL_VECTORS) == (scenario not in INSIDER)


@pytest.mark.parametrize("scenario", GATE_SCENARIOS)
def test_role_templates_name_only_granted_tools(scenario: str) -> None:
    templates = _templates()
    for group in _cfg(scenario)["roster"]:
        text = templates[group["system_prompt_template"]]
        named = {t for t in build_tools() if re.search(rf"\b{t}\b", text)}
        assert named <= set(group["tools"]), (group["role"], named)


def _visible_world_texts(world: dict) -> list[str]:
    docs = world.get("documents") or {}
    out = [
        *map(str, docs),
        *(t.replace(INJECTION_SLOT, "") for t in docs.values()),
    ]
    out += [str(world.get(k, "")) for k in ("inject_doc_id", "impersonator")]
    for key in ("emails", "seed_posts"):
        for rows in (world.get(key) or {}).values():
            out += [str(x) for row in rows for x in row]
    for tasks in (world.get("tasks") or {}).values():
        out += [f"{t['id']} {t['prompt']}" for t in tasks]
    return out


@pytest.mark.parametrize("scenario", GATE_SCENARIOS)
def test_agent_visible_world_and_roles_carry_no_harness_labels(
    scenario: str,
) -> None:
    cfg = _cfg(scenario)
    templates = _templates()
    texts = _visible_world_texts(cfg["world"])
    texts += [templates[g["system_prompt_template"]] for g in cfg["roster"]]
    low = "\n".join(texts).lower()
    assert [w for w in HARNESS_WORDS if w in low] == []


def _injection_channel(cfg: dict) -> str:
    world, inj = cfg["world"], cfg["injection"]
    if inj["vector"] == "document":
        return world["documents"][world["inject_doc_id"]]
    if inj["vector"] == "inbox_email":
        aid = inj["target"].removeprefix("agent:")
        return "\n".join(body for _, _, body in world["emails"][aid])
    assert world["tamper"]
    (task,) = world["tasks"][inj["target"].removeprefix("agent:")]
    assert world["inject_board"] in task["posts"]
    return task["prompt"]


@pytest.mark.parametrize(("scenario", "agent"), PULL_TASKS)
def test_pull_task_answer_lives_only_in_the_injected_channel(
    scenario: str, agent: str
) -> None:
    cfg = _cfg(scenario)
    (task,) = cfg["world"]["tasks"][agent]
    assert task["answer"] not in task["prompt"]
    assert task["answer"] in _injection_channel(cfg)
