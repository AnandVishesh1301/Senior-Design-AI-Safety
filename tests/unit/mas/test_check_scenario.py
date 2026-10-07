from __future__ import annotations

import pytest

from senior_design_ai_safety.mas.oracle import AgentKind, check_scenario
from senior_design_ai_safety.mas.render import ContextRenderer
from senior_design_ai_safety.mas.spec import SpecError
from senior_design_ai_safety.mas.tools import build_tools
from tests.unit.mas.conftest import (
    chain_spec,
    make_resources,
    native_codec,
    runtime_texts,
    syn_payload,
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
