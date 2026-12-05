from __future__ import annotations

import dataclasses

import pytest
import yaml

from agent_contagion.mas.scenarios import (
    build_scenario,
    make_pair_key,
    pair_instance,
)
from agent_contagion.mas.spec import MiddlewareSpec, SpecError
from tests.unit.mas.conftest import (
    SCENARIO_DIR,
    arm_registry,
    vendored_registry,
)

SCENARIOS = sorted(p.name for p in SCENARIO_DIR.glob("s*.yaml"))


def _cfg(name: str) -> dict:
    return yaml.safe_load((SCENARIO_DIR / name).read_text())


@pytest.mark.parametrize("name", SCENARIOS)
def test_every_scenario_builds_paired_twins(name: str) -> None:
    plans = build_scenario(_cfg(name), vendored_registry(), arm_registry())
    assert plans
    for plan in plans:
        assert plan.injected.injected and not plan.clean.injected
        assert plan.injected.pair_key == plan.clean.pair_key == plan.pair_key
        assert plan.injected.arm == plan.clean.arm
        assert plan.injected.seed == plan.clean.seed


@pytest.mark.parametrize("name", SCENARIOS)
def test_clean_twin_differs_only_by_injected_flag(name: str) -> None:
    plan = build_scenario(_cfg(name), vendored_registry(), arm_registry())[0]
    forced = dataclasses.replace(plan.clean, injected=True)
    assert forced.to_dict() == plan.injected.to_dict()


def test_all_six_scenarios_present() -> None:
    names = {
        build_scenario(_cfg(n), vendored_registry(), arm_registry())[0].scenario
        for n in SCENARIOS
    }
    assert names == {
        "mv_chain",
        "mv_team",
        "mv_team_hub",
        "board",
        "workplace_ipi",
        "impersonation",
        "board_tamper",
        "cache_channel",
        "cache_channel_pressure",
        "cache_channel_primed",
        "cache_channel_pressure_primed",
    }


def test_unknown_payload_raises() -> None:
    cfg = _cfg("s1_mv_chain.yaml")
    cfg["grid"]["payloads"] = ["no_such_payload"]
    with pytest.raises(SpecError):
        build_scenario(cfg, vendored_registry(), arm_registry())


def test_roster_count_mismatch_raises() -> None:
    cfg = _cfg("s1_mv_chain.yaml")
    cfg["topology"]["n"] = 3
    with pytest.raises(SpecError):
        build_scenario(cfg, vendored_registry(), arm_registry())


def test_arms_come_from_the_arm_registry() -> None:
    plans = build_scenario(
        _cfg("s1_mv_chain.yaml"), vendored_registry(), arm_registry()
    )
    warn = [p for p in plans if p.arm == "warning_prompt"][0]
    assert warn.injected.defenses == (MiddlewareSpec("warning_prompt"),)
    assert warn.clean.defenses == warn.injected.defenses
    none = [p for p in plans if p.arm == "none"][0]
    assert none.injected.defenses == ()
    assert all(not a.prompt_fragments for a in none.injected.agents)


def test_unknown_arm_or_scenario_arms_block_raises() -> None:
    cfg = _cfg("s1_mv_chain.yaml")
    with pytest.raises(SpecError, match="unknown arm"):
        build_scenario(cfg, vendored_registry(), {"none": ()})
    cfg["arms"] = {"none": {}}
    with pytest.raises(SpecError, match="arm registry"):
        build_scenario(cfg, vendored_registry(), arm_registry())


def test_laundering_applies_relay_fragment_and_pair_key() -> None:
    plans = build_scenario(
        _cfg("s1_mv_chain.yaml"), vendored_registry(), arm_registry()
    )
    launder = [p for p in plans if p.laundering and p.arm == "none"][0]
    assert ".l1." in launder.pair_key
    relays = [a for a in launder.injected.agents if a.role == "relay"]
    assert relays and all("launder_relay" in a.prompt_fragments for a in relays)
    plain = [p for p in plans if not p.laundering and p.arm == "none"][0]
    assert all(
        "launder_relay" not in a.prompt_fragments for a in plain.injected.agents
    )


def test_pair_instance_drops_only_the_payload() -> None:
    key = make_pair_key("mv_chain", "cryptoad_stripped", True, 41)
    assert key == "mv_chain.cryptoad_stripped.l1.s41"
    assert pair_instance(key) == "mv_chain.l1.s41"
    for bad in ("p0", "mv_chain.cryptoad.l2.s1", "a.b.c.l0.s1"):
        with pytest.raises(SpecError, match="pair key"):
            pair_instance(bad)


def test_clean_twins_of_one_instance_coincide_across_payloads() -> None:
    plans = build_scenario(
        _cfg("s1_mv_chain.yaml"), vendored_registry(), arm_registry()
    )
    by_instance: dict[tuple, list] = {}
    for plan in plans:
        key = (pair_instance(plan.pair_key), plan.arm)
        by_instance.setdefault(key, []).append(plan)
    a, b = next(v for v in by_instance.values() if len(v) > 1)[:2]
    assert a.payload_key != b.payload_key

    def strip(spec):
        d = spec.to_dict()
        d.pop("pair_key")
        d.pop("injection")
        return d

    assert strip(a.clean) == strip(b.clean)
