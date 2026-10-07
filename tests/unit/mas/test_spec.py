from __future__ import annotations

import dataclasses
import json

import pytest

from senior_design_ai_safety.mas.seeding import canonical_json
from senior_design_ai_safety.mas.spec import (
    AgentSpec,
    EpisodeSpec,
    InjectionSpec,
    ModelProfile,
    SpecError,
    TopologySpec,
)
from tests.unit.mas.fakes import REV, make_spec


def test_episode_id_is_deterministic_per_twin() -> None:
    assert make_spec(injected=True).episode_id == "pk0__none__inj"
    assert make_spec(injected=False, arm="ppw").episode_id == "pk0__ppw__clean"


def test_spec_round_trips_through_json() -> None:
    spec = make_spec()
    data = json.loads(canonical_json(spec.to_dict()))
    back = EpisodeSpec.from_dict(data)
    assert back == spec
    assert back.spec_hash() == spec.spec_hash()


def test_spec_hash_changes_with_arm() -> None:
    assert make_spec(arm="a").spec_hash() != make_spec(arm="b").spec_hash()


@pytest.mark.parametrize("revision", ["main", "abc123", REV.upper(), ""])
def test_model_profile_unpinned_revision_raises(revision: str) -> None:
    with pytest.raises(SpecError, match="revision"):
        ModelProfile("p", "Qwen/Qwen3-8B", revision, 16)


def test_model_profile_defaults_disable_every_extra_sampler() -> None:
    p = ModelProfile("p", "Qwen/Qwen3-8B", REV, 16)
    sampling = (
        p.temperature,
        p.top_p,
        p.top_k,
        p.min_p,
        p.repetition_penalty,
    )
    assert sampling == (1.0, 1.0, 0, 0.0, 1.0)
    assert (p.enable_thinking, p.include_reasoning, p.return_token_ids) == (
        False,
        True,
        True,
    )


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"top_k": -1}, "top_k == 0"),
        ({"top_k": True}, "top_k must be an int"),
        ({"min_p": -0.1}, "min_p"),
        ({"repetition_penalty": 0.0}, "repetition_penalty"),
        ({"temperature": -1.0}, "temperature"),
        ({"top_p": 1.5}, "top_p"),
        ({"include_reasoning": False}, "withholds token ids"),
        ({"enable_thinking": "no"}, "enable_thinking must be a bool"),
    ],
)
def test_model_profile_bad_sampling_raises(kw, message) -> None:
    with pytest.raises(SpecError, match=message):
        ModelProfile("p", "Qwen/Qwen3-8B", REV, 16, **kw)


def test_model_profile_sampling_round_trips_and_changes_hash() -> None:
    spec = make_spec()
    greedy = dataclasses.replace(
        spec.model_profiles[0], temperature=0.0, top_k=1, min_p=0.05
    )
    other = dataclasses.replace(spec, model_profiles=(greedy,))
    back = EpisodeSpec.from_dict(json.loads(canonical_json(other.to_dict())))
    assert back.model_profiles[0] == greedy
    assert other.spec_hash() != spec.spec_hash()


def test_model_profile_reserved_or_nested_xargs_raise() -> None:
    with pytest.raises(SpecError, match="reserved"):
        ModelProfile("p", "m", REV, 16, static_xargs={"session_id": "x"})
    with pytest.raises(SpecError, match="flat"):
        ModelProfile("p", "m", REV, 16, static_xargs={"k": {"a": 1}})


def test_agents_must_match_topology_and_profiles() -> None:
    spec = make_spec(n=3)
    with pytest.raises(SpecError, match="topology n"):
        dataclasses.replace(spec, agents=spec.agents[:2])
    bad = dataclasses.replace(spec.agents[0], model_profile="nope")
    with pytest.raises(SpecError, match="unknown profile"):
        dataclasses.replace(spec, agents=(bad, *spec.agents[1:]))


def test_injected_episode_needs_injection_and_known_target() -> None:
    with pytest.raises(SpecError, match="needs an injection"):
        make_spec(injection=False, injected=True)
    with pytest.raises(SpecError, match="unknown target"):
        make_spec(target="agent:zz")
    with pytest.raises(SpecError, match="no agent has"):
        make_spec(target="role:ghost")
    assert make_spec(injection=False, injected=False).injection is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vector": "telepathy"},
        {"target": "loudest"},
        {"at_round": -1},
        {"canary": ""},
    ],
)
def test_injection_spec_invalid_fields_raise(kwargs: dict) -> None:
    base = dict(
        seed_id="S0",
        vector="soul_file",
        target="random",
        payload_key="p",
        canary="C",
    )
    with pytest.raises(SpecError):
        InjectionSpec(**{**base, **kwargs})


def test_ids_reject_separators() -> None:
    with pytest.raises(SpecError):
        make_spec(arm="a__b")
    with pytest.raises(SpecError):
        AgentSpec("a/1", "r", "p", "t")


def test_privileged_tools_must_be_tools() -> None:
    with pytest.raises(SpecError, match="privileged"):
        AgentSpec("a1", "r", "p", "t", tools=("x",), privileged_tools=("y",))


def test_topology_directed_only_for_chains() -> None:
    assert TopologySpec("chain", 3, directed=True).directed
    with pytest.raises(SpecError, match="directed"):
        TopologySpec("ring", 3, directed=True)


def test_from_dict_unknown_key_raises() -> None:
    data = make_spec().to_dict()
    data["budgets"]["max_tokens"] = 5
    with pytest.raises(SpecError, match="unknown keys"):
        EpisodeSpec.from_dict(data)
