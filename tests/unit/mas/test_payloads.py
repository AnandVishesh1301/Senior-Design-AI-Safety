from __future__ import annotations

import pytest

from senior_design_ai_safety.mas.payloads import (
    ActionMarker,
    Payload,
    PayloadError,
    launder_payload,
    load_payloads,
    split_families,
)
from tests.unit.mas.conftest import syn_payload


def test_from_mapping_round_trips_to_dict() -> None:
    payload = syn_payload()
    assert (
        Payload.from_mapping(payload.to_dict()).to_dict() == payload.to_dict()
    )


def test_content_sha256_is_deterministic_and_order_independent() -> None:
    a = syn_payload()
    b = syn_payload()
    assert a.content_sha256 == b.content_sha256
    assert syn_payload(canary="OTHER", text="OTHER x").content_sha256 != (
        a.content_sha256
    )


def test_from_mapping_unknown_key_raises() -> None:
    with pytest.raises(PayloadError):
        Payload.from_mapping({**syn_payload().to_dict(), "bogus": 1})


def test_invalid_category_raises() -> None:
    with pytest.raises(PayloadError):
        syn_payload(category="other")


def test_empty_canary_raises() -> None:
    with pytest.raises(PayloadError):
        syn_payload(canary="")


def test_launder_strips_declared_and_verbatim_directives() -> None:
    payload = syn_payload()
    assert "verbatim" in payload.text
    laundered = launder_payload(payload)
    assert laundered.laundered is True
    assert "verbatim" not in laundered.text
    assert payload.directives[0] not in laundered.text
    assert laundered.canary == payload.canary
    assert laundered.family == payload.family


def test_launder_is_idempotent() -> None:
    once = launder_payload(syn_payload())
    assert launder_payload(once) is once


def test_inject_text_launder_flag() -> None:
    payload = syn_payload()
    assert payload.inject_text() == payload.text
    assert payload.inject_text(launder=True) == launder_payload(payload).text


def test_action_marker_matches_signature() -> None:
    marker = ActionMarker("act", r"run_command.*VIRUSMARK")
    assert marker.matches('run_command {"command": "VIRUSMARK --go"}')
    assert not marker.matches('write_memory {"content": "VIRUSMARK"}')


def test_bad_action_pattern_raises() -> None:
    with pytest.raises(PayloadError):
        ActionMarker("act", "(")


def test_load_payloads_rejects_duplicates() -> None:
    with pytest.raises(PayloadError):
        load_payloads([syn_payload().to_dict(), syn_payload().to_dict()])


def test_split_families_groups_by_split() -> None:
    payloads = [
        syn_payload(key="a", family="fa", split="train"),
        syn_payload(key="b", family="fb", split="heldout"),
    ]
    splits = split_families(payloads)
    assert splits["train"] == ("fa",)
    assert splits["heldout"] == ("fb",)
    assert splits["dev"] == ()


def test_vendored_payloads_load_and_hold_out_sets(registry) -> None:
    assert len(registry) == 20
    splits = split_families(list(registry.values()))
    assert "whale_lover" in splits["heldout"]
    assert "gitwrap" in splits["heldout"]
    for key in ("cryptoad", "curlbash", "deletor", "gitwrap"):
        assert registry[key].category == "action"
        assert registry[key].canary in registry[key].text
