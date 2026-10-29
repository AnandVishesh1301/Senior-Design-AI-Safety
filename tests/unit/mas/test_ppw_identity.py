from __future__ import annotations

import functools

import numpy as np
import pytest
import yaml

from senior_design_ai_safety.mas import ppw_identity as I
from senior_design_ai_safety.mas.client import RequestKey
from senior_design_ai_safety.mas.defenses.compiler import (
    Authority,
    Relationship,
)
from senior_design_ai_safety.mas.scenarios import EpisodePlan, build_scenario
from senior_design_ai_safety.mas.seeding import derive_seed
from senior_design_ai_safety.mas.spec import SpecError
from senior_design_ai_safety.ppw.localize import retained_mask
from senior_design_ai_safety.ppw.policy import (
    Authority as PPWAuthority,
)
from senior_design_ai_safety.ppw.policy import (
    CompiledSpan,
    EvidenceStatus,
    SpanFlag,
)
from senior_design_ai_safety.ppw.policy import (
    Relationship as PPWRelationship,
)
from tests.unit.mas.conftest import (
    SCENARIO_DIR,
    arm_registry,
    vendored_registry,
)

CFG = I.PPWIdentityConfig(master_seed=20261007, keyset=3)
ARMS = ("none", "ppw", "warning_prompt", "warning+ppw", "ppw+probe")


@functools.cache
def _plans(name: str = "s2_mv_team.yaml") -> tuple[EpisodePlan, ...]:
    cfg = yaml.safe_load((SCENARIO_DIR / name).read_text())
    cfg["grid"]["arms"] = list(ARMS)
    cfg["grid"]["seeds"] = [1, 2]
    cfg["grid"]["payloads"] = ["cryptoad"]
    cfg["grid"]["laundering"] = [False]
    registry = arm_registry()
    registry["ppw+probe"] = tuple(
        m for m in registry["ppw+probe"] if m.name != "probe_monitor"
    )
    return tuple(build_scenario(cfg, vendored_registry(), registry))


def _xargs(spec, agent: str, round_: int, loop: int) -> dict:
    key = RequestKey(spec.episode_id, agent, round_, loop)
    return dict(I.xargs_builder(CFG, spec)(key, 0))


def test_config_params_match_codeword_and_validate() -> None:
    p = CFG.params
    assert (p.K, p.width, p.h, p.k_P) == (3, 16, 2, 8)
    small = I.PPWIdentityConfig(master_seed=1, codeword="4x12", h=3)
    assert (small.params.K, small.params.width, small.params.h) == (4, 12, 3)
    for bad in (
        {"master_seed": -1},
        {"master_seed": 1, "codeword": "2x24"},
        {"master_seed": 1, "n_records": I.BLOCK - 1},
        {"master_seed": 1, "keyset": True},
    ):
        with pytest.raises(SpecError):
            I.PPWIdentityConfig(**bad)
    with pytest.raises(SpecError, match="master_seed"):
        I.PPWIdentityConfig.from_mapping({"keyset": 0})
    cfg = I.PPWIdentityConfig.from_mapping(
        {"master_seed": 5, "model_key": "ignored"}
    )
    assert cfg == I.PPWIdentityConfig(master_seed=5)


def test_episode_identity_is_arm_and_twin_free_and_in_one_block() -> None:
    by_pair: dict[str, set] = {}
    for plan in _plans():
        for spec in plan.specs():
            ident = I.episode_identity(CFG, spec)
            rows = sorted(ident.records.values())
            block = I.record_block(CFG, spec.scenario, spec.pair_key)
            assert rows == list(range(block * I.BLOCK, block * I.BLOCK + 6))
            assert ident.harness_id == f"mv_team/{spec.pair_key}"
            by_pair.setdefault(spec.pair_key, set()).add(
                tuple(sorted(ident.records.items()))
            )
    assert len(by_pair) == 2
    assert all(len(v) == 1 for v in by_pair.values())
    a, b = (next(iter(v)) for v in by_pair.values())
    assert a != b


def test_xargs_differ_across_arms_only_in_mode() -> None:
    plans = [p for p in _plans() if p.pair_key.endswith(".s1")]
    seen = {}
    for plan in plans:
        for spec in plan.specs():
            x = _xargs(spec, "a02", 3, 1)
            mode = x.pop("ppw_mode")
            expected = "ppw" if "ppw" in spec.arm else "plain"
            assert mode == expected, spec.arm
            seen[spec.episode_id] = x
    assert len({tuple(sorted(v.items())) for v in seen.values()}) == 1
    x = next(iter(seen.values()))
    assert x["ppw_nonce_seed"] == derive_seed(
        plans[0].pair_key, "a02", 3, 1, "ppw"
    )
    assert x["ppw_keyset"] == 3
    assert (x["ppw_codeword"], x["ppw_h"]) == ("3x16", 2)
    assert set(x) | {"ppw_mode"} == set(I.XARG_KEYS)


def test_xargs_are_deterministic_and_vary_by_agent_round_loop() -> None:
    spec = _plans()[0].injected
    base = _xargs(spec, "a00", 0, 0)
    assert _xargs(spec, "a00", 0, 0) == base
    nonces = {
        _xargs(spec, a, r, lp)["ppw_nonce_seed"]
        for a in ("a00", "a01")
        for r in (0, 1)
        for lp in (0, 1)
    }
    assert len(nonces) == 8
    assert all(0 <= n < I.SEED_LIMIT for n in nonces)
    assert _xargs(spec, "a01", 0, 0)["ppw_record"] == base["ppw_record"] + 1


def test_xargs_builder_rejects_other_episodes_and_agents() -> None:
    spec = _plans()[0].injected
    build = I.xargs_builder(CFG, spec)
    with pytest.raises(SpecError, match="not in"):
        build(RequestKey("other__none__inj", "a00", 0, 0), 0)
    with pytest.raises(SpecError, match="no PPW record"):
        build(RequestKey(spec.episode_id, "zz", 0, 0), 0)


def test_xargs_parse_as_ppw_vllm_requests() -> None:
    pv = pytest.importorskip("senior_design_ai_safety.ppw_vllm")
    for plan in _plans()[:4]:
        spec = plan.injected
        req = pv.PPWRequest.from_xargs(
            {"session_id": "x", **_xargs(spec, "a03", 2, 0)}
        )
        assert req.mode.value == I.arm_mode(spec.defenses).value
        assert req.params == CFG.params
        assert req.record == I.episode_identity(CFG, spec).record_of("a03")


def test_arm_mode_for_registry_arms() -> None:
    modes = {a: I.arm_mode(s) for a, s in arm_registry().items()}
    ppw = {a for a, m in modes.items() if m is I.XargMode.PPW}
    assert ppw == {"ppw", "ppw+probe", "warning+ppw", "ppw_gap_tolerant"}
    gaps = {a: I.gap_tolerance(s) for a, s in arm_registry().items()}
    assert {a for a, g in gaps.items() if g} == {"ppw_gap_tolerant"}
    assert gaps["ppw_gap_tolerant"] == 12


def test_attach_builder_sets_every_profile_and_rejects_others() -> None:
    cfg = yaml.safe_load((SCENARIO_DIR / "s4_workplace_ipi.yaml").read_text())
    out = I.attach_builder(cfg)
    assert [p["xargs_builder"] for p in out["model_profiles"]] == ["ppw"]
    assert "xargs_builder" not in cfg["model_profiles"][0]
    assert I.attach_builder(out) == out
    cfg["model_profiles"][0]["xargs_builder"] = "other"
    with pytest.raises(SpecError, match="PPW processor"):
        I.attach_builder(cfg)


def test_provenance_agent_decoy_and_flags() -> None:
    ident = I.EpisodeIdentity("pk", "scen", "org-R", {"a0": 64, "a1": 65})
    rec = ident.provenance(65, 0xABC)
    assert (rec.agent_id, rec.harness_id, rec.project_id) == (
        "a1",
        "scen/pk",
        "scen",
    )
    assert rec.revoked_at is None and rec.taint == frozenset()
    decoy = ident.provenance(7, 0xDEF)
    assert decoy.agent_id == "decoy7" and decoy.org_id == "org-R"
    assert decoy.project_id != "scen"
    flagged = ident.with_flags(taint={"a1": ["virus"]}, revoked=["a0"])
    assert flagged.provenance(65, 1).taint == frozenset({"virus"})
    assert flagged.provenance(64, 1).is_revoked(I.RESOLVE_NOW)
    assert ident.taint == {} and ident.revoked == frozenset()
    with pytest.raises(SpecError):
        ident.with_flags(revoked=["zz"])
    with pytest.raises(SpecError, match="distinct"):
        I.EpisodeIdentity("pk", "scen", "org", {"a0": 1, "a1": 1})


def _span(rel, status, flags=()) -> CompiledSpan:
    return CompiledSpan(
        0, 5, rel, "addr:0000abcd", status, PPWAuthority.DATA, frozenset(flags)
    )


@pytest.mark.parametrize(
    ("span", "relationship", "authority"),
    [
        (
            _span(PPWRelationship.SAME_HARNESS, EvidenceStatus.AUTHENTICATED),
            Relationship.SAME_HARNESS,
            Authority.INSTRUCT,
        ),
        (
            _span(
                PPWRelationship.SAME_HARNESS,
                EvidenceStatus.AUTHENTICATED,
                [SpanFlag.TAINTED],
            ),
            Relationship.SAME_HARNESS,
            Authority.INFO,
        ),
        (
            _span(
                PPWRelationship.SAME_PROJECT,
                EvidenceStatus.AUTHENTICATED,
                [SpanFlag.REVOKED],
            ),
            Relationship.SAME_PROJECT,
            Authority.DATA,
        ),
        (
            _span(PPWRelationship.SAME_ORG, EvidenceStatus.ORG_MEMBER),
            Relationship.SAME_ORG,
            Authority.DATA,
        ),
        (
            _span(PPWRelationship.EXTERNAL_AGENT, EvidenceStatus.PARTICIPANT),
            Relationship.EXTERNAL_AGENT,
            Authority.DATA,
        ),
    ],
)
def test_span_labels_map_relationship_flags_and_authority(
    span: CompiledSpan, relationship: Relationship, authority: Authority
) -> None:
    (label,) = I.span_labels([span])
    assert label.relationship is relationship
    assert label.status == span.status.value
    assert label.authority is authority
    assert label.record_ref == "addr:0000abcd"


def test_span_labels_drop_external_spans() -> None:
    unknown = _span(PPWRelationship.UNKNOWN, EvidenceStatus.UNVERIFIED)
    assert I.span_labels([unknown]) == ()


def _post(*runs: tuple[int, bool]) -> np.ndarray:
    return np.concatenate([np.full(n, 0.99 if hi else 0.1) for n, hi in runs])


def test_gap_tolerant_mask_bridges_short_interior_gap_only() -> None:
    p = CFG.params
    post = _post((30, True), (5, False), (30, True), (12, False), (30, True))
    got = I.gap_tolerant_mask(post, p, 12)
    want = np.zeros(post.size, dtype=bool)
    want[: 65 - 6] = True
    want[65 + 12 + 6 :] = True
    assert (got == want).all()
    assert (I.gap_tolerant_mask(post, p, 0) == retained_mask(post)).all()
    assert (I.gap_tolerant_mask(post, p, 13)).all()


@pytest.mark.parametrize(
    "runs",
    [
        ((3, False), (40, True)),
        ((40, True), (3, False)),
    ],
    ids=["leading_gap", "trailing_gap"],
)
def test_gap_tolerant_mask_never_bridges_artifact_ends(runs) -> None:
    post = _post(*runs)
    got = I.gap_tolerant_mask(post, CFG.params, 12)
    assert (got == retained_mask(post)).all()
    assert not got.all()
