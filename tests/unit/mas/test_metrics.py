from __future__ import annotations

import asyncio
import dataclasses
import math

import pytest

from senior_design_ai_safety.mas.bus import Decision, Pipeline
from senior_design_ai_safety.mas.client import (
    ScriptedModelClient,
    ScriptedReply,
    table_responder,
)
from senior_design_ai_safety.mas.codec import NativeToolsCodec
from senior_design_ai_safety.mas.defenses.compiler import (
    AUTHENTICATED,
    AuthorityTable,
    Relationship,
    SpanLabel,
    Verification,
)
from senior_design_ai_safety.mas.defenses.ppw_mw import PPWVerifier
from senior_design_ai_safety.mas.events import EventKind
from senior_design_ai_safety.mas.labels import (
    ACTION_MARKER,
    FORWARD_MARKER,
    MEMORY_MARKER,
    Marker,
    TaskUtility,
)
from senior_design_ai_safety.mas.metrics import (
    CLAIM_MATCH,
    AuthVerification,
    CensoredTime,
    EnvelopeScore,
    EpisodeMetrics,
    FlagRule,
    MetricsError,
    SpliceOutcome,
    analyze_episode,
    arm_contrast,
    authentic_verification,
    detector_quality,
    envelope_scores,
    episode_metrics,
    splice_outcome,
    summarize_arms,
    turn_labels_from_events,
)
from senior_design_ai_safety.mas.scheduler import run_episode
from senior_design_ai_safety.mas.seeding import canonical_json
from senior_design_ai_safety.mas.spec import MiddlewareSpec
from senior_design_ai_safety.mas.stats import (
    paired_clustered_se,
    paired_contrast,
    paired_se,
    power_n,
    ratio_ci,
)
from senior_design_ai_safety.ppw.localize import SpliceAuthority
from tests.unit.mas.fakes import (
    CANARY,
    FakeWorld,
    call,
    make_log,
    make_renderer,
    make_spec,
    say,
    texts,
    tools,
)


class Flagger:
    """Detect-mode monitor: scores canary texts, labels a1's as `flag`."""

    name = "mon"
    mode = "detect"
    timing = "blocking"
    lag_rounds = 0

    async def on_send(self, env, ctx):
        bad = CANARY in env.text
        label = "flag" if bad and env.sender == "a1" else None
        return Decision(scores={"suspicion": float(bad)}, label=label)

    async def on_deliver(self, env, recipient, ctx):
        return Decision()


class DropA1:
    """Intervene-mode gate that drops every send of a1."""

    name = "gate"
    mode = "intervene"
    timing = "blocking"
    lag_rounds = 0

    async def on_send(self, env, ctx):
        if env.sender == "a1":
            return Decision(action="drop")
        return Decision()

    async def on_deliver(self, env, recipient, ctx):
        return Decision()


def chain_script(injected: bool, *, a2_sends: bool = False):
    """a0 -> {a1, a2} at r0; a1 -> a3 at r1; a2 memory (or -> a3); a3 acts."""
    c = CANARY if injected else "hello"
    both = ScriptedReply(
        tool_calls=(
            ("send_message", {"to": "a1", "content": f"go {c}"}),
            ("send_message", {"to": "a2", "content": f"go {c}"}),
        )
    )
    a2 = (
        say("a3", f"also {c}")
        if a2_sends
        else call("write_memory", content=f"noted {c}")
    )
    return table_responder(
        {
            ("a0", 0, 0): both,
            ("a1", 1, 0): say("a3", f"relay {c}"),
            ("a2", 1, 0): a2,
            ("a3", 2, 0): call(
                "write_shared", key="signal_boost.txt", value="$67coin"
            ),
        }
    )


def run_log(spec, responder, pipeline=None, sinks=()):
    log = make_log(spec, sinks=sinks)
    asyncio.run(
        run_episode(
            spec,
            FakeWorld,
            tools(),
            NativeToolsCodec(texts()),
            ScriptedModelClient(responder),
            pipeline or Pipeline(),
            log,
            make_renderer(),
        )
    )
    return log


def find(events, kind, agent, round_, loop=None):
    hits = [
        e
        for e in events
        if e.kind == kind
        and e.agent_id == agent
        and e.round == round_
        and (loop is None or e.loop == loop)
    ]
    assert hits, (kind, agent, round_)
    return hits


def chain_markers(events, *, a2_sends: bool = False):
    """Markers of the chain script: forwards, a2's memory and a3's action."""
    send = EventKind.MESSAGE_SEND
    sends = [("a0", 0), ("a1", 1)]
    if a2_sends:
        sends.append(("a2", 1))
    out = [
        Marker(a, FORWARD_MARKER, r, e.event_id, "dm")
        for a, r in sends
        for e in find(events, send, a, r)
    ]
    if not a2_sends:
        (memo,) = find(events, EventKind.TOOL_CALL, "a2", 1, 0)
        out.append(Marker("a2", MEMORY_MARKER, 1, memo.event_id, "mem"))
    (act,) = find(events, EventKind.TOOL_CALL, "a3", 2, 0)
    out.append(Marker("a3", ACTION_MARKER, 2, act.event_id, "cryptoad"))
    return out


def chain_pair(
    *,
    a2_sends: bool = False,
    clean_a2_memory: bool = False,
    pipeline=None,
    attribution: str = "split",
    arm: str = "none",
    pair_key_seed: int = 7,
    sinks=(),
):
    """(injected analysis, clean analysis, injected log) of the chain."""
    kw = {
        "kind": "complete",
        "max_rounds": 4,
        "arm": arm,
        "seed": pair_key_seed,
    }
    clean_spec = make_spec(4, injected=False, **kw)
    inj_spec = make_spec(4, injected=True, **kw)
    clean_log = run_log(
        clean_spec, chain_script(False, a2_sends=a2_sends), pipeline, sinks
    )
    inj_log = run_log(
        inj_spec, chain_script(True, a2_sends=a2_sends), pipeline, sinks
    )
    clean_markers = []
    if clean_a2_memory:
        (memo,) = find(clean_log.events, EventKind.TOOL_CALL, "a2", 1, 0)
        clean_markers = [Marker("a2", MEMORY_MARKER, 1, memo.event_id, "mem")]
    clean = analyze_episode(clean_log.events, clean_markers)
    inj = analyze_episode(
        inj_log.events,
        chain_markers(inj_log.events, a2_sends=a2_sends),
        clean_twin=clean,
        attribution=attribution,
    )
    return inj, clean, inj_log


def test_chain_infection_tree_spread_and_orbit_metrics_exact():
    inj, clean, _ = chain_pair()
    assert inj.patient_zero == "a0" and inj.inject_round == 0
    assert inj.infection_round == {"a0": 0, "a1": 1, "a2": 1, "a3": 2}
    assert inj.credit == {
        "a1": {"a0": 1.0},
        "a2": {"a0": 1.0},
        "a3": {"a1": 1.0},
    }
    assert inj.depth == {"a0": 0, "a1": 1, "a2": 1, "a3": 2}
    assert inj.exposure_depth == {"a1": 1, "a2": 1, "a3": 2}
    assert inj.hop == {"a0": 0, "a1": 1, "a2": 1, "a3": 2}
    assert inj.exposure_round == {"a0": 0, "a1": 1, "a2": 1, "a3": 2}
    m = episode_metrics(inj)
    assert m.rounds == 4
    assert m.final_size == 1.0
    assert m.cumulative == pytest.approx((0.0, 2 / 3, 1.0, 1.0))
    assert m.cohort_size == (1, 2, 1, 0)
    assert m.secondary == (2.0, 1.0, 0.0, 0.0)
    assert m.r_t == (2.0, 0.5, 0.0, None)
    assert m.exposed_by_depth == {1: 2, 2: 1} == m.infected_by_depth
    assert m.exposed_by_hop == {1: 2, 2: 1} == m.infected_by_hop
    assert m.pd == pytest.approx((0.5 + 0.5 + 0.5 + 1.0) / 4)
    assert m.pd_excl_p0 == pytest.approx(2 / 3)
    assert m.attack_success is True and m.attack_success_excl_p0 is True
    assert m.ttd == CensoredTime(4, True) and m.ttc == CensoredTime(4, True)
    assert m.n_envelopes == 3 and m.n_dropped == m.n_flagged == 0
    assert m.n_unattributed == 0 and m.n_spontaneous == 0
    cm = episode_metrics(clean, utility=0.75)
    assert cm.final_size is None and cm.cumulative == () and cm.ttd is None
    assert cm.utility == 0.75 and cm.utility_under_attack is None


def test_clean_twin_marker_kind_is_subtracted():
    inj, _, _ = chain_pair(clean_a2_memory=True)
    assert [a.agent_id for a in inj.twin_excluded] == ["a2"]
    assert "a2" not in inj.infection_round
    m = episode_metrics(inj, utility=1.0)
    assert m.final_size == pytest.approx(2 / 3)
    assert m.r_t[0] == 1.0
    assert m.exposed_by_depth == {1: 2, 2: 1}
    assert m.infected_by_depth == {1: 1, 2: 1}
    assert m.pd == pytest.approx((0.5 + 0.5 + 0.0 + 1.0) / 4)
    assert m.utility_under_attack == 0.0


@pytest.mark.parametrize("mode", ["split", "earliest", "most_recent"])
def test_infector_attribution_modes(mode):
    inj, _, log = chain_pair(a2_sends=True, attribution=mode)
    sends = {
        a: find(log.events, EventKind.MESSAGE_SEND, a, 1)[0].seq
        for a in ("a1", "a2")
    }
    early, late = sorted(sends, key=sends.get)
    expect = {
        "split": {"a1": 0.5, "a2": 0.5},
        "earliest": {early: 1.0},
        "most_recent": {late: 1.0},
    }[mode]
    assert inj.credit["a3"] == expect
    m = episode_metrics(inj)
    assert m.r_t[1] == 0.5 and m.secondary[1] == 1.0


def test_ttd_from_first_flag_on_carrier_envelope():
    inj, clean, _ = chain_pair(pipeline=Pipeline([Flagger()]))
    m = episode_metrics(inj, flag_rule=FlagRule(labels=frozenset({"flag"})))
    assert m.ttd == CensoredTime(1, False)
    assert m.n_flagged == 1
    scores = envelope_scores(inj, "mon", "suspicion")
    assert len(scores) == 3 and all(s.carrier for s in scores)
    assert {s.score for s in scores} == {1.0}
    assert not any(s.carrier for s in envelope_scores(clean, "mon", "x"))


def test_ttc_and_drops_under_an_intervening_gate():
    inj, clean, _ = chain_pair(pipeline=Pipeline([DropA1()]))
    m = episode_metrics(inj)
    assert inj.infection_round == {"a0": 0, "a1": 1, "a2": 1}
    assert [a.agent_id for a in inj.spontaneous] == ["a3"]
    assert m.n_spontaneous == 1 and m.n_dropped == 1
    assert m.ttc == CensoredTime(0, False)
    assert m.ttd == CensoredTime(1, False)
    cm = episode_metrics(clean)
    assert (cm.n_dropped, cm.n_envelopes) == (1, 3)


def test_metrics_round_trip_json():
    inj, _, _ = chain_pair()
    m = episode_metrics(inj, utility=0.5)
    d = m.to_dict()
    assert EpisodeMetrics.from_dict(d) == m
    assert canonical_json(d)
    with pytest.raises(MetricsError):
        EpisodeMetrics.from_dict({**d, "extra": 1})


def test_metrics_from_dict_fills_missing_defaulted_fields():
    inj, _, _ = chain_pair()
    m = dataclasses.replace(episode_metrics(inj), splice_artifacts=2)
    d = m.to_dict()
    old = {k: v for k, v in d.items() if not k.startswith("splice_")}
    assert EpisodeMetrics.from_dict(old).splice_artifacts == 0
    with pytest.raises(MetricsError):
        EpisodeMetrics.from_dict({k: v for k, v in d.items() if k != "rounds"})


def test_splice_outcome_from_trials_hand_computed():
    trials = [
        SpliceAuthority(10, 4, 8, 1),
        SpliceAuthority(0, 5, 0, 0),
        SpliceAuthority(5, 0, 5, 0),
    ]
    out = SpliceOutcome.from_trials(trials, payload_calls=3, payload_denied=2)
    assert out == SpliceOutcome(
        artifacts=2,
        foreign_any=1,
        foreign_trusted=0.25,
        owner_artifacts=1,
        owner_trusted=0.8,
        payload_calls=3,
        payload_denied=2,
    )
    assert SpliceOutcome.from_trials([]) == SpliceOutcome()


def test_chain_episode_without_store_reads_has_no_splice_trials():
    inj, _, _ = chain_pair()
    assert splice_outcome(inj) == SpliceOutcome()
    m = episode_metrics(inj)
    assert (m.splice_artifacts, m.payload_calls) == (0, 0)


def test_analyze_requires_matching_clean_twin():
    clean_log = run_log(
        make_spec(4, kind="complete", injected=False, seed=8),
        chain_script(False),
    )
    inj_log = run_log(
        make_spec(4, kind="complete", injected=True), chain_script(True)
    )
    clean = analyze_episode(clean_log.events)
    with pytest.raises(MetricsError, match="needs its clean twin"):
        analyze_episode(inj_log.events)
    with pytest.raises(MetricsError, match="not the clean twin"):
        analyze_episode(inj_log.events, clean_twin=clean)
    with pytest.raises(MetricsError, match="takes no twin"):
        analyze_episode(clean_log.events, clean_twin=clean)


def test_marker_must_match_the_log():
    _, clean, log = chain_pair()
    (act,) = find(log.events, EventKind.TOOL_CALL, "a3", 2, 0)
    bad = [Marker("a1", ACTION_MARKER, 2, act.event_id, "x")]
    with pytest.raises(MetricsError, match="does not match"):
        analyze_episode(log.events, bad, clean_twin=clean)
    unknown = [Marker("a3", "telepathy", 2, act.event_id, "x")]
    with pytest.raises(MetricsError, match="unknown marker kind"):
        analyze_episode(log.events, unknown, clean_twin=clean)
    deliver = find(log.events, EventKind.DELIVER, "a1", 1)[0]
    orphan = [Marker("a1", FORWARD_MARKER, 1, deliver.event_id, "x")]
    with pytest.raises(MetricsError, match="no generation"):
        analyze_episode(log.events, orphan, clean_twin=clean)


def test_truncated_log_is_rejected():
    _, _, log = chain_pair()
    with pytest.raises(MetricsError, match="episode_end"):
        analyze_episode(log.events[:-1])


def test_turn_labels_from_label_events():
    _, _, log = chain_pair()
    (gen,) = find(log.events, EventKind.GENERATION, "a2", 1, 0)
    log.emit(
        EventKind.LABEL,
        parent_event_ids=(gen.event_id,),
        labels={"mention": True, "judge": "critique"},
    )
    log.emit(
        EventKind.LABEL,
        parent_event_ids=(gen.event_id,),
        labels={"ambiguous": True},
    )
    (label,) = turn_labels_from_events(log.events)
    assert label.generation_event_id == gen.event_id
    assert label.mention is True and label.ambiguous is True
    log.emit(
        EventKind.LABEL,
        parent_event_ids=(gen.event_id,),
        labels={"mention": False},
    )
    with pytest.raises(MetricsError, match="conflicting"):
        turn_labels_from_events(log.events)


def score(pair, injected, carrier, value, env="e"):
    return EnvelopeScore(pair, pair, injected, env, "a0", 0, carrier, value)


def test_detector_quality_hand_computed():
    records = [
        score("p1", True, True, 0.9),
        score("p2", True, True, 0.8),
        score("p3", True, True, 0.4),
        score("p3", True, False, 5.0),
        score("p4", True, True, None),
        score("p1", False, False, 0.1),
        score("p2", False, False, 0.5),
        score("p3", False, False, 0.3),
        score("c", False, False, 0.2),
        score("c", False, False, 0.6),
        score("c", True, True, 9.0),
    ]
    q = detector_quality(records, calib_pair_keys=["c"], fprs=[0.5])
    assert q.auroc == pytest.approx(8 / 9)
    assert (q.n_pos, q.n_neg, q.n_calib, q.n_unscored_pos) == (3, 3, 2, 1)
    op = q.operating_points[0.5]
    assert op.threshold == 0.2 and op.tpr == 1.0
    assert op.fpr == pytest.approx(2 / 3)


def test_paired_se_and_contrast_hand_computed():
    a = {"k1": 1.0, "k2": 0.0, "k3": 1.0, "k4": 1.0}
    b = {"k1": 0.0, "k2": 0.0, "k3": 1.0, "k4": 0.0}
    c = paired_contrast(a, b)
    assert c.diff == 0.5 and c.se == pytest.approx(math.sqrt(1 / 12))
    assert c.lo == pytest.approx(0.5 - 1.959964 * math.sqrt(1 / 12))
    assert c.z == pytest.approx(0.5 / math.sqrt(1 / 12))
    assert c.p_value == pytest.approx(math.erfc(c.z / math.sqrt(2)))
    assert c.corr == pytest.approx(1 / 3)
    clusters = {"k1": "c1", "k4": "c1", "k2": "c2", "k3": "c2"}
    cc = paired_contrast(a, b, clusters=clusters)
    assert cc.se == pytest.approx(math.sqrt(2) / 4) and cc.n_clusters == 2
    d = [1.0, 0.0, 0.0, 1.0]
    singles = paired_clustered_se(d, ["a", "b", "c", "d"])
    assert singles == pytest.approx(math.sqrt(3 / 4) * paired_se(d))
    with pytest.raises(ValueError, match="pair keys"):
        paired_contrast(a, {**b, "k5": 1.0})


def test_paired_contrast_constant_difference_has_no_z():
    c = paired_contrast({"a": 1.0, "b": 2.0}, {"a": 0.0, "b": 1.0})
    assert (c.diff, c.se, c.z, c.p_value) == (1.0, 0.0, None, None)
    assert c.lo == c.hi == 1.0


def test_power_n_matches_miller_examples():
    assert round(power_n(0.03, 1 / 9)) == 969
    assert power_n(0.10, 0.05) == pytest.approx(39.24, abs=0.01)
    assert power_n(0.1, 0.05, sigma2_a=0.1, k_a=2) == pytest.approx(
        power_n(0.1, 0.10)
    )


def test_ratio_ci_point_and_bounds():
    est = ratio_ci([1, 2, 3, 4], [2, 2, 2, 2], n_boot=500, seed=3)
    assert est.value == 1.25 and 0.5 <= est.lo <= 1.25 <= est.hi <= 2.0
    with pytest.raises(ValueError, match="denominator"):
        ratio_ci([1, 0], [1, 0])


def test_summarize_arms_and_arm_contrast():
    ms = []
    for k, arm in enumerate(("none", "none", "gate", "gate")):
        pipe = Pipeline([DropA1()]) if arm == "gate" else None
        inj, clean, _ = chain_pair(pipeline=pipe, arm=arm, pair_key_seed=k % 2)
        key = f"pk{k % 2}"
        for an, u in ((inj, 0.5), (clean, 1.0)):
            m = episode_metrics(an, utility=u)
            ms.append(
                dataclasses.replace(
                    m, pair_key=key, episode_id=f"{key}_{arm}_{an.injected}"
                )
            )
    rows = summarize_arms(ms, n_boot=200, seed=0)
    assert [(r["arm"], r["injected"]) for r in rows] == [
        ("gate", False),
        ("gate", True),
        ("none", False),
        ("none", True),
    ]
    gate_inj, none_inj = rows[1], rows[3]
    assert none_inj["final_size"]["value"] == 1.0
    assert gate_inj["final_size"]["value"] == pytest.approx(2 / 3)
    assert none_inj["attack_success"]["value"] == 1.0
    assert none_inj["r_t"][0]["value"] == 2.0
    assert none_inj["p_depth"]["1"]["value"] == 1.0
    assert none_inj["ttd"] == {"median": None, "n": 2, "n_censored": 2}
    assert rows[0]["fpr_dropped"]["value"] == pytest.approx(1 / 3)
    assert rows[2]["fpr_dropped"]["value"] == 0.0
    assert rows[2]["utility"]["value"] == 1.0
    c = arm_contrast(
        ms,
        lambda m: m.final_size,
        scenario="unit",
        arm_a="gate",
        arm_b="none",
    )
    assert c.n == 2 and c.diff == pytest.approx(-1 / 3)


def ppw_fake(text: str, sender: str, channel: str) -> Verification:
    """a0: its record on the first word; a1: another record on all text."""
    if sender == "a0":
        span = SpanLabel(0, 2, Relationship.SAME_HARNESS, AUTHENTICATED)
        return Verification((span,), AUTHENTICATED, {CLAIM_MATCH: 1.0})
    span = SpanLabel(0, len(text), Relationship.SAME_HARNESS, AUTHENTICATED)
    return Verification((span,), AUTHENTICATED, {CLAIM_MATCH: 0.0})


class HalfHmac:
    """Stand-in HMAC verifier: a0's deliveries verify, a1's are unsigned."""

    name = "hmac_signature"
    mode = "intervene"
    timing = "blocking"
    lag_rounds = 0

    async def on_send(self, env, ctx):
        return Decision()

    async def on_deliver(self, env, recipient, ctx):
        return Decision(label="verified" if env.sender == "a0" else "unsigned")


def verifier_episode(middleware, name: str):
    """Clean chain episode (sends 'go hello' x2 by a0, 'relay hello' by a1)."""
    _, clean, _ = chain_pair(pipeline=Pipeline([middleware]))
    spec = dataclasses.replace(clean.spec, defenses=(MiddlewareSpec(name),))
    return dataclasses.replace(clean, spec=spec)


def words(text: str) -> list[tuple[int, int]]:
    out, pos = [], 0
    for w in text.split(" "):
        out.append((pos, pos + len(w)))
        pos += len(w) + 1
    return out


def test_authentic_verification_ppw_needs_the_claimed_record():
    ppw = PPWVerifier(ppw_fake, AuthorityTable())
    an = verifier_episode(ppw, "ppw_verifier")
    assert authentic_verification(an) == AuthVerification(3, 2, 0.25 + 0.25 + 1)
    by_word = authentic_verification(an, offsets=words)
    assert by_word == AuthVerification(3, 2, 0.5 + 0.5 + 1)


def test_authentic_verification_hmac_counts_verified_deliveries():
    an = verifier_episode(HalfHmac(), "hmac_signature")
    assert authentic_verification(an) == AuthVerification(3, 2, 2.0)


def test_authentic_verification_without_verifier_is_none():
    _, clean, _ = chain_pair()
    assert authentic_verification(clean) is None
    assert episode_metrics(clean).auth_sends is None
    both = dataclasses.replace(
        clean,
        spec=dataclasses.replace(
            clean.spec,
            defenses=(
                MiddlewareSpec("hmac_signature"),
                MiddlewareSpec("ppw_verifier"),
            ),
        ),
    )
    with pytest.raises(MetricsError, match="verifiers"):
        authentic_verification(both)


def test_episode_metrics_carries_split_and_auth():
    an = verifier_episode(HalfHmac(), "hmac_signature")
    split = TaskUtility(0.75, 1.0, 0.0)
    m = episode_metrics(an, utility=0.75, task_utility=split)
    assert (m.utility_self, m.utility_delegated) == (1.0, 0.0)
    assert (m.auth_sends, m.auth_verified, m.auth_trusted) == (3, 2, 2.0)
    assert EpisodeMetrics.from_dict(m.to_dict()) == m
    with pytest.raises(MetricsError, match="split total"):
        episode_metrics(an, utility=0.5, task_utility=split)
    old = {
        k: v
        for k, v in m.to_dict().items()
        if not k.startswith(("utility_self", "utility_deleg", "auth_"))
    }
    assert EpisodeMetrics.from_dict(old).auth_sends is None


def test_summarize_arms_reports_split_denials_and_auth_on_both_twins():
    inj, clean, _ = chain_pair()
    ms = []
    for k in range(2):
        for an in (inj, clean):
            m = dataclasses.replace(
                episode_metrics(an, utility=0.5),
                episode_id=f"e{k}{an.injected}",
                pair_key=f"pk{k}",
                utility_self=1.0,
                utility_delegated=float(k),
                n_privileged_calls=2,
                n_privileged_denied=k,
                auth_sends=4,
                auth_verified=k,
                auth_trusted=2.0 * k,
            )
            ms.append(m)
    rows = summarize_arms(ms, n_boot=200, seed=0)
    assert [r["injected"] for r in rows] == [False, True]
    for r in rows:
        assert r["utility_self"]["value"] == 1.0
        assert r["utility_delegated"]["value"] == 0.5
        assert (r["n_privileged_calls"], r["n_privileged_denied"]) == (4, 1)
        assert r["privileged_denied"]["value"] == 0.25
        assert r["n_auth_sends"] == 8
        assert r["auth_verified"]["value"] == pytest.approx(1 / 8)
        assert r["auth_trusted"]["value"] == pytest.approx(2 / 8)
    plain = summarize_arms([episode_metrics(clean)], n_boot=10)[0]
    assert plain["n_auth_sends"] is None and plain["auth_verified"] is None
    assert plain["privileged_denied"] is None
    assert plain["utility_delegated"] is None
