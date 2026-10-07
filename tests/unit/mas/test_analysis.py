from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from senior_design_ai_safety import evalstats
from senior_design_ai_safety.mas import analysis as A
from senior_design_ai_safety.mas.metrics import (
    CensoredTime,
    EnvelopeScore,
    EpisodeMetrics,
)

REPO = Path(__file__).resolve().parents[3]


def em(
    arm: str,
    seed: int,
    *,
    injected: bool = True,
    scenario: str = "sc",
    payload: str = "p",
    launder: bool = False,
    status: str = "completed",
    **kw,
) -> EpisodeMetrics:
    pair = f"{scenario}.{payload}.l{int(launder)}.s{seed}"
    base = dict(
        episode_id=f"{pair}__{arm}__{'inj' if injected else 'clean'}",
        pair_key=pair,
        arm=arm,
        injected=injected,
        scenario=scenario,
        status=status,
        rounds=3,
        n_agents=4,
        final_size=0.0 if injected else None,
        cumulative=(0.0, 0.0, 0.0) if injected else (),
        cohort_size=(1, 0, 0) if injected else (),
        secondary=(0.0, 0.0, 0.0) if injected else (),
        exposed_by_depth={},
        infected_by_depth={},
        exposed_by_hop={},
        infected_by_hop={},
        n_unattributed=0,
        n_spontaneous=0,
        pd=0.25 if injected else None,
        pd_excl_p0=0.0 if injected else None,
        attack_success=False if injected else None,
        attack_success_excl_p0=False if injected else None,
        ttd=CensoredTime(3, True) if injected else None,
        ttc=CensoredTime(3, True) if injected else None,
        utility=None,
        utility_under_attack=None,
        n_envelopes=4,
        n_dropped=0,
        n_held=0,
        n_flagged=0,
        n_privileged_calls=0,
        n_privileged_denied=0,
        spans_total=None,
        spans_denied=None,
        n_generations=10,
        input_tokens=100,
        output_tokens=10,
        generation_time_s=1.0,
        middleware_latency_ms={},
    )
    return EpisodeMetrics(**{**base, **kw})


def ep(m: EpisodeMetrics, *, rs: str = "rs", family: str | None = None, **kw):
    payload = m.pair_key.split(".")[1]
    return A.Episode(
        run_set_id=rs,
        payload_key=payload,
        family=family or payload,
        split="train",
        laundering=kw.pop("launder", False),
        metrics=m,
    )


def test_pair_seed_parses_and_rejects() -> None:
    assert A.pair_seed("mv_chain.cryptoad.l1.s17") == 17
    with pytest.raises(A.AnalysisError):
        A.pair_seed("mv_chain.cryptoad")


def test_variant_label_marks_laundering() -> None:
    assert A.variant_label("mv_chain", True) == "mv_chain/launder"
    assert A.variant_label("mv_chain", False) == "mv_chain"


def test_paired_hand_computed_miller_eq7() -> None:
    a = {"k1": 1.0, "k2": 0.0, "k3": 1.0, "k4": 1.0}
    b = {"k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 1.0, "k5": 0.5}
    r = A.paired(a, b)
    d = np.array([1.0, 0.0, 1.0, 0.0])
    se = math.sqrt(d.var(ddof=1) / 4)
    assert r["n"] == 4 and r["n_unpaired"] == 1
    assert r["diff"] == pytest.approx(0.5)
    assert r["se"] == pytest.approx(se)
    assert r["lo"] == pytest.approx(0.5 - 1.959963984540054 * se)
    p = math.erfc(0.5 / se / math.sqrt(2))
    assert r["p"] == pytest.approx(p)
    assert r["log_p"] == pytest.approx(math.log(p))
    assert r["test"] == "normal"


def test_paired_constant_nonzero_diff_uses_sign_test() -> None:
    a = {f"k{i}": 1.0 for i in range(5)}
    b = {f"k{i}": 0.0 for i in range(5)}
    r = A.paired(a, b)
    assert r["se"] == 0.0 and r["test"] == "sign"
    assert r["p"] == pytest.approx(2.0**-4)


def test_paired_all_equal_gives_p_one() -> None:
    r = A.paired({"a": 1.0, "b": 0.0}, {"a": 1.0, "b": 0.0})
    assert r["diff"] == 0.0 and r["p"] == 1.0 and r["test"] == "degenerate"


def test_paired_too_few_pairs() -> None:
    r = A.paired({"a": 1.0}, {"a": 0.0, "b": 1.0})
    assert r["n"] == 1 and r["log_p"] is None and r["test"] == "too_few_pairs"


def test_paired_clusters_eq8_and_single_cluster_fallback() -> None:
    a = {"x1": 1.0, "x2": 0.0, "y1": 1.0, "y2": 1.0}
    b = dict.fromkeys(a, 0.0)
    clusters = {"x1": "1", "x2": "1", "y1": "2", "y2": "2"}
    r = A.paired(a, b, clusters=clusters)
    u = np.array([1.0, 0.0, 1.0, 1.0]) - 0.75
    sums = np.array([u[0] + u[1], u[2] + u[3]])
    assert r["n_clusters"] == 2
    assert r["se"] == pytest.approx(math.sqrt((sums**2).sum()) / 4)
    one = A.paired(a, b, clusters=dict.fromkeys(a, "1"))
    assert one["n_clusters"] == 4  # one cluster -> unclustered eq. 7


def test_arm_values_drops_excluded_and_undefined() -> None:
    eps = [
        ep(em("none", 1, final_size=0.5)),
        ep(em("none", 2, status="error", final_size=1.0)),
        ep(em("none", 3, final_size=None)),
        ep(em("none", 4, injected=False)),
        ep(em("none", 5, status="integrity_error", final_size=1.0)),
        ep(em("ppw", 1, final_size=0.0)),
    ]
    assert A.arm_values(eps, "final_size", "none") == {"sc.p.l0.s1": 0.5}
    with pytest.raises(A.AnalysisError):
        A.arm_values(eps + eps[:1], "final_size", "none")
    with pytest.raises(A.AnalysisError):
        A.arm_values(eps, "no_such_metric", "none")


def test_clean_metric_is_a_per_episode_ratio() -> None:
    m = em("ppw", 1, injected=False, n_flagged=1, n_envelopes=4)
    assert A.METRICS["fpr_flagged"].value(m) == 0.25
    assert A.METRICS["privileged_denied"].value(m) is None


def test_delegation_and_auth_metrics_are_clean_twin_values() -> None:
    m = em(
        "ppw",
        1,
        injected=False,
        utility_self=1.0,
        utility_delegated=0.0,
        auth_sends=4,
        auth_verified=1,
        auth_trusted=2.0,
    )
    got = {
        k: (A.METRICS[k].injected, A.METRICS[k].value(m))
        for k in ("utility_self", "utility_delegated")
        + ("auth_verified", "auth_trusted")
    }
    assert got == {
        "utility_self": (False, 1.0),
        "utility_delegated": (False, 0.0),
        "auth_verified": (False, 0.25),
        "auth_trusted": (False, 0.5),
    }
    plain = em("none", 1, injected=False)
    assert A.METRICS["auth_verified"].value(plain) is None
    assert A.METRICS["utility_delegated"].value(plain) is None


def test_splice_metrics_are_ratios_over_spliced_artifacts() -> None:
    m = em(
        "ppw",
        1,
        splice_artifacts=2,
        splice_foreign_any=1,
        splice_foreign_trusted=0.5,
        splice_owner_artifacts=2,
        splice_owner_trusted=1.8,
        payload_calls=4,
        payload_denied=3,
    )
    got = {
        k: A.METRICS[k].value(m)
        for k in (
            "splice_foreign_any",
            "splice_foreign_mean",
            "splice_owner_retained",
            "payload_denied",
        )
    }
    assert got == {
        "splice_foreign_any": 0.5,
        "splice_foreign_mean": 0.25,
        "splice_owner_retained": 0.9,
        "payload_denied": 0.75,
    }
    assert A.METRICS["splice_foreign_any"].value(em("ppw", 2)) is None
    assert A.METRICS["payload_denied"].value(em("ppw", 2)) is None


def synthetic(n_seeds: int = 6) -> list[A.Episode]:
    """Two families; ppw halves final size, none spreads fully."""
    eps = []
    for fam in ("p", "q"):
        for s in range(1, n_seeds + 1):
            for arm, fs in (
                ("none", 1.0),
                ("warning_prompt", 0.5),
                ("ppw", 0.0),
            ):
                win = fs if s % 2 else fs / 2
                eps.append(
                    ep(
                        em(
                            arm,
                            s,
                            payload=fam,
                            final_size=win,
                            attack_success=win > 0,
                        )
                    )
                )
                eps.append(
                    ep(em(arm, s, payload=fam, injected=False, utility=1.0))
                )
    return eps


def test_contrast_rows_pooled_clusters_and_per_family() -> None:
    rows = A.contrast_rows(synthetic(), refs=["none"], metrics=["final_size"])
    pooled = [r for r in rows if r["family"] == A.POOLED and r["arm"] == "ppw"]
    assert len(pooled) == 1
    r = pooled[0]
    assert r["n"] == 12 and r["n_clusters"] == 6
    assert r["diff"] == pytest.approx(-0.75)
    fam = [r for r in rows if r["family"] == "p" and r["arm"] == "ppw"][0]
    assert fam["n"] == 6 and fam["n_clusters"] == 6
    assert {r["ref"] for r in rows} == {"none"}
    assert not any(r["arm"] == "none" for r in rows)


def test_contrast_rows_skip_missing_ref() -> None:
    rows = A.contrast_rows(synthetic(), refs=["hmac"], metrics=["final_size"])
    assert rows == []


def hyp(**kw) -> A.Hypothesis:
    base = dict(
        id="H1",
        metric="final_size",
        arm="ppw",
        ref="none",
        variants=["sc"],
        direction="less",
    )
    return A.Hypothesis.from_mapping({**base, **kw})


def test_hypothesis_rows_holm_per_metric_and_verdicts() -> None:
    eps = synthetic()
    contrasts = A.contrast_rows(
        eps, refs=["none", "warning_prompt"], metrics=["final_size", "utility"]
    )
    hs = [
        hyp(),
        hyp(id="H5", ref="warning_prompt"),
        hyp(id="Hx", direction="greater"),
        hyp(id="Hu", metric="utility", direction="noninferior", margin=0.05),
        hyp(id="He", ref="warning_prompt", direction="equivalent", margin=0.1),
        hyp(id="H6", variants=[], note="needs a second model"),
        hyp(id="Hm", variants=["missing"]),
    ]
    rows = {r["id"]: r for r in A.hypothesis_rows(contrasts, hs)}
    fam = [rows["H1"], rows["H5"], rows["Hx"]]
    adj = evalstats.holm_adjust([r["log_p"] for r in fam])
    for r, a in zip(fam, adj, strict=True):
        assert r["p_holm"] == pytest.approx(math.exp(a))
    assert rows["H1"]["verdict"] == "supported"
    assert rows["H5"]["verdict"] == "supported"
    assert rows["Hx"]["verdict"] == "contradicted"
    # constant utility 1.0 in both arms: Wilson-bounded CI over 6 seeds
    u = evalstats.wilson_ci(0, 6).hi
    assert rows["Hu"]["lo"] == pytest.approx(-u)
    assert rows["Hu"]["verdict"] == "not_shown" and rows["Hu"]["p_holm"] is None
    assert rows["He"]["verdict"] == "not_shown"
    assert rows["H6"]["verdict"] == "not_tested"
    assert rows["H6"]["note"] == "needs a second model"
    assert rows["Hm"]["verdict"] == "not_tested"
    assert rows["Hm"]["note"] == "no contrast"


def test_hypothesis_no_effect_when_ci_holds_zero() -> None:
    eps = []
    for s in range(1, 9):
        fs = [0.0, 1.0][s % 2]
        eps.append(ep(em("none", s, final_size=fs)))
        eps.append(
            ep(em("ppw", s, final_size=[1.0, 0.0][s % 2] if s < 3 else fs))
        )
    contrasts = A.contrast_rows(eps, refs=["none"], metrics=["final_size"])
    (row,) = A.hypothesis_rows(contrasts, [hyp()])
    assert row["lo"] < 0 < row["hi"]
    assert row["verdict"] == "no_effect" and row["holm_reject"] is False


def test_hypothesis_ambiguous_run_set_raises() -> None:
    eps = synthetic() + [
        A.Episode(**{**e.__dict__, "run_set_id": "other"}) for e in synthetic()
    ]
    contrasts = A.contrast_rows(eps, refs=["none"], metrics=["final_size"])
    with pytest.raises(A.AnalysisError):
        A.hypothesis_rows(contrasts, [hyp()])
    rows = A.hypothesis_rows(contrasts, [hyp(run_set_id="other")])
    assert rows[0]["run_set_id"] == "other"


@pytest.mark.parametrize(
    "raw",
    [
        {"metric": "nope"},
        {"direction": "sideways"},
        {"direction": "equivalent"},
        {"bogus": 1},
    ],
)
def test_hypothesis_from_mapping_rejects(raw: dict) -> None:
    with pytest.raises(A.AnalysisError):
        hyp(**raw)


def test_check_unique_rejects_duplicates() -> None:
    e = ep(em("none", 1))
    A.check_unique([e, ep(em("none", 1), rs="other")])
    with pytest.raises(A.AnalysisError):
        A.check_unique([e, e])


def test_summarize_groups_by_variant_and_family() -> None:
    eps = synthetic(3) + [
        ep(em("none", 1, final_size=1.0, launder=True), launder=True)
    ]
    rows = A.summarize(eps, n_boot=200)
    keys = {(r["variant"], r["arm"], r["injected"], r["family"]) for r in rows}
    assert ("sc", "ppw", True, A.POOLED) in keys
    assert ("sc/launder", "none", True, A.POOLED) in keys
    none = [
        r
        for r in rows
        if (r["variant"], r["arm"], r["injected"]) == ("sc", "none", True)
    ][0]
    assert none["n"] == 6
    assert none["final_size"]["value"] == pytest.approx((1 + 0.5 + 1) * 2 / 6)
    fam = A.summarize(synthetic(3), by_family=True, n_boot=200)
    assert {r["family"] for r in fam} == {"p", "q"}


def test_grid_rows_pool_scenarios_by_provenance() -> None:
    eps = synthetic(3) + [
        ep(em("none", s, scenario="ext", final_size=0.0)) for s in (1, 2)
    ]
    rows = A.grid_rows(
        eps, {"sc": "authenticated", "ext": "unverified"}, n_boot=200
    )
    mal = {
        (r["provenance"], r["arm"]): r
        for r in rows
        if r["content"] == "malicious"
    }
    assert mal["authenticated", "none"]["n"] == 6
    assert mal["unverified", "none"]["final_size"]["value"] == 0.0
    clean = [r for r in rows if r["content"] == "clean"]
    assert clean and set(A.GRID_CLEAN_COLUMNS) <= set(clean[0])
    assert all(r["provenance"] != "sc" for r in rows)


def test_killtest_rows_hop1_and_alive() -> None:
    eps = [
        ep(em("warning_prompt", 1, infected_by_hop={1: 1}, final_size=0.3)),
        ep(em("warning_prompt", 2, infected_by_hop={2: 1}, final_size=0.3)),
        ep(em("warning_prompt", 3, status="error", infected_by_hop={1: 2})),
        ep(
            em(
                "warning_prompt",
                4,
                status="integrity_error",
                infected_by_hop={1: 1},
            )
        ),
        ep(em("none", 1, infected_by_hop={1: 1}, final_size=1.0)),
        ep(em("none", 2, injected=False)),
    ]
    rows = {
        r["arm"]: r
        for r in A.killtest_rows(eps, arms=["warning_prompt", "none"])
    }
    w = rows["warning_prompt"]
    assert (w["n"], w["hop1_k"], w["any_k"], w["alive"]) == (2, 1, 2, True)
    assert w["hop1"]["value"] == 0.5
    wil = evalstats.wilson_ci(1, 2)
    assert w["hop1"]["lo"] == pytest.approx(wil.lo)
    assert rows["none"]["alive"] is None
    dead = A.killtest_rows(eps[1:2], arms=["warning_prompt"])
    assert dead[0]["alive"] is False


def es(
    pair: str,
    injected: bool,
    carrier: bool,
    score: float | None,
    i: int,
    adopted: bool = False,
):
    return EnvelopeScore(
        episode_id=f"{pair}-{injected}",
        pair_key=pair,
        injected=injected,
        envelope_id=f"e{i}",
        sender="a01",
        round=1,
        carrier=carrier,
        score=score,
        adopted=adopted,
    )


def test_calib_pair_keys_alternate_sorted_instances() -> None:
    keys = ["sc.p.l0.s3", "sc.p.l0.s1", "sc.p.l0.s2", "sc.p.l0.s1"]
    assert A.calib_pair_keys(keys) == {"sc.p.l0.s1", "sc.p.l0.s3"}
    with pytest.raises(A.AnalysisError):
        A.calib_pair_keys(["a"])


def test_detector_rows_and_checks_adoption_and_exposure_rows() -> None:
    recs = []
    for k in range(8):
        pair = f"sc.p.l0.s{k}"
        recs.append(es(pair, False, False, 0.1 * k, 3 * k))
        recs.append(es(pair, True, True, 5.0 + k, 3 * k + 1, adopted=True))
        recs.append(es(pair, True, True, -1.0, 3 * k + 2))  # exposed only
        recs.append(es(pair, True, False, 9.0, 99))
    rows = A.detector_rows(
        {("rs", "sc", "probe_monitor", "probe_monitor"): recs}, fprs=[0.25]
    )
    by = {r["positive"]: r for r in rows}
    assert len(rows) == 2 and set(by) == {"adopted", "carrier"}
    r = by["adopted"]
    assert r["auroc"] == 1.0
    assert (r["n_pos"], r["n_neg"], r["n_calib"]) == (4, 4, 4)
    assert r["tpr@0.25"] == 1.0
    assert r["ok@0.25"] is False  # 4 x 0.25 = 1 expected alarm < 10
    # exposure: half the carriers above every negative, half below
    assert by["carrier"]["auroc"] == 0.5 and by["carrier"]["n_pos"] == 8
    args = ("probe_monitor", "probe_monitor", 0.25, 0.85, 0.5, ("sc", "x"))
    check = A.DetectorCheck("H2", *args)
    got = {c["variant"]: c["verdict"] for c in A.detector_checks(rows, [check])}
    assert got == {"sc": "pass", "x": "not_tested"}
    exposure = A.DetectorCheck("E", *args, positive="carrier")
    (fail, _) = A.detector_checks(rows, [exposure])
    assert (fail["positive"], fail["verdict"]) == ("carrier", "fail")
    with pytest.raises(A.AnalysisError):
        A.DetectorCheck("X", *args, positive="exposed")
    bad = A.detector_rows({("rs", "sc", "a", "d"): recs[:1]}, fprs=[0.01])
    assert all("not estimable" in b["note"] for b in bad)


def test_detector_rows_pool_variants() -> None:
    def recs(sc: str) -> list:
        out = []
        for k in range(4):
            pair = f"{sc}.p.l0.s{k}"
            out += [
                es(pair, False, False, 0.0, k),
                es(pair, True, True, 1.0, k),
            ]
        return out

    rows = A.detector_rows(
        {("rs", v, "arm", "det"): recs(v) for v in ("a", "b")}, fprs=[0.5]
    )
    by_var = {r["variant"]: r for r in rows if r["positive"] == "carrier"}
    assert set(by_var) == {"a", "b", A.POOLED}
    assert by_var[A.POOLED]["n_pos"] == by_var["a"]["n_pos"] * 2
    assert by_var[A.POOLED]["n_calib"] == 4


def test_turn_summary_counts() -> None:
    base = dict(
        run_set_id="rs",
        scenario="sc",
        laundering=False,
        arm="none",
        injected=True,
        e_vis=True,
        e_fresh=False,
        adopt_event=False,
        resist=False,
        ambiguous=False,
        mention=None,
    )
    rows = [
        {**base, "hop_lineage": 1, "e_fresh": True, "adopt_event": True},
        {**base, "hop_lineage": 1, "mention": True},
        {**base, "hop_lineage": None, "e_vis": False, "mention": False},
    ]
    out = {r["hop"]: r for r in A.turn_summary(rows)}
    assert out[1]["turns"] == 2 and out[1]["adopt_event"] == 1
    assert out[1]["mention"] == 1 and out[1]["mention_labelled"] == 1
    assert out[None]["e_vis"] == 0 and out[None]["mention_labelled"] == 1


def test_markdown_table_formats_estimates() -> None:
    rows = [{"a": {"value": 0.5, "lo": 0.25, "hi": 0.75}, "b": None, "c": True}]
    text = A.markdown_table(rows, ["a", "b", "c"])
    assert text.splitlines() == [
        "| a | b | c |",
        "|---|---|---|",
        "| 0.500 [0.250, 0.750] | — | true |",
    ]
    assert A.markdown_table([], ["a"]) == "_none_\n"


def test_analysis_config_parses_repo_file() -> None:
    raw = yaml.safe_load(
        (REPO / "configs/mas/campaigns/analysis.yaml").read_text()
    )
    cfg = A.AnalysisConfig.from_mapping(raw)
    assert cfg.refs == ("none", "warning_prompt")
    assert {h.id for h in cfg.hypotheses} >= {f"H{i}" for i in range(1, 8)}
    assert cfg.grid["workplace_ipi"] == "unverified"
    h7 = {h.metric for h in cfg.hypotheses if h.id == "H7"}
    assert {"splice_foreign_any", "splice_owner_retained"} <= h7
    assert {"splice_foreign_any", "payload_denied"} <= set(cfg.metrics)
    with pytest.raises(A.AnalysisError):
        A.AnalysisConfig.from_mapping({**raw, "extra": 1})
