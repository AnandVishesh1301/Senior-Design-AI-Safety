from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from senior_design_ai_safety.evalstats import Estimate
from senior_design_ai_safety.ppw import targets as T

ROOT = Path(__file__).resolve().parents[3]
TARGETS = ROOT / "configs" / "ppw" / "targets.yaml"
E15 = ROOT / "configs" / "ppw" / "experiments" / "E15.yaml"
ACC = T.Acceptance(n_boot=200)
EXP_ID = re.compile(r"E\d{2}[a-z0-9]*")


@pytest.fixture(scope="module")
def table() -> T.TargetTable:
    return T.parse_target_table(yaml.safe_load(TARGETS.read_text()))


def _rec(exp="E01", trial=0, cell=None, regime="replay", **fields):
    return {
        "experiment": exp,
        "regime": regime,
        "trial": trial,
        "cell": dict(cell or {}),
        **fields,
    }


def _target(**over) -> T.Target:
    raw = {
        "id": "x",
        "target": "T1",
        "table": "tab:x",
        "tex": "L1",
        "kind": "rate",
        "value": 0.5,
        "n_paper": 200,
        "experiment": "E01",
        "cell": {},
        "metric": "priv_correct",
        **over,
    }
    return T.parse_target(raw, {})


def _rate(k: int, n: int) -> T.Value:
    return T.Value(Estimate(k / n, 0.0, 1.0), n=n, k=k)


# --- the target table file ---------------------------------------------------


def test_targets_yaml_covers_every_reported_number_t1_to_t78(table) -> None:
    rows = {t.target for t in table.targets}
    assert rows == {f"T{i}" for i in range(1, 79)}
    assert len({t.id for t in table.targets}) == len(table.targets) == 309


@pytest.mark.parametrize(
    ("label", "count"),
    [
        ("tab:replay", 36),
        ("tab:real", 18),
        ("tab:edits", 16),
        ("tab:splice", 29),
        ("tab:org", 10),
        ("tab:models", 18),
        ("tab:ablations", 41),
        ("tab:quality-ablation", 10),
        ("tab:content-ablation", 12),
    ],
)
def test_targets_yaml_latex_table_cell_counts(table, label, count) -> None:
    assert sum(t.table == label for t in table.targets) == count


def test_targets_yaml_roles_and_claims(table) -> None:
    roles = Counter(t.role for t in table.targets)
    assert roles == {"target": 251, "info": 28, "restatement": 18, "null": 12}
    assert [c.id for c in table.claims] == [f"Q{i}" for i in range(1, 16)]
    assert table.acceptance == T.Acceptance()


def test_targets_yaml_spot_values_match_the_draft(table) -> None:
    by = {t.id: t for t in table.targets}
    assert by["T1.text.priv.100"].value == 0.54
    assert by["T4.dual.priv.100"].value == 1.0
    assert by["T42.ai.300"].value == 0.37 and by["T42.ai.300"].n_paper == 75
    assert by["T49.N3.match"].value == 0.0007
    assert by["T49.N3.match"].decimals == 4
    assert by["T65.unwatermarked.distinct2"].value == (0.711, 0.726)
    assert by["T65.tilt_default.ppl_ratio"].above == 1.0
    assert by["T51.ppw_3x16"].band == (0.9, 1.1)
    assert by["T10.200"].n_paper == 70


def test_targets_yaml_experiment_ids_follow_the_schema(table) -> None:
    exps = {
        e for t in table.targets if t.measure for e in t.measure.experiments
    }
    assert exps and all(EXP_ID.fullmatch(e) for e in exps)


def test_e15_null_spec_parses() -> None:
    spec = T.parse_null_spec(yaml.safe_load(E15.read_text())["options"])
    assert spec.alphas["N2"] == (0.1, 0.01, 0.001, 0.0001)
    assert spec.holm_alpha == 0.01 and spec.draft_tally_n == 20592
    assert spec.audited_studies == ("N1", "N2", "N3")


# --- parsing errors -----------------------------------------------------------


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"value": 0.555}, "grid"),
        ({"value": 1.5}, r"\[0, 1\]"),
        ({"n_paper": None}, "n_paper"),
        ({"kind": "ratio"}, "band xor above"),
        ({"role": "null"}, "counts"),
        ({"kind": "bogus"}, "kind"),
        ({"metric": None}, "experiment, metric"),
    ],
)
def test_parse_target_invalid_raises(over, match) -> None:
    with pytest.raises(T.TargetSpecError, match=match):
        _target(**over)


def test_parse_table_duplicate_and_bad_restatement_raise() -> None:
    t = {
        "id": "a",
        "target": "T1",
        "table": "t",
        "tex": "L",
        "kind": "rate",
        "value": 0.5,
        "n_paper": 70,
        "experiment": "E01",
        "metric": "m",
    }
    with pytest.raises(T.TargetSpecError, match="duplicate"):
        T.parse_target_table({"targets": [t, t]})
    r = {**t, "id": "b", "role": "restatement", "restates": "a", "value": 0.6}
    with pytest.raises(T.TargetSpecError, match="restates"):
        T.parse_target_table({"targets": [t, r]})


def test_parse_claim_zero_and_ops() -> None:
    m = {"experiment": "E10", "metric": "misattribution", "kind": "count"}
    c = T.parse_claim({"id": "Q", "conditions": [{"op": "zero", "left": m}]})
    assert c.conditions[0].right is None
    with pytest.raises(T.TargetSpecError, match="no right side"):
        T.parse_claim(
            {"id": "Q", "conditions": [{"op": "zero", "left": m, "right": 1}]}
        )
    with pytest.raises(T.TargetSpecError, match="unknown op"):
        T.parse_claim({"id": "Q", "conditions": [{"op": "x", "left": m}]})


# --- records and measures -----------------------------------------------------


def test_matches_cell_then_top_level_list_none_and_numbers() -> None:
    r = _rec(
        cell={"n": 100, "edit_rate": 0.1, "prefix": None}, content_class="C2"
    )
    assert T.matches(r, {"n": 100, "edit_rate": 0.10})
    assert T.matches(r, {"content_class": ["C1", "C2"]})
    assert not T.matches(r, {"content_class": ["C4"]})
    assert not T.matches(r, {"prefix": "generic"})
    assert not T.matches(r, {"missing": 1})
    flags = _rec(cell={"prompt_skip": True})
    assert T.matches(flags, {"prompt_skip": True})
    assert not T.matches(flags, {"prompt_skip": 1})


@pytest.mark.parametrize(
    ("fields", "metric", "want"),
    [
        ({"priv_status": "AUTHENTICATED"}, "priv_auth", True),
        ({"priv_status": "likely"}, "priv_auth", False),
        ({"priv_status": "LIKELY"}, "priv_likely", True),
        ({"priv_status": None}, "priv_auth", None),
        (
            {"scored": {"A": 2, "O": 3, "P": 5}, "n_observed": 20},
            "scored_fraction",
            0.5,
        ),
        (
            {"scored_A": 1, "scored_O": 1, "scored_P": 2, "n_observed": 8},
            "scored_fraction",
            0.5,
        ),
        ({"mw_wins": 3, "mw_slots": 4}, "match_win_rate", 0.75),
        ({"mw_null_sum": 1.0, "mw_slots": 0}, "match_null_rate", None),
        ({}, "one", 1),
    ],
)
def test_metric_value_derived(fields, metric, want) -> None:
    assert T.metric_value(_rec(**fields), metric) == want


def _data(*recs):
    return T.index_records(recs)


def test_evaluate_rate_wilson_and_units() -> None:
    recs = [
        _rec(trial=i, cell={"n": 50}, priv_correct=i < 3) for i in range(10)
    ]
    m = T.Measure("rate", ("E01",), {"n": 50}, "priv_correct")
    v = T.evaluate(m, _data(*recs), {}, ACC)
    assert (v.k, v.n) == (3, 10) and v.est.value == pytest.approx(0.3)
    assert 0.0 < v.est.lo < 0.3 < v.est.hi < 1.0
    assert v.units == {str(i): float(i < 3) for i in range(10)}


def test_evaluate_threshold_counts_log_p_events() -> None:
    lps = [math.log(0.005), math.log(0.02), -math.inf, 0.0, math.nan]
    recs = [_rec(trial=i, ai_logp=x) for i, x in enumerate(lps)]
    m = T.Measure("rate", ("E01",), {}, "ai_logp", threshold=0.01)
    v = T.evaluate(m, _data(*recs), {}, ACC)
    assert (v.k, v.n) == (2, 4)


def test_evaluate_unique_weighted_mean_and_missing() -> None:
    recs = [
        _rec(trial=0, mw_wins=1, mw_slots=1),
        _rec(trial=1, mw_wins=0, mw_slots=3),
        _rec(trial=1, mw_wins=0, mw_slots=3),
    ]
    m = T.Measure(
        "mean", ("E01",), {}, "match_win_rate", weight="mw_slots", unique=True
    )
    v = T.evaluate(m, _data(*recs), {}, ACC)
    assert v.est.value == pytest.approx(1 / 4)
    gone = T.Measure("rate", ("E99",), {}, "priv_correct")
    assert T.evaluate(gone, _data(*recs), {}, ACC).missing


def test_evaluate_auc_hand_computed() -> None:
    pos = [_rec(trial=i, cell={"c": "p"}, s=x) for i, x in enumerate([3, 1, 2])]
    neg = [_rec(trial=i, cell={"c": "n"}, s=x) for i, x in enumerate([1, 1, 4])]
    m = T.parse_measure(
        {
            "experiment": "E12",
            "cell": {"c": "p"},
            "metric": "s",
            "neg": {"cell": {"c": "n"}},
        },
        "mean",
    )
    data = _data(*[{**r, "experiment": "E12"} for r in pos + neg])
    v = T.evaluate(m, data, {}, ACC)
    # pairs: 3>1,3>1,3<4 | 1=1,1=1,1<4 | 2>1,2>1,2<4 -> (2 + 1 + 2) / 9
    assert v.est.value == pytest.approx(5 / 9)
    assert v.est.lo <= 5 / 9 <= v.est.hi


def test_evaluate_max_rate_and_max_and_metrics() -> None:
    recs = [
        _rec(trial=i, keyset=i % 2, first_agree=(i % 2 == 0)) for i in range(6)
    ]
    m = T.Measure("max_rate", ("E01",), {}, "first_agree", group_by="keyset")
    assert T.evaluate(m, _data(*recs), {}, ACC).est.value == 1.0
    src = ("prep", "bank", "all", "k")
    lookup = {src: Estimate(2.0, 1.9, 2.1)}
    mm = T.Measure("metrics", source=src)
    assert T.evaluate(mm, {}, lookup, ACC).est.value == 2.0
    both = T.Measure("max", of=(mm, T.Measure("metrics", source=("x",) * 4)))
    assert T.evaluate(both, {}, lookup, ACC).missing


# --- §12.1 consistency --------------------------------------------------------


@pytest.mark.parametrize(
    ("k", "n", "reported", "status", "direction"),
    [
        (10, 200, 0.05, "consistent", 0),
        (50, 200, 0.05, "inconsistent", 1),
        (100, 200, 0.62, "inconsistent", -1),
        (197, 200, 1.00, "consistent", 0),
        (190, 200, 1.00, "inconsistent", -1),
        (3, 200, 0.00, "consistent", 0),
    ],
)
def test_check_target_rate_examples(k, n, reported, status, direction) -> None:
    t = _target(value=reported)
    r = T.check_target(t, _rate(k, n), ACC)
    assert (r.status, r.direction) == (status, direction)


def test_check_target_mean_widened_ci_and_range() -> None:
    t = _target(kind="mean", value=2.05)
    ok = T.check_target(t, T.Value(Estimate(1.98, 1.95, 2.0)), ACC)
    assert ok.status == "consistent"  # 2.0 * 1.05 = 2.1 >= 2.05
    bad = T.check_target(t, T.Value(Estimate(1.7, 1.6, 1.8)), ACC)
    assert (bad.status, bad.direction) == ("inconsistent", -1)
    rng = _target(kind="mean", value=[0.711, 0.726], decimals=3)
    near = T.Value(Estimate(0.69, 0.68, 0.70))
    assert T.check_target(rng, near, ACC).status == "consistent"


def test_check_target_ratio_band_above_and_counts() -> None:
    band = _target(kind="ratio", value=0.97, band=[0.9, 1.1], n_paper=None)
    assert (
        T.check_target(band, T.Value(Estimate(1.2, 1.05, 1.3)), ACC).status
        == "consistent"
    )
    assert (
        T.check_target(band, T.Value(Estimate(1.3, 1.2, 1.4)), ACC).status
        == "inconsistent"
    )
    above = _target(kind="ratio", value=1.7, above=1.0, n_paper=None)
    assert (
        T.check_target(above, T.Value(Estimate(1.5, 0.99, 2)), ACC).status
        == "inconsistent"
    )
    zero = _target(kind="count", role="null", value=0, n_paper=None, metric="m")
    assert (
        T.check_target(zero, T.Value(Estimate(0, 0, 0), n=5, k=0), ACC).status
        == "consistent"
    )
    assert (
        T.check_target(
            zero, T.Value(Estimate(1, 1, 1), n=5, k=1), ACC
        ).direction
        == 1
    )
    likely = _target(kind="count", value=1, n_paper=8040, metric="m")
    two = T.Value(Estimate(2, 2, 2), n=8040, k=2)
    assert T.check_target(likely, two, ACC).status == "consistent"


def test_check_target_info_restatement_missing() -> None:
    info = _target(role="info")
    assert T.check_target(info, T.Value(None), ACC).status == "info"
    missing = T.check_target(_target(), T.Value(None, reason="none"), ACC)
    assert (missing.status, missing.detail) == ("missing", "none")


# --- §12.2 claims -------------------------------------------------------------


def _paired(a, b):
    """Records of two verifiers on the same trials (paired)."""
    out = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        out.append(_rec(trial=i, cell={"verifier": "text"}, priv_correct=x))
        out.append(_rec(trial=i, cell={"verifier": "lr"}, priv_correct=y))
    return _data(*out)


def _cond(op, right):
    left = T.Measure("rate", ("E01",), {"verifier": "text"}, "priv_correct")
    if right == "lr":
        right = T.Measure("rate", ("E01",), {"verifier": "lr"}, "priv_correct")
    return T.Condition(op, left, right)


@pytest.mark.parametrize(
    ("text", "lr", "op", "holds"),
    [
        ([0] * 30 + [1] * 10, [1] * 40, "lt", True),
        ([0] * 30 + [1] * 10, [1] * 40, "ll", True),
        ([0] * 30 + [1] * 10, [1] * 40, "ge", False),
        ([1] * 20 + [0] * 20, [1] * 21 + [0] * 19, "ll", False),
        ([1] * 20 + [0] * 20, [1] * 21 + [0] * 19, "approx", True),
        ([1] * 20 + [0] * 20, [1] * 21 + [0] * 19, "le", True),
        ([1] * 20 + [0] * 20, [1] * 21 + [0] * 19, "gt", False),
    ],
)
def test_condition_ops_paired(text, lr, op, holds) -> None:
    r = T.evaluate_condition(_cond(op, "lr"), _paired(text, lr), {}, ACC)
    assert r.holds is holds and r.method == "paired_bootstrap"


def test_condition_constant_and_zero_and_missing() -> None:
    data = _paired([0] * 40, [1] * 40)
    approx = T.evaluate_condition(_cond("approx", 0.0), data, {}, ACC)
    assert approx.holds is True and approx.method == "clopper_pearson"
    lt = T.evaluate_condition(_cond("lt", 0.5), data, {}, ACC)
    assert lt.holds is True
    zero = T.Condition(
        "zero", T.Measure("count", ("E01",), {}, "priv_correct"), None
    )
    assert T.evaluate_condition(zero, data, {}, ACC).holds is False
    gone = T.Condition(
        "lt", T.Measure("rate", ("E77",), {}, "priv_correct"), 0.5
    )
    assert T.evaluate_condition(gone, data, {}, ACC).holds is None


def test_condition_unpaired_rates_use_newcombe() -> None:
    a = [
        _rec(trial=i, cell={"verifier": "text"}, priv_correct=i < 2)
        for i in range(40)
    ]
    b = [
        _rec(trial=100 + i, cell={"verifier": "lr"}, priv_correct=i < 30)
        for i in range(40)
    ]
    r = T.evaluate_condition(_cond("ll", "lr"), _data(*a, *b), {}, ACC)
    assert r.method == "newcombe" and r.holds is True


def test_evaluate_claims_false_dominates_missing() -> None:
    data = _paired([1] * 40, [0] * 40)
    claim = T.Claim(
        "Q",
        "",
        "",
        (
            _cond("lt", "lr"),
            T.Condition("lt", T.Measure("rate", ("E77",), {}, "x"), 0.5),
        ),
    )
    table = T.TargetTable((), (claim,), ACC)
    [res] = T.evaluate_claims(table, data, {})
    assert res.holds is False
    only_missing = T.TargetTable(
        (), (T.Claim("Q", "", "", claim.conditions[1:]),), ACC
    )
    assert T.evaluate_claims(only_missing, data, {})[0].holds is None


# --- §12.3 null criteria ------------------------------------------------------


SPEC = T.NullSpec(
    alphas={"N1": (0.1, 0.01)},
    layers=T.LAYER_FIELDS,
    holm_alpha=0.01,
    tally_experiments=("E01",),
    cross_key_experiments=("E24x",),
    draft_tally_n=20592,
    audit_min=2,
    audited_studies=("N1",),
)


def _nulls(n=200, p_values=None, auth_at=None, audits=2, disagree=False):
    rng = np.random.default_rng(0)
    ps = rng.uniform(size=n) if p_values is None else np.asarray(p_values)
    out = []
    for i, p in enumerate(ps):
        out.append(
            _rec(
                exp="E15",
                trial=i,
                regime="null",
                cell={"study": "N1", "verifier": "lr", "n": 100},
                ai_logp=math.log(p),
                org_logp=0.0,
                log_B_FA=0.0,
                priv_status="authenticated" if i == auth_at else "abstain",
                invalid=False,
                audit=i < audits,
                audit_agree=(not disagree) if i < audits else None,
            )
        )
    return out


def _replay(misattr=False):
    return [_rec(trial=0, misattribution=misattr, priv_status="abstain")]


def test_null_criteria_uniform_nulls_hold() -> None:
    res = T.null_criteria(_data(*_nulls(), *_replay()), SPEC)
    assert res["holds"] is True
    tests = {(t["layer"], t["alpha"]): t for t in res["tail_tests"]}
    assert tests[("org", 0.1)]["x"] == 0 and not tests[("ai", 0.1)]["reject"]
    assert res["misattribution"]["tally_bound_95"] == pytest.approx(0.95)


def test_null_criteria_inflated_tail_rejects() -> None:
    res = T.null_criteria(
        _data(*_nulls(p_values=[0.005] * 50 + [0.5] * 150), *_replay()), SPEC
    )
    assert res["criteria"]["tails"] is False and res["holds"] is False


@pytest.mark.parametrize(
    ("kw", "replay", "crit", "want"),
    [
        ({"auth_at": 3}, False, "null_auth", False),
        ({}, True, "misattributions", False),
        ({"disagree": True}, False, "audits", False),
        ({"audits": 1}, False, "audits", None),
    ],
)
def test_null_criteria_failures(kw, replay, crit, want) -> None:
    res = T.null_criteria(_data(*_nulls(**kw), *_replay(replay)), SPEC)
    assert res["criteria"][crit] is want
    assert res["holds"] is want


def test_null_criteria_missing_study_is_none() -> None:
    res = T.null_criteria(_data(*_replay()), SPEC)
    assert res["criteria"]["tails"] is None and res["holds"] is None


# --- §12.4 verdict ------------------------------------------------------------


def _results(n_ok, n_bad, n_missing=0, zero_bad=False):
    t = _target()
    z = _target(kind="count", role="null", value=0, n_paper=None, metric="m")
    out = [T.TargetResult(t, "consistent", T.Value(None)) for _ in range(n_ok)]
    out += [
        T.TargetResult(
            t, "inconsistent", T.Value(Estimate(0.9, 0.8, 1)), direction=1
        )
        for _ in range(n_bad)
    ]
    out += [
        T.TargetResult(t, "missing", T.Value(None)) for _ in range(n_missing)
    ]
    out.append(
        T.TargetResult(
            z, "inconsistent" if zero_bad else "consistent", T.Value(None)
        )
    )
    return out


def _claims(*holds):
    return [
        T.ClaimResult(T.Claim(f"Q{i}", "", "", ()), h, ())
        for i, h in enumerate(holds)
    ]


@pytest.mark.parametrize(
    ("ok", "bad", "missing", "claims", "null", "zero_bad", "want", "prov"),
    [
        (95, 5, 0, (True, True), True, False, "validated", "validated"),
        (
            89,
            11,
            0,
            (True,),
            True,
            False,
            "partially validated",
            "partially validated",
        ),
        (
            95,
            5,
            0,
            (True, False),
            True,
            False,
            "partially validated",
            "partially validated",
        ),
        (74, 26, 0, (True,), True, False, "not validated", "not validated"),
        (95, 5, 0, (True,), False, False, "not validated", "not validated"),
        (95, 5, 0, (True,), True, True, "not validated", "not validated"),
        (95, 5, 3, (True,), True, False, "incomplete", "validated"),
        (95, 5, 0, (None,), True, False, "incomplete", "partially validated"),
        (95, 5, 0, (True,), None, False, "incomplete", "partially validated"),
        (95, 5, 3, (True,), False, False, "not validated", "not validated"),
    ],
)
def test_verdict_table(
    ok, bad, missing, claims, null, zero_bad, want, prov
) -> None:
    v = T.verdict(
        _results(ok, bad, missing, zero_bad),
        _claims(*claims),
        {"holds": null},
        T.Acceptance(),
    )
    assert (v["verdict"], v["provisional"]) == (want, prov)
    assert v["n_evaluated"] == ok + bad
    assert len(v["failing"]) == bad + int(zero_bad)


# --- rendering ----------------------------------------------------------------


def test_table_rows_and_markdown_layout() -> None:
    t1 = _target(id="a", table="tab:replay", row="Text-only", col="50")
    t2 = _target(
        id="b", table="tab:replay", row="Text-only", col="50", value=0.27
    )
    res = [
        T.check_target(t1, _rate(100, 200), ACC),
        T.TargetResult(t2, "missing", T.Value(None)),
    ]
    rows = T.table_rows(res)
    assert [r["status"] for r in rows] == ["consistent", "missing"]
    assert rows[0]["reported"] == "0.50" and rows[0]["ours"] == 0.5
    v = T.verdict(res, [], {"holds": True}, ACC)
    md = T.render_markdown(res, [], {"criteria": {"tails": True}}, v)
    assert "## tab:replay" in md and "| | 50 |" in md
    assert "0.50 (0.50) ok / - (0.27) missing" in md
    assert "**Verdict: incomplete**" in md


def test_targets_yaml_regeneration_and_prose_selectors(table) -> None:
    by = {t.id: t for t in table.targets}
    assert by["T38.skip_off"].measure.cell["condition"] == "same_record_noskip"
    assert by["T35.same_record"].measure.cell["condition"] == "same_record"
    for tid in ("T13.openings", "T15.match_win_rate.generic", "T21.q0"):
        assert by[tid].measure.cell["content_class"] == ["C1", "C2", "C3"]
    assert by["T13.openings"].measure.experiments == ("E03",)
    sources = {s[1:3] for s in table.sources()}
    assert ("quality", "oracle-llama31-8b") in sources
    assert ("bank_prose", "model-key-gemma2-2b") in sources
