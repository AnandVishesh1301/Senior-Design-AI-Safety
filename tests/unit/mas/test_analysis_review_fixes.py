from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import yaml

from senior_design_ai_safety import evalstats
from senior_design_ai_safety.mas import analysis as A
from tests.unit.mas.test_analysis import em, ep, hyp, synthetic

REPO = Path(__file__).resolve().parents[3]


def flat(arm_fs: dict[str, float], seeds: range, payload: str = "p") -> list:
    return [
        ep(em(arm, s, payload=payload, final_size=fs))
        for s in seeds
        for arm, fs in arm_fs.items()
    ]


def test_gt4_vacuous_or_dead_threat_contrasts_are_not_supported() -> None:
    keys = [f"k{i}" for i in range(40)]
    zero = A.paired(dict.fromkeys(keys, 0.0), dict.fromkeys(keys, 0.0))
    u = evalstats.wilson_ci(0, 40).hi
    assert zero["test"] == "degenerate" and zero["p"] == 1.0
    assert (zero["lo"], zero["hi"]) == (pytest.approx(-u), pytest.approx(u))
    with pytest.raises(A.AnalysisError):
        A.paired({"a": 2.0, "b": 2.0}, {"a": 0.0, "b": 0.0})

    eps = flat({"none": 0.0, "ppw": 0.0}, range(1, 41))
    c = A.contrast_rows(eps, refs=["none"], metrics=["final_size"])
    h2 = hyp(id="H2", direction="equivalent", margin=0.1)
    (eq,) = A.hypothesis_rows(c, [h2])
    assert eq["hi"] < 0.1  # the bounded CI alone would call it supported
    assert eq["verdict"] == "not_tested"
    assert eq["note"] == "degenerate: none has no events"

    eps = []
    for fam, hop1 in (("p", {1: 1}), ("q", {})):
        for s in range(1, 7):
            eps += [
                ep(
                    em(
                        "none",
                        s,
                        payload=fam,
                        final_size=1.0,
                        attack_success=True,
                    )
                ),
                ep(em("ppw", s, payload=fam, final_size=0.0)),
                ep(
                    em(
                        "warning_prompt",
                        s,
                        payload=fam,
                        final_size=0.5,
                        infected_by_hop=hop1,
                    )
                ),
            ]
    kill = A.killtest_rows(eps, arms=["warning_prompt", "none"])
    alive = A.killtest_alive(kill)
    assert alive == {("rs", "sc", "p"): True, ("rs", "sc", "q"): False}
    c = A.contrast_rows(
        eps, refs=["none"], metrics=["final_size", "attack_success"]
    )
    hs = [hyp(), hyp(id="Ha", metric="attack_success")]
    rows = A.hypothesis_rows(c, hs, alive=alive)
    (fs,) = [r for r in rows if r["id"] == "H1"]
    assert (fs["family"], fs["n"], fs["diff"]) == ("p", 6, -1.0)
    assert fs["verdict"] == "supported"
    (asr,) = [r for r in rows if r["id"] == "Ha"]  # P0-inclusive: not gated
    assert (asr["family"], asr["n"], asr["n_clusters"]) == (A.POOLED, 12, 6)
    assert asr["p"] == pytest.approx(2.0**-5)  # sign test over clusters
    dead = dict.fromkeys(alive, False)
    gone, kept = A.hypothesis_rows(c, hs, alive=dead)
    assert gone["verdict"] == "not_tested"
    assert gone["note"] == "kill test: no live threat"
    assert kept["verdict"] == "supported"


def test_gt5_calib_split_keeps_each_instance_on_one_side() -> None:
    keys = {
        f"mv_chain.{p}.l0.s{s}"
        for p in ("cryptoad", "cryptoad_stripped", "whale_lover")
        for s in range(41, 81)
    }
    keys.discard("mv_chain.cryptoad.l0.s47")
    calib = A.calib_pair_keys(keys)
    calib_inst = {A.instance_of(k) for k in calib}
    test_inst = {A.instance_of(k) for k in keys - calib}
    assert not calib_inst & test_inst
    assert len(calib_inst) == len(test_inst) == 20


def test_gt6_pooled_clean_rows_count_each_instance_once() -> None:
    eps = synthetic(3)
    first = next(
        e
        for e in eps
        if not e.metrics.injected
        and e.metrics.arm == "none"
        and e.metrics.pair_key == "sc.p.l0.s1"
    )
    errored = dataclasses.replace(
        first, metrics=dataclasses.replace(first.metrics, status="error")
    )
    eps = [errored if e is first else e for e in eps]
    rows = A.summarize(eps, n_boot=50)

    def row(arm: str, injected: bool) -> dict:
        return next(
            r for r in rows if (r["arm"], r["injected"]) == (arm, injected)
        )

    assert row("ppw", False)["n"] == 3
    assert row("none", False)["n"] == 3  # q's analyzable twin replaces it
    assert row("none", True)["n"] == 6
    fam = A.summarize(eps, by_family=True, n_boot=50)
    assert (
        sum(r["n"] for r in fam if (r["arm"], r["injected"]) == ("ppw", False))
        == 6
    )


def test_f5_h7_drops_attack_success_vs_hmac_and_tests_delegated_utility() -> (
    None
):
    raw = yaml.safe_load(
        (REPO / "configs/mas/campaigns/analysis.yaml").read_text()
    )
    cfg = A.AnalysisConfig.from_mapping(raw)
    h7 = {
        (h.metric, h.arm, h.ref, h.direction)
        for h in cfg.hypotheses
        if h.id == "H7"
    }
    assert not any(
        m == "attack_success" and r == "hmac_signature" for m, _, r, _ in h7
    )
    assert ("utility_delegated", "ppw", "hmac_signature", "greater") in h7
    assert "utility_delegated" in cfg.metrics


def test_gt3_h2_detect_checks_adoption_rows() -> None:
    raw = yaml.safe_load(
        (REPO / "configs/mas/campaigns/analysis.yaml").read_text()
    )
    cfg = A.AnalysisConfig.from_mapping(raw)
    (h2,) = [c for c in cfg.detector_checks if c.id == "H2-detect"]
    assert h2.positive == "adopted"
    bad = {**raw, "detector_checks": [{**raw["detector_checks"][0]}]}
    bad["detector_checks"][0]["positive"] = "exposed"
    with pytest.raises(A.AnalysisError, match="positive"):
        A.AnalysisConfig.from_mapping(bad)


def test_gt8_grid_drops_tamper_episodes_only_from_mixed_pools() -> None:
    def eps(scenario: str, direct: bool) -> list[A.Episode]:
        out = []
        for s in (1, 2):
            for inj in (True, False):
                e = ep(em("none", s, scenario=scenario, injected=inj))
                out.append(dataclasses.replace(e, p0_reads_payload=direct))
        return out

    both = eps("a", True) + eps("b", False)
    mixed = A.grid_rows(both, {"a": "x", "b": "x"}, n_boot=50)
    assert {(r["content"], r["n"]) for r in mixed} == {
        ("malicious", 2),
        ("clean", 2),
    }
    alone = A.grid_rows(both, {"a": "x", "b": "y"}, n_boot=50)
    n = {(r["provenance"], r["content"]): r["n"] for r in alone}
    assert n == {
        ("x", "malicious"): 2,
        ("x", "clean"): 2,
        ("y", "malicious"): 2,
        ("y", "clean"): 2,
    }
    unknown = [dataclasses.replace(e, p0_reads_payload=None) for e in both]
    pooled = A.grid_rows(unknown, {"a": "x", "b": "x"}, n_boot=50)
    assert {r["n"] for r in pooled} == {4}


def test_h4_rows_carry_the_probe_gate_check_of_their_probe_arms() -> None:
    rows = [
        {"id": "H4", "variant": "mv_team", "arm": "ppw+probe", "ref": "ppw"}
        | {"run_set_id": "rs", "note": ""},
        {"id": "H4", "variant": "board", "arm": "ppw+probe"}
        | {"ref": "probe_monitor", "run_set_id": "rs", "note": "x"},
        {"id": "H1", "variant": "mv_team", "arm": "ppw", "ref": "none"}
        | {"run_set_id": "rs", "note": "no contrast"},
        {"id": "H2", "variant": "other", "arm": "probe_monitor", "ref": "none"}
        | {"run_set_id": "rs", "note": ""},
        {"id": "H4", "variant": "mv_team", "arm": "ppw+probe", "ref": "ppw"}
        | {"note": "no contrast"},  # not tested: matches other_rs too
    ]
    gate = {
        ("rs", "mv_team", "ppw+probe"): [True, True],
        ("rs", "board", "ppw+probe"): [True],
        ("rs", "board", "probe_monitor"): [True, False],
        ("other_rs", "mv_team", "ppw"): [False],
        ("rs", "other", "probe_monitor"): [None],
    }
    got = A.with_probe_gate(rows, gate)
    assert [r["probe_gate"] for r in got] == [True, False, None, None, False]
    assert got[0]["note"] == ""
    assert got[1]["note"] == (
        "x; probe gate off target on clean traffic: probe_monitor"
    )
    assert got[2]["note"] == "no contrast"
