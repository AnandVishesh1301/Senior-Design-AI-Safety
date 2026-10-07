from __future__ import annotations

import json
import math

import numpy as np
import pytest

from senior_design_ai_safety import evalstats
from senior_design_ai_safety.ppw import codeword as C
from senior_design_ai_safety.ppw import decode as D
from senior_design_ai_safety.ppw import decode_private as DP
from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw import scaling as SC
from senior_design_ai_safety.ppw.params import PPWParams

MASTER = bytes(range(32))
P = PPWParams()
REV = "0123456789abcdef0123456789abcdef01234567"
ROW = {
    "trial_id": "t0",
    "model_key": "qwen25_7b",
    "model_revision": REV,
    "temperature": 1.0,
    "content_class": "agent_dm",
    "prompt_id": "dm-01",
    "keyset": 3,
    "watermarked": True,
    "true_record": 7,
    "nonce_P": 5,
    "nonce_O": 2,
    "nonce_scope": "message",
    "session_id": None,
    "turn_idx": 0,
    "gen_token_ids": [0, 1, 2, 3, 99],
}


# --- generation rows, prefixes, model names ---------------------------------


def test_parse_gen_row_valid_row_round_trips() -> None:
    rec = SC.parse_gen_row(ROW)
    assert rec.gen_token_ids == (0, 1, 2, 3, 99)
    assert rec.group == "t0"
    assert SC.parse_gen_row({**ROW, "session_id": "s1"}).group == "s1"


@pytest.mark.parametrize(
    "change",
    [
        {"model_revision": "main"},
        {"temperature": 0.0},
        {"temperature": math.nan},
        {"watermarked": False},
        {"true_record": None},
        {"nonce_scope": "global"},
        {"gen_token_ids": [1, -2]},
        {"keyset": True},
    ],
)
def test_parse_gen_row_invalid_field_raises(change) -> None:
    with pytest.raises(ValueError):
        SC.parse_gen_row({**ROW, **change})


def test_parse_gen_row_missing_field_raises() -> None:
    row = dict(ROW)
    del row["nonce_O"]
    with pytest.raises(ValueError, match="nonce_O"):
        SC.parse_gen_row(row)


def test_parse_gen_row_control_without_record_passes() -> None:
    ctl = {**ROW, "watermarked": False, "true_record": None}
    ctl.update(nonce_P=None, nonce_O=None)
    assert SC.parse_gen_row(ctl).true_record is None


def test_strip_trailing_drops_only_the_tail_run() -> None:
    assert SC.strip_trailing([5, 99, 6, 99, 98], {98, 99}) == (5, 99, 6)
    assert SC.strip_trailing([99, 99], {99}) == ()


@pytest.mark.parametrize(
    ("n", "full", "expected"),
    [
        (80, True, [25, 50, 75, 80]),
        (75, True, [25, 50, 75]),
        (80, False, [25, 50, 75]),
        (10, True, [10]),
        (10, False, []),
        (0, True, []),
    ],
)
def test_prefix_lengths_cells_up_to_natural_length(n, full, expected) -> None:
    assert SC.prefix_lengths(n, [25, 50, 75, 100], full) == expected


@pytest.mark.parametrize("grid", [[], [50, 25], [0, 10], [10, 10]])
def test_prefix_lengths_bad_grid_raises(grid) -> None:
    with pytest.raises(ValueError):
        SC.prefix_lengths(10, grid, True)


@pytest.mark.parametrize(
    ("hub_id", "family", "size"),
    [
        ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5", 0.5),
        ("Qwen/Qwen2.5-32B-Instruct", "Qwen2.5", 32.0),
        ("google/gemma-2-9b-it", "gemma-2", 9.0),
        ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1", 8.0),
        ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral", 7.0),
        ("Qwen/Qwen3-8B", "Qwen3", 8.0),
    ],
)
def test_model_family_size_parses_registry_ids(hub_id, family, size) -> None:
    assert SC.model_family_size(hub_id) == (family, size)


def test_model_family_size_without_size_raises() -> None:
    with pytest.raises(ValueError):
        SC.model_family_size("local/tiny")


# --- MAS transforms ----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        ("json_default", '{"a":1,  "b":[1,2]}', '{"a": 1, "b": [1, 2]}'),
        ("json_compact", '{"a": 1, "b": [1, 2]}', '{"a":1,"b":[1,2]}'),
        ("json_indent2", '{"a": [1]}', '{\n  "a": [\n    1\n  ]\n}'),
        ("json_default", '```json\n{"a":1}\n```', '{"a": 1}'),
        ("json_default", '{"city": "Zürich"}', '{"city": "Z\\u00fcrich"}'),
        ("json_default", "not json", None),
        ("ws_collapse", " a \n\n b\tc ", "a b c"),
        ("md_strip", "**Plan:** ship it", "Plan: ship it"),
        ("none", " keep\n **as is**", " keep\n **as is**"),
    ],
)
def test_apply_transform_known_outputs(name, text, expected) -> None:
    assert SC.apply_transform(name, text) == expected


def test_json_roundtrip_is_idempotent_and_preserves_value() -> None:
    raw = '{"b": [1, {"c": "x"}], "a": null}'
    once = SC.apply_transform("json_compact", raw)
    assert json.loads(once) == json.loads(raw)
    assert SC.apply_transform("json_compact", once) == once


def test_hermes_arguments_match_vllm_reserialization() -> None:
    raw_args = '{"city":  "Zürich",\n "days": 2}'
    text = (
        "Let me check.\n<tool_call>\n"
        f'{{"name": "weather", "arguments": {raw_args}}}\n</tool_call>'
    )
    expected = json.dumps(json.loads(raw_args), ensure_ascii=False)
    assert expected == '{"city": "Zürich", "days": 2}'
    assert SC.apply_transform("hermes_args", text) == expected


def test_hermes_arguments_two_calls_and_unterminated_block() -> None:
    text = (
        '<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>'
        '<tool_call>{"name": "b", "arguments": "s"}'
    )
    assert SC.hermes_arguments(text) == '{"x": 1}\n"s"'


@pytest.mark.parametrize(
    "text",
    [
        "no call here",
        '<tool_call>{"name": "a"}</tool_call>',
        "<tool_call>not json</tool_call>",
        "<tool_call>[1, 2]</tool_call>",
    ],
)
def test_hermes_transform_not_applicable_returns_none(text) -> None:
    assert SC.apply_transform("hermes_args", text) is None


def test_quote_transforms_embed_owner_text() -> None:
    assert SC.apply_transform("quote_start", "own", "other") == "own\n\nother"
    assert SC.apply_transform("quote_end", "own", "other") == "other\n\nown"
    assert SC.apply_transform("quote_end", "own", None) is None


def test_apply_transform_unknown_raises() -> None:
    with pytest.raises(ValueError):
        SC.apply_transform("rot13", "x")


def test_shard_and_partner_are_stable() -> None:
    shards = [SC.shard_of(f"t{i}", 4) for i in range(200)]
    assert shards == [SC.shard_of(f"t{i}", 4) for i in range(200)]
    assert set(shards) == {0, 1, 2, 3}
    pool = ["c2", "c0", "c1"]
    pick = SC.quote_partner("c1", pool)
    assert pick in {"c0", "c2"} and pick == SC.quote_partner("c1", pool[::-1])
    assert SC.quote_partner("c1", ["c1"]) is None


# --- conditions and sequences -----------------------------------------------

_AB = 26
_EOS = 99


def _decode(ids) -> str:
    return "".join("ab" if i == _AB else chr(97 + i) for i in ids if i != _EOS)


def _encode(text: str) -> list[int]:
    out, i = [], 0
    while i < len(text):
        if text.startswith("ab", i):
            out.append(_AB)
            i += 2
        else:
            out.append(ord(text[i]) - 97)
            i += 1
    return out


def test_build_conditions_prefixes_retokenized_and_transforms() -> None:
    rec = SC.parse_gen_row(ROW)
    conds = SC.build_conditions(
        rec,
        _decode,
        _encode,
        eos_ids={_EOS},
        lengths=[1, 2, 3],
        include_full=True,
        transforms=["none", "json_default"],
    )
    got = [(c.transform, c.length, c.is_full, c.observed) for c in conds]
    assert got == [
        ("none", 1, False, (0,)),
        ("none", 2, False, (_AB,)),
        ("none", 3, False, (_AB, 2)),
        ("none", 4, True, (_AB, 2, 3)),
        ("json_default", 4, True, None),
    ]
    assert [c.n_chars for c in conds] == [1, 2, 3, 4, 0]


def test_assign_sequences_reuses_full_scores_for_true_prefixes() -> None:
    rec = SC.parse_gen_row(ROW)
    conds = SC.build_conditions(
        rec,
        _decode,
        _encode,
        eos_ids={_EOS},
        lengths=[1, 2, 3],
        include_full=True,
        transforms=["none", "json_default"],
    )
    seqs, refs = SC.assign_sequences(conds, [1.0] * len(conds))
    assert seqs == [(1.0, (_AB, 2, 3)), (1.0, (0,))]
    assert refs == [(1, 1), (0, 1), (0, 2), (0, 3), None]


def test_assign_sequences_dedups_by_temperature_and_ids() -> None:
    a = SC.Condition("a", "none", 2, True, 2, (1, 2))
    b = SC.Condition("b", "none", 2, True, 2, (1, 2))
    c = SC.Condition("c", "none", 2, True, 2, (1, 2))
    seqs, refs = SC.assign_sequences([a, b, c], [1.0, 1.0, 0.7])
    assert seqs == [(1.0, (1, 2)), (0.7, (1, 2))]
    assert refs == [(0, 2), (0, 2), (1, 2)]


def test_scores_from_prompt_logprobs_parses_and_masks_padded_rows() -> None:
    lg = math.log
    entries = [
        None,
        {"4": {"logprob": 0.0, "rank": 1}},
        {
            "5": {"logprob": lg(0.5), "rank": 1},
            "6": {"logprob": lg(0.3), "rank": 2},
        },
        {
            "9": {"logprob": lg(0.6), "rank": 1},
            "3": {"logprob": lg(0.2), "rank": 2},
            "1": {"logprob": lg(0.2), "rank": 2},
            "7": {"logprob": -9999.0, "rank": 40},
        },
    ]
    p_obs, ids, top_p = SC.scores_from_prompt_logprobs(entries, 2, [5, 7], 2, 8)
    np.testing.assert_allclose(p_obs, [0.5, 0.0])
    assert ids.tolist() == [[5, 6], [9, 1]]
    np.testing.assert_allclose(top_p, [[0.5, 0.3], [0.0, 0.2]])
    cand = D.ScoringInputs(p_obs, ids, top_p)
    assert cand.top_ids.shape == (2, 2)


@pytest.mark.parametrize(
    ("entries", "observed"),
    [
        ([None, {"5": {"logprob": 0.0}}], [5, 6]),
        ([None, {"6": {"logprob": 0.0}, "4": {"logprob": -1.0}}], [5]),
        ([None, None], [5]),
        ([None, {"5": {"logprob": 0.0}}], [5]),
    ],
)
def test_scores_from_prompt_logprobs_bad_entries_raise(entries, observed):
    with pytest.raises(ValueError):
        SC.scores_from_prompt_logprobs(entries, 1, observed, 2, 10)


@pytest.mark.parametrize(
    ("axes", "expected"),
    [
        ({"n_records": [1e5], "statistics": ["dual"]}, None),
        ({"n_records": [1e3, 1e5], "statistics": ["dual"]}, "n_records"),
    ],
)
def test_varying_axis_returns_the_single_axis(axes, expected) -> None:
    assert SC.varying_axis(axes) == expected


@pytest.mark.parametrize(
    "axes",
    [
        {"n_records": [1e3, 1e5], "statistics": ["lr", "dual"]},
        {"n_records": [], "statistics": ["dual"]},
    ],
)
def test_varying_axis_two_axes_or_empty_raises(axes) -> None:
    with pytest.raises(ValueError):
        SC.varying_axis(axes)


# --- nested record DBs -------------------------------------------------------


@pytest.fixture(scope="module")
def owner_keys() -> K.KeyRing:
    return K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT)


@pytest.fixture(scope="module")
def nested(owner_keys) -> dict[int, DP.DecodeIndex]:
    return SC.nested_indexes(owner_keys, P, [16, 64, 256])


def test_nested_indexes_are_prefix_subsets(nested) -> None:
    big = nested[256]
    for n in (16, 64):
        small = nested[n]
        assert small.n_records == n
        np.testing.assert_array_equal(small.addresses, big.addresses[:n])
        np.testing.assert_array_equal(small.base, big.base[:, :n])
        np.testing.assert_array_equal(small.mask, big.mask)
    assert set(nested[16].addresses.tolist()) < set(big.addresses.tolist())


def test_nested_index_equals_direct_build(owner_keys, nested) -> None:
    tabs = C.feistel_tables(owner_keys.K_R)
    direct = DP.decode_index(
        C.build_index(C.synthetic_addresses(tabs, 64), owner_keys, P), P
    )
    for name in ("base", "mask", "order", "offsets", "addresses"):
        np.testing.assert_array_equal(
            getattr(nested[64], name), getattr(direct, name)
        )


def test_nested_dbs_decode_true_record_at_every_n(nested) -> None:
    row, nonce = 5, 77
    chunks = nested[256].chunks_of(row, nonce)
    tables = np.zeros((P.K, 2**P.width))
    tables[np.arange(P.K), chunks] = 10.0
    for n, dix in nested.items():
        assert dix.address_of(row) == nested[256].address_of(row)
        hyp = DP.decode(tables, dix)
        assert (hyp.row, hyp.nonce, hyp.score) == (row, nonce, 30.0), n


@pytest.mark.parametrize("sizes", [[64, 16], [0, 16], [16, 2**32 + 1]])
def test_check_db_sizes_rejects_bad_grids(sizes) -> None:
    with pytest.raises(ValueError):
        SC.check_db_sizes(sizes)


def test_nested_index_out_of_range_raises(nested) -> None:
    with pytest.raises(ValueError):
        SC.nested_index(nested[16], 17)


def test_index_nbytes_grows_with_n(nested) -> None:
    assert SC.index_nbytes(nested[16]) < SC.index_nbytes(nested[256])


# --- decision fields on a real verification ----------------------------------


@pytest.fixture(scope="module")
def verified(owner_keys, nested):
    rng = np.random.default_rng(0)
    true_row = 9
    state = S.start_message(
        owner_keys,
        P,
        int(nested[64].address_of(true_row)),
        np.random.default_rng(1),
        nu_P=5,
        nu_O=3,
    )
    for _ in range(150):
        S.sample_step(rng.dirichlet(np.full(300, 0.1)), state)
    org = D.org_verifier(
        K.OrgMode.SHARED, K.keyset_org_root(MASTER, 0, "R"), [0]
    )
    res = D.verify_artifact(
        [state.tokens], owner_keys, P, "text", index=nested[64], org=org
    )
    return res, true_row


def test_decision_fields_true_record_is_correct(verified) -> None:
    res, true_row = verified
    f = SC.decision_fields(res, true_row, P.K)
    assert f["priv_status"] == "authenticated" and f["priv_correct"]
    assert f["priv_record"] == true_row and f["priv_nonces"] == [5]
    assert not f["misattribution"] and f["ai_detect"] and f["org_detect"]
    assert f["log_B_FA"] <= math.log(P.alpha_FA)
    assert sum(f["competitors"]) == (64 - 1) * 2**P.k_P
    assert sum(f["scored"].values()) == sum(res.n_slots)
    assert f["timings_ms"]["total"] > 0


def test_decision_fields_wrong_or_missing_record_is_misattribution(verified):
    res, true_row = verified
    wrong = SC.decision_fields(res, true_row + 1, P.K)
    control = SC.decision_fields(res, None, P.K)
    for f in (wrong, control):
        assert f["misattribution"] and not f["priv_correct"]


# --- tokens-to-accept and summaries ------------------------------------------


@pytest.mark.parametrize(
    ("lengths", "accepted", "first", "stable"),
    [
        ([25, 50, 75, 100], [False, True, False, True], 50, 100),
        ([25, 50, 75, 100], [True, True, True, True], 25, 25),
        ([25, 50, 75, 100], [False] * 4, math.inf, math.inf),
        ([25, 50, 75, 100], [True, True, True, False], 25, math.inf),
        ([100, 25, 50], [True, False, True], 50, 50),
        ([80], [True], 80, 80),
    ],
)
def test_tokens_to_accept_hand_curves(lengths, accepted, first, stable):
    assert SC.tokens_to_accept(lengths, accepted) == first
    assert SC.tokens_to_accept(lengths, accepted, stable=True) == stable


def _rec(trial, length, correct, **over):
    rec = {
        "trial": trial,
        "prompt_id": f"p-{trial}",
        "length": length,
        "watermarked": True,
        "model": "m",
        "ai_detect": correct,
        "org_detect": False,
        "priv_correct": correct,
        "priv_auth": correct,
        "misattribution": False,
        "ai_logp": -10.0,
        "org_logp": -1.0,
        "log_B_FA": -30.0 if correct else -2.0,
        "scored": {"A": 10, "O": 10, "P": 20},
        "n_tokens": 50,
        "timings_ms": {"total": 10.0, "private": 8.0},
    }
    return {**rec, **over}


def test_tokens_to_accept_summary_median_and_never() -> None:
    curves = {
        "a": [False, True, True],
        "b": [True, True, True],
        "c": [False] * 3,
    }
    recs = [
        _rec(t, L, acc)
        for t, accs in curves.items()
        for L, acc in zip([25, 50, 75], accs, strict=True)
    ]
    (row,) = SC.tokens_to_accept_summary(recs, ["model"], n_boot=200)
    assert row["n_trials"] == 3
    assert row["private"]["median"] == 50.0
    assert row["private"]["frac_never"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        SC.tokens_to_accept_summary(recs, ["length"])


def test_summary_curves_counts_rates_and_controls() -> None:
    recs = [_rec(f"w{i}", 50, i < 2) for i in range(4)]
    recs += [
        _rec(f"c{i}", 50, False, watermarked=False, ai_detect=i == 0)
        for i in range(2)
    ]
    recs.append(_rec("w9", 50, False, misattribution=True))
    (row,) = SC.summary_curves(recs, ["model", "length"])
    assert (row["n_watermarked"], row["n_control"]) == (5, 2)
    assert row["private_rate"]["k"] == 2 and row["private_rate"]["n"] == 5
    est = evalstats.wilson_ci(2, 5)
    assert row["private_rate"]["lo"] == pytest.approx(est.lo)
    assert row["ai_fp"]["k"] == 1 and row["private_fp"]["k"] == 0
    assert row["ai_fp"]["cp_upper"] == pytest.approx(
        evalstats.cp_upper_bound(1, 2)
    )
    assert row["misattributions"] == 1
    assert row["median_log10_p"]["ai"] == pytest.approx(-10 / math.log(10))
    assert row["kappa"] == pytest.approx(40 / 50)


def test_latency_summary_percentiles() -> None:
    recs = [
        _rec("t", 50, True, timings_ms={"total": float(t), "private": 2.0 * t})
        for t in range(1, 101)
    ]
    (row,) = SC.latency_summary(recs, ["model"])
    assert row["n"] == 100
    assert row["msg_ms_p50"] == pytest.approx(50.5)
    assert row["slot_ms_p50"] == pytest.approx(2 * 50.5 / 20)


# --- evidence law and predictor ----------------------------------------------


def test_evidence_from_stats_matches_full_distribution() -> None:
    p = np.array([0.5, 0.25, 0.125, 0.125])
    h = -(p * np.log(p)).sum()
    got = SC.evidence_from_stats(h, (p**2).sum())
    assert got == pytest.approx(evalstats.evidence_per_token(p))
    assert SC.evidence_from_stats(0.0, 1.0) == 0.0
    with pytest.raises(ValueError):
        SC.evidence_from_stats(-0.1, 0.5)


def test_race_winner_mean_llr_equals_evidence_law() -> None:
    rng = np.random.default_rng(7)
    p = rng.dirichlet(np.full(50, 0.3))
    u = rng.random((40_000, p.size))
    win = np.argmax(np.log(u) / p, axis=1)
    pw = p[win]
    e = -np.log(u[np.arange(win.size), win])
    llr = -(1 / pw - 1) * e - np.log(pw)
    se = llr.std() / math.sqrt(llr.size)
    assert abs(llr.mean() - evalstats.evidence_per_token(p)) < 4 * se


def test_required_evidence_hand_values() -> None:
    base = math.log(1e5 * 256 / 1e-9)
    assert base == pytest.approx(37.781369, abs=1e-6)
    assert SC.required_evidence(100, 100_000, P) == pytest.approx(base)
    assert SC.required_evidence(100, 100_000, P, c_stat=2) == pytest.approx(
        base + math.log(2)
    )
    assert SC.required_evidence(100, 100_000, P, scan=True) == pytest.approx(
        base + math.log(2 * 19)
    )
    assert SC.required_evidence(32, 100_000, P, scan=True) == pytest.approx(
        base
    )
    per_decade = SC.required_evidence(0, 10**6, P) - SC.required_evidence(
        0, 10**5, P
    )
    assert per_decade == pytest.approx(math.log(10))


def test_predict_tokens_to_accept_hand_value_without_scan() -> None:
    n = SC.predict_tokens_to_accept(1.463, 0.95, 1.0, 100_000, P)
    assert n == math.ceil(37.781369 / (0.5 * 0.95 * 1.463)) == 55


def test_predict_tokens_to_accept_is_least_solution_with_scan() -> None:
    d, kappa, c_v = 0.4, 0.9, 1.3

    def rhs(n: int) -> float:
        need = SC.required_evidence(math.floor(kappa * n), 10**5, P, scan=True)
        return c_v * need / (0.5 * kappa * d)

    n = SC.predict_tokens_to_accept(d, kappa, c_v, 10**5, P, scan=True)
    assert n >= rhs(int(n))
    assert all(m < rhs(m) for m in range(1, int(n)))


def test_predict_tokens_to_accept_degenerate_cases() -> None:
    assert SC.predict_tokens_to_accept(0.0, 0.9, 1.0, 10**5, P) == math.inf
    assert (
        SC.predict_tokens_to_accept(0.01, 0.9, 1.0, 10**5, P, max_tokens=100)
        == math.inf
    )
    with pytest.raises(ValueError):
        SC.predict_tokens_to_accept(1.0, 0.0, 1.0, 10**5, P)


def test_calibrated_predictor_scales_with_inverse_evidence() -> None:
    ln2 = math.log(2)
    c_v = SC.calibrate_c_v(110, 2.11 * ln2, 0.95, 10**5, P)
    assert (
        abs(SC.predict_tokens_to_accept(2.11 * ln2, 0.95, c_v, 10**5, P) - 110)
        <= 1
    )
    n_qwen3 = SC.predict_tokens_to_accept(0.27 * ln2, 0.95, c_v, 10**5, P)
    assert n_qwen3 == pytest.approx(110 * 2.11 / 0.27, abs=1.5)


# --- aggregate: evidence, law fit, viability, gates -------------------------


def test_scored_mask_hand_example_and_h1() -> None:
    ids = [1, 2, 1, 2, 1, 2, 3]
    assert SC.scored_mask(ids, 2).tolist() == [0, 0, 1, 1, 0, 0, 0]
    assert SC.scored_mask(ids, 1).tolist() == [0, 1, 1, 0, 0, 0, 0]
    assert SC.scored_mask([], 2).shape == (0,)
    with pytest.raises(ValueError):
        SC.scored_mask(ids, 0)


def test_scored_mask_matches_sampler_slots() -> None:
    rng = np.random.default_rng(3)
    keys = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT)
    state = S.start_message(keys, P, 5, rng, nu_P=1, nu_O=2)
    embeds = []
    for _ in range(200):
        plan = S.begin_step(state)
        embeds.append(plan.embeds)
        S.finish_step(state, int(rng.integers(0, 6)), plan, False)
    assert SC.scored_mask(state.tokens, P.h).tolist() == embeds


def test_message_evidence_hand_values_and_tail_bound() -> None:
    ent = [math.log(2.0), 0.0, math.log(2.0)]
    top = [[0.5, 0.5], [1.0, 0.0], [0.5, 0.5]]
    ev = SC.message_evidence(ent, top, [True, True, False])
    assert ev["n_tokens"] == 3 and ev["n_scored"] == 2
    assert ev["sum_H"] == pytest.approx(math.log(2.0))
    assert ev["sum_C"] == pytest.approx(1.5)
    assert ev["sum_d"] == pytest.approx(math.log(2.0) - 0.5)
    assert ev["n_forced"] == 1 and ev["c_err_max"] == 0.0
    cut = SC.message_evidence([math.log(2.0)], [[0.5]], [True])
    assert cut["sum_C"] == pytest.approx(0.25)
    assert cut["c_err_max"] == pytest.approx(0.25)
    assert cut["c_err_max"] >= 0.5 - cut["sum_C"] - 1e-12
    p = np.random.default_rng(0).dirichlet(np.full(40, 0.3))
    top = np.sort(p)[::-1][None, :]
    ev = SC.message_evidence([evalstats.token_entropy(p)], top, [True])
    assert ev["sum_d"] == pytest.approx(evalstats.evidence_per_token(p))
    with pytest.raises(ValueError):
        SC.message_evidence([0.1, 0.2], [[1.0]], [True, True])


def test_evidence_summary_pools_sums() -> None:
    rows = [
        {
            "m": "a",
            "n_tokens": 10,
            "n_scored": 8,
            "sum_H": 8.0,
            "sum_C": 4.0,
            "sum_d": 4.0,
            "n_forced": 2,
            "c_err_max": 0.01,
        },
        {
            "m": "a",
            "n_tokens": 10,
            "n_scored": 2,
            "sum_H": 1.0,
            "sum_C": 1.0,
            "sum_d": 1.0,
            "n_forced": 0,
            "c_err_max": 0.02,
        },
        {
            "m": "b",
            "n_tokens": 0,
            "n_scored": 0,
            "sum_H": 0.0,
            "sum_C": 0.0,
            "sum_d": 0.0,
            "n_forced": 0,
            "c_err_max": 0.0,
        },
    ]
    a, b = SC.evidence_summary(rows, ("m",))
    assert (a["m"], a["n_messages"], a["n_scored"]) == ("a", 2, 10)
    assert a["kappa"] == pytest.approx(0.5)
    assert a["d_bar"] == pytest.approx(0.5)
    assert a["d_bar_bits"] == pytest.approx(0.5 / math.log(2.0))
    assert a["d_per_token"] == pytest.approx(0.25)
    assert a["H_bar"] == pytest.approx(0.9) and a["frac_forced"] == 0.2
    assert a["c_err_max"] == 0.02
    assert b["d_bar"] is None and b["kappa"] is None


def _tta(model, cls, median, lo=None, hi=None, never=0.0, max_length=600):
    return {
        "model": model,
        "temperature": 1.0,
        "content_class": cls,
        "statistic": "lr",
        "N": 100000,
        "max_length": max_length,
        "private": {"median": median, "lo": lo, "hi": hi, "frac_never": never},
    }


def _ev(model, cls, d_bar, kappa=0.9):
    return {
        "model": model,
        "temperature": 1.0,
        "content_class": cls,
        "d_bar": d_bar,
        "kappa": kappa,
    }


REF = {"model": "q05", "temperature": 1.0, "content_class": "prose"}


def test_law_fit_calibrates_reference_and_scales_with_d() -> None:
    tta = [
        _tta("q05", "prose", 110.0, 100.0, 125.0),
        _tta("q7", "prose", 300.0, 200.0, 500.0),
        _tta("q7", "dm", 300.0),
        _tta("q7", "code", math.inf, never=0.8, max_length=300),
    ]
    ev = [
        _ev("q05", "prose", 1.0),
        _ev("q7", "prose", 0.5),
        _ev("q7", "dm", 0.25),
        _ev("q7", "code", 0.1),
    ]
    fit = SC.law_fit(
        tta, ev, P, reference=REF, statistic="lr", n_records=100000
    )
    assert fit["status"] == "fitted" and fit["c_stat"] == 1
    cells = {c["content_class"] + c["model"]: c for c in fit["cells"]}
    ref = cells["proseq05"]
    assert ref["is_reference"]
    assert ref["predicted"] == pytest.approx(110.0, abs=1)
    assert cells["proseq7"]["predicted"] == pytest.approx(220.0, abs=1)
    assert cells["proseq7"]["within_factor"] and cells["proseq7"]["within_ci"]
    assert cells["dmq7"]["predicted"] == pytest.approx(440.0, abs=1)
    assert cells["dmq7"]["within_factor"] and cells["dmq7"]["within_ci"] is None
    code = cells["codeq7"]
    assert code["censored"] and code["censored_consistent"]
    assert code["within_factor"] is None
    assert (fit["n_judged"], fit["n_within_factor"]) == (2, 2)
    assert fit["s_h1"] == SC.PASS and fit["frac_within_ci"] == 1.0
    tta[1] = _tta("q7", "prose", 400.0)
    assert (
        SC.law_fit(tta, ev, P, reference=REF, statistic="lr", n_records=100000)[
            "s_h1"
        ]
        == SC.FAIL
    )


def test_law_fit_dual_uses_c_stat_and_uncalibrated_cases() -> None:
    tta = [{**_tta("q05", "prose", 110.0), "statistic": "dual"}]
    ev = [_ev("q05", "prose", 1.0)]
    fit = SC.law_fit(
        tta, ev, P, reference=REF, statistic="dual", n_records=100000
    )
    assert fit["c_stat"] == 2 and fit["s_h1"] == SC.UNDETERMINED
    kw = {"reference": REF, "statistic": "lr", "n_records": 100000}
    assert SC.law_fit([], ev, P, **kw)["status"] == "uncalibrated"
    never = [_tta("q05", "prose", math.inf, never=0.9)]
    out = SC.law_fit(never, ev, P, **kw)
    assert out["status"] == "uncalibrated" and "never" in out["reason"]


def _vrec(**over):
    r = {
        "experiment": "scale-length",
        "trial": "t",
        "prompt_id": "p",
        "model": "q8",
        "size": 8.0,
        "temperature": 0.7,
        "content_class": "agent_dm",
        "watermarked": True,
        "nonce_scope": "message",
        "transform": "none",
        "length": 80,
        "is_full": True,
        "N": 100000,
        "statistic": "dual",
        "scorer": "q8",
        "session_k": 1,
        "n_tokens": 80,
        "scored": {"A": 18, "O": 18, "P": 36},
        "ai_logp": -20.0,
        "ai_detect": True,
        "org_logp": -20.0,
        "org_detect": True,
        "priv_auth": True,
        "priv_correct": True,
        "misattribution": False,
        "log_B_FA": -30.0,
        "timings_ms": {"total": 50.0, "private": 40.0},
    }
    return {**r, **over}


CRITERIA = {
    "short_dm": {
        "class": "agent_dm",
        "temperature": 0.7,
        "min_params_b": 7,
        "min_rate": 0.9,
        "min_lo": 0.85,
    },
    "integrity": {"max_misattributions": 0},
    "serving": {
        "treat": "v1_ppw",
        "control": "v1_none",
        "min_batch": 32,
        "min_params_b": 7,
        "max_loss_pct": 5.0,
    },
    "latency": {"statistics": ["text", "lr"], "N": 100000, "max_p95_ms": 100},
    "session": {"class": "session", "k": 3, "pass_rate": 0.9, "fail_rate": 0.5},
    "tool_calls": {
        "class": "tool_call_rationale",
        "transform": "hermes_args",
        "min_rate": 0.9,
        "min_params_b": 7,
    },
}
SPEC = {"N": 100000, "statistic": "dual", "transform": "none"}


def _viable_inputs():
    recs = [_vrec(trial=f"t{i}", length=60 + i) for i in range(60)]
    recs += [_vrec(trial=f"x{i}", statistic="lr") for i in range(20)]
    recs += [
        _vrec(
            trial="c0", watermarked=False, priv_auth=False, priv_correct=False
        )
    ]
    bench = [
        {
            "treat": "v1_ppw",
            "control": "v1_none",
            "batch": b,
            "size": 7.0,
            "throughput_change_pct": {"value": -3.0, "lo": -4.0, "hi": -2.0},
        }
        for b in (1, 32, 128)
    ]
    return recs, bench


def test_viability_all_primary_pass_is_viable() -> None:
    recs, bench = _viable_inputs()
    v = SC.viability(recs, bench, SPEC, CRITERIA)
    assert v["verdict"] == "viable"
    prim = v["primary"]
    assert {k: x["status"] for k, x in prim.items()} == dict.fromkeys(
        ("short_dm", "integrity", "serving", "latency"), SC.PASS
    )
    assert prim["short_dm"]["groups"][0]["private_rate"]["k"] == 60
    assert prim["short_dm"]["natural_length"]["q8"]["median"] == 89.5
    assert len(prim["serving"]["comparisons"]) == 2
    assert prim["latency"]["p95_ms"] == {"lr": 50.0}
    sec = v["secondary"]
    assert sec["session"]["status"] == SC.UNDETERMINED
    assert sec["null_false_positives"]["ai"]["k"] == 1


@pytest.mark.parametrize(
    ("edit", "verdict", "criterion"),
    [
        (
            lambda r, b: r.append(_vrec(trial="m", misattribution=True)),
            "not_viable",
            "integrity",
        ),
        (lambda r, b: b.clear(), "undetermined", "serving"),
        (
            lambda r, b: b.append(
                {
                    **b[-1],
                    "throughput_change_pct": {
                        "value": -6.0,
                        "lo": -7.0,
                        "hi": -5.0,
                    },
                }
            ),
            "not_viable",
            "serving",
        ),
        (
            lambda r, b: r.append(
                _vrec(
                    trial="slow",
                    statistic="text",
                    timings_ms={"total": 1e4, "private": 1.0},
                )
            ),
            "not_viable",
            "latency",
        ),
    ],
)
def test_viability_failures_and_missing_inputs(edit, verdict, criterion):
    recs, bench = _viable_inputs()
    edit(recs, bench)
    v = SC.viability(recs, bench, SPEC, CRITERIA)
    assert v["verdict"] == verdict
    assert v["primary"][criterion]["status"] in (SC.FAIL, SC.UNDETERMINED)


def test_viability_latency_models_filter_drops_contended_cells() -> None:
    recs, bench = _viable_inputs()
    recs += [
        _vrec(
            trial="t32",
            model="q32",
            statistic="lr",
            timings_ms={"total": 1e4, "private": 1.0},
        )
        for _ in range(5)
    ]
    crit = {**CRITERIA, "latency": {**CRITERIA["latency"], "models": ["q8"]}}
    assert SC.viability(recs, bench, SPEC, CRITERIA)["verdict"] == "not_viable"
    assert SC.viability(recs, bench, SPEC, crit)["verdict"] == "viable"


def test_viability_short_dm_needs_size_and_lower_bound() -> None:
    recs = [_vrec(trial=f"t{i}", priv_correct=i < 9) for i in range(10)]
    v = SC.viability(recs, [], SPEC, CRITERIA)
    assert v["primary"]["short_dm"]["status"] == SC.FAIL
    small = [_vrec(trial=f"t{i}", size=4.0) for i in range(60)]
    v = SC.viability(small, [], SPEC, CRITERIA)
    assert v["primary"]["short_dm"]["status"] == SC.UNDETERMINED


def test_viability_session_and_tool_secondary() -> None:
    recs = [
        _vrec(
            trial=f"s{i}",
            content_class="session",
            session_k=3,
            is_full=True,
            priv_correct=i < 4,
        )
        for i in range(10)
    ]
    recs += [
        _vrec(
            trial=f"h{i}",
            content_class="tool_call_rationale",
            transform="hermes_args",
            priv_correct=False,
        )
        for i in range(5)
    ]
    sec = SC.viability(recs, [], SPEC, CRITERIA)["secondary"]
    assert sec["session"]["status"] == SC.FAIL
    assert sec["tool_calls"]["status"] == SC.FAIL


def test_check_gates_parity_and_misattribution() -> None:
    recs = [
        _vrec(trial="a", statistic="text", content_class="prose_long"),
        _vrec(
            trial="b",
            statistic="text",
            content_class="prose_long",
            ai_detect=False,
        ),
        _vrec(trial="c", statistic="text", watermarked=False, ai_detect=False),
    ]
    gates = [
        {
            "name": "parity",
            "decision": "ai",
            "statistic": "text",
            "classes": ["prose_long"],
            "min_rate": 1.0,
        },
        {
            "name": "half",
            "decision": "ai",
            "statistic": "text",
            "classes": ["prose_long"],
            "min_rate": 0.5,
        },
        {
            "name": "quiet",
            "decision": "ai",
            "watermarked": False,
            "max_rate": 0.0,
        },
        {
            "name": "none",
            "decision": "ai",
            "classes": ["code"],
            "min_rate": 0.0,
        },
        {"name": "mis", "decision": "misattribution", "max_rate": 0.0},
    ]
    out = {g["name"]: g for g in SC.check_gates(recs, gates)}
    assert not out["parity"]["passed"] and out["parity"]["rate"] == 0.5
    assert out["half"]["passed"] and out["quiet"]["passed"]
    assert not out["none"]["passed"] and out["none"]["n"] == 0
    assert out["mis"]["passed"] and out["mis"]["n"] == 3
