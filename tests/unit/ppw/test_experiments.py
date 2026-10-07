from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from senior_design_ai_safety.ppw import experiments as X

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs/ppw/experiments"
REPLAY_IDS = (
    "E01",
    "E02",
    "E07",
    "E10",
    "E11",
    "E18",
    "E19",
    "E20",
    "E22",
    "E23r",
    "E24x",
)
BASE = {
    "experiment": "E01",
    "table": "tab:replay",
    "regime": "replay",
    "codeword": "3x16",
    "verifiers": ["text", "lr", "match", "dual"],
    "lengths": [50, 75, 100],
    "trials_per_cell": 200,
}


def _cfg(**over: object) -> dict:
    raw = copy.deepcopy(BASE)
    for k, v in over.items():
        if v is None:
            raw.pop(k, None)
        else:
            raw[k] = v
    return raw


def test_parse_experiment_minimal_applies_draft_defaults() -> None:
    exp = X.parse_experiment(_cfg())
    (arm,) = exp.arms
    assert (exp.N, exp.keysets, exp.seed) == (100_000, 20, 0)
    assert arm.name == "main" and arm.sampler == "ppw"
    assert arm.codewords == ("3x16",) and arm.hs == (2,)
    assert arm.shares == (0.25, 0.25, 0.5) and arm.k_P == 8
    assert arm.modes == ("whole",) and not arm.hmm and arm.private
    assert X.params_for(arm, "4x12", 1).K == 4


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"bogus": 1}, "unknown keys"),
        ({"experiment": "X01"}, "experiment id"),
        ({"regime": "replays"}, "regime"),
        ({"codeword": "2x24"}, "codeword"),
        ({"codeword": None}, "need a codeword"),
        ({"verifiers": ["lr", "lr"]}, "duplicates"),
        ({"verifiers": ["binomial_db"]}, "PPW statistics"),
        ({"verifiers": []}, "PPW statistics"),
        ({"shares": [0.5, 0.5, 0.5]}, "invalid PPW parameters"),
        ({"shares": [0.5, 0.5]}, "3 entries"),
        ({"k_P": 17}, "k_P"),
        ({"h": 0}, "h=0"),
        ({"lengths": [0]}, "lengths"),
        ({"lengths": None}, "exactly one of lengths"),
        ({"compositions": ["O10+X5"]}, "bad segment"),
        ({"trials_per_cell": 0}, "trials_per_cell"),
        ({"trials_per_cell": True}, "must be an int"),
        ({"edits": {"kind": "token", "rates": [1.5]}}, "edits.rates"),
        ({"edits": {"kind": "word", "rates": [0.1]}}, "word edits"),
        ({"hmm": True}, "add scan"),
        ({"prefixes": ["generic"]}, "replay arms take no models"),
        ({"rounds": [2, 3, 20]}, "rounds are required iff"),
        ({"weightings": ["weighted"]}, "weightings need"),
        ({"paired": ["nonsense"]}, "paired"),
        ({"arms": []}, "arms must be non-empty"),
        ({"arms": [{"name": "a"}, {"name": "a"}]}, "duplicates"),
        ({"arms": [{"name": "A"}]}, "must match"),
        ({"arms": [{"name": "a", "seed": 3}]}, "unknown keys"),
    ],
)
def test_parse_experiment_bad_config_raises(over: dict, match: str) -> None:
    with pytest.raises(X.ExperimentConfigError, match=match):
        X.parse_experiment(_cfg(**over))


def test_parse_experiment_yaml_boolean_prefix_raises() -> None:
    raw = _cfg(regime="real", prefixes=["generic", True], verifiers=["lr"])
    with pytest.raises(X.ExperimentConfigError, match="prefixes: True"):
        X.parse_experiment(raw)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"verifiers": ["lr"]}, "binomial verifiers"),
        ({"rounds": [8, 0, 0], "verifiers": ["binomial_db"]}, "iff n_P"),
        ({"rounds": [2, 3, 19]}, "invalid rounds"),
        ({"codeword": "3x16"}, "take no codeword"),
        ({"sampler": "tilt"}, "tilts are required"),
        ({"weightings": ["weighted"]}, "calibration is required"),
        ({"scan": True}, "scan and hmm need"),
        ({"org_mode": "token"}, "org_mode"),
    ],
)
def test_parse_experiment_bad_tournament_arm_raises(
    over: dict, match: str
) -> None:
    raw = _cfg(sampler="tournament", rounds=[2, 3, 20], codeword=None)
    raw.pop("verifiers")
    raw.update(over)
    with pytest.raises(X.ExperimentConfigError, match=match):
        X.parse_experiment(raw)


def test_parse_experiment_tournament_defaults_binomial_db() -> None:
    raw = _cfg(sampler="tournament", rounds=[2, 3, 20], codeword=None)
    raw.pop("verifiers")
    (arm,) = X.parse_experiment(raw).arms
    assert arm.verifiers == ("binomial_db",) and arm.codewords == ()
    raw["rounds"] = [8, 0, 0]
    assert X.parse_experiment(raw).arms[0].verifiers == ()


def test_parse_experiment_tilt_needs_targets_and_calibration() -> None:
    raw = _cfg(
        sampler="tilt",
        rounds=[2, 3, 20],
        codeword=None,
        verifiers=None,
        tilts=["weak", "strong"],
        calibration={"trials": 10, "n": 50},
        tilt_targets={"weak": 1.1, "default": 1.7},
    )
    with pytest.raises(X.ExperimentConfigError, match="strong tilt"):
        X.parse_experiment(raw)
    raw["tilt_strong_factor"] = 2.0
    exp = X.parse_experiment(raw)
    assert dict(exp.tilt_targets) == {"weak": 1.1, "default": 1.7}
    raw["tilt_targets"] = {"weak": 0.9, "default": 1.7}
    with pytest.raises(X.ExperimentConfigError, match="ratios > 1"):
        X.parse_experiment(raw)


def test_parse_experiment_arms_override_base_keys() -> None:
    raw = _cfg(
        lengths=None,
        arms=[
            {"name": "short", "lengths": [10], "trials_per_cell": 5},
            {"name": "split", "compositions": ["O75+H60+O75"]},
        ],
    )
    exp = X.parse_experiment(raw)
    short, split = exp.arms
    assert (short.lengths, short.trials_per_cell) == ((10,), 5)
    assert split.compositions == ("O75+H60+O75",)
    assert split.trials_per_cell == 200
    assert exp.arm("split") is split
    with pytest.raises(KeyError):
        exp.arm("nope")


def test_parse_experiment_free_form_blocks_round_trip() -> None:
    gen = {"max_new_tokens": 200, "arms": {"ppw": {"sampler": "ppw"}}}
    exp = X.parse_experiment(
        _cfg(regime="real", generation=gen, options={"a": [1, 2]})
    )
    assert exp.generation == gen and exp.options == {"a": [1, 2]}
    d = X.to_dict(exp)
    assert json.loads(json.dumps(d)) == d
    assert d["arms"][0]["paired"] == sorted(X.DEFAULT_PAIRED)


@pytest.mark.parametrize(
    ("spec", "parts"),
    [
        ("O100", (("O", 100),)),
        ("O75+H60+O75", (("O", 75), ("H", 60), ("O", 75))),
        ("C1+E2+F3", (("C", 1), ("E", 2), ("F", 3))),
    ],
)
def test_parse_composition_valid(spec: str, parts: tuple) -> None:
    assert X.parse_composition(spec) == parts
    assert X.composition_length(spec) == sum(n for _, n in parts)


@pytest.mark.parametrize("spec", ["", "O", "O0", "o10", "O10+", "Z5", 5])
def test_parse_composition_invalid_raises(spec: object) -> None:
    with pytest.raises(X.ExperimentConfigError):
        X.parse_composition(spec)


@pytest.mark.parametrize("n", [0, 1, 7, 200, 1000, 1201])
@pytest.mark.parametrize("k", [1, 3, 8, 16])
def test_shard_range_partitions_trials_exactly(n: int, k: int) -> None:
    ranges = [X.shard_range(n, s, k) for s in range(k)]
    flat = [i for r in ranges for i in r]
    assert flat == list(range(n))
    sizes = [len(r) for r in ranges]
    assert max(sizes) - min(sizes) <= 1
    assert all(r.step == 1 for r in ranges)


@pytest.mark.parametrize(
    ("n", "s", "k"), [(10, 3, 3), (10, -1, 3), (10, 0, 0), (-1, 0, 1)]
)
def test_shard_range_invalid_raises(n: int, s: int, k: int) -> None:
    with pytest.raises(X.ExperimentConfigError):
        X.shard_range(n, s, k)


def test_trial_seed_matches_blake2b_of_canonical_json() -> None:
    cell = {"n": 50, "arm": "main"}
    msg = '["rs","E01",{"arm":"main","n":50},7]'
    want = hashlib.blake2b(
        msg.encode(), digest_size=8, person=b"ppw1.trial"
    ).digest()
    assert X.trial_seed("rs", "E01", cell, 7) == int.from_bytes(want, "little")


def test_trial_seed_deterministic_and_sensitive_to_every_input() -> None:
    cell = {"arm": "main", "n": 50}
    s0 = X.trial_seed("rs", "E01", cell, 0)
    assert s0 == X.trial_seed("rs", "E01", {"n": 50, "arm": "main"}, 0)
    others = {
        X.trial_seed("rs2", "E01", cell, 0),
        X.trial_seed("rs", "E02", cell, 0),
        X.trial_seed("rs", "E01", {**cell, "n": 75}, 0),
        X.trial_seed("rs", "E01", cell, 1),
    }
    assert s0 not in others and len(others) == 4
    a = X.trial_rng("rs", "E01", cell, 3).integers(0, 2**63, size=4)
    b = X.trial_rng("rs", "E01", cell, 3).integers(0, 2**63, size=4)
    np.testing.assert_array_equal(a, b)


def test_keyset_of_cycles_mod_keysets() -> None:
    assert [X.keyset_of(i, 20) for i in (0, 19, 20, 41)] == [0, 19, 0, 1]


def test_master_secret_is_32_bytes_and_seed_specific() -> None:
    assert len(X.master_secret(0)) == 32
    assert X.master_secret(0) != X.master_secret(1)


def test_cells_e01_pairs_verifiers_on_one_text_per_n() -> None:
    exp = X.parse_experiment(_cfg())
    cells = X.cells(exp)
    assert len(cells) == 12
    assert cells[0].factors == {
        "arm": "main",
        "codeword": "3x16",
        "h": 2,
        "composition": "O50",
        "n": 50,
        "verifier": "text",
        "mode": "whole",
        "org_mode": "shared",
    }
    units = X.generation_units(exp)
    assert [u.gen_dict["n"] for u in units] == [50, 75, 100]
    assert all(
        [c.factors["verifier"] for c in u.cells] == list(BASE["verifiers"])
        for u in units
    )
    assert "verifier" not in units[0].gen_dict


def test_cells_paired_codeword_shares_generation_key() -> None:
    exp = X.parse_experiment(
        _cfg(codeword=["4x12", "3x16"], paired=["codeword"], lengths=[75])
    )
    (unit,) = X.generation_units(exp)
    assert "codeword" not in unit.gen_dict
    assert {c.factors["codeword"] for c in unit.cells} == {"4x12", "3x16"}


def test_cells_edits_and_compositions_axes() -> None:
    exp = X.parse_experiment(
        _cfg(
            lengths=None,
            compositions=["O100+E100", "F200"],
            verifiers=["lr"],
            scan=True,
            hmm=True,
            h=[1, 2],
        )
    )
    units = X.generation_units(exp)
    assert len(units) == 4 and all(len(u.cells) == 2 for u in units)
    assert units[0].gen_dict["n"] == 200
    exp = X.parse_experiment(
        _cfg(edits={"kind": "token", "rates": [0, 0.1]}, verifiers=["lr"])
    )
    unit = X.generation_units(exp)[0]
    assert [c.factors["edit_rate"] for c in unit.cells] == [0.0, 0.1]


def test_cells_tournament_class_banks_axis() -> None:
    raw = _cfg(
        sampler="tournament",
        rounds=[2, 3, 20],
        codeword=None,
        verifiers=["binomial_db", "binomial_blind"],
        class_banks={"prose": ["C1", "C2"], "code": ["C7"]},
        lengths=[100],
    )
    exp = X.parse_experiment(raw)
    (arm,) = exp.arms
    assert arm.classes_of("code") == ("C7",) and arm.classes_of(None) is None
    units = X.generation_units(exp)
    assert [u.gen_dict["bank_class"] for u in units] == ["prose", "code"]
    assert units[0].gen_dict["rounds"] == "2/3/20"
    assert "codeword" not in units[0].gen_dict


@pytest.mark.parametrize("exp_id", REPLAY_IDS)
def test_shipped_replay_configs_parse(exp_id: str) -> None:
    raw = yaml.safe_load((CONFIG_DIR / f"{exp_id}.yaml").read_text())
    exp = X.parse_experiment(raw)
    assert exp.experiment == exp_id and exp.regime == "replay"
    assert X.generation_units(exp)


# --- real-regime keys (shared schema of realgen, score, realverify) ----------


def test_parse_experiment_real_keys_and_whole_messages() -> None:
    raw = _cfg(
        regime="real",
        verifiers=["lr"],
        lengths=[],
        prefixes=["generic"],
        generations="E03",
        scopes=["session"],
        tournament={"n_P": 20, "n_O": 3, "n_A": 2},
        analyses=["entropy", "match_win"],
        openings=50,
    )
    exp = X.parse_experiment(raw)
    assert exp.generations == "E03" and exp.scopes == ("session",)
    assert exp.tournament == (2, 3, 20) and exp.openings == 50
    assert exp.analyses == ("entropy", "match_win")
    assert exp.arms[0].lengths == ()
    assert all("n" not in c.factors for c in X.cells(exp))
    plain = X.parse_experiment(_cfg(regime="real", verifiers=["lr"]))
    assert (plain.generations, plain.tournament, plain.openings) == (
        None,
        None,
        None,
    )
    assert plain.scopes == () and plain.analyses == ()


@pytest.mark.parametrize(
    ("over", "match"),
    [
        (
            {"regime": "replay", "verifiers": ["lr", "text"], "openings": 5},
            "real-regime keys",
        ),
        ({"generations": "X3"}, "experiment id"),
        ({"scopes": ["dialogue"]}, "scopes"),
        ({"analyses": ["perplexity"]}, "analyses"),
        ({"tournament": {"n_A": 2, "n_O": 3}}, "n_A, n_O, n_P"),
        ({"tournament": {"n_A": 0, "n_O": 0, "n_P": 0}}, "invalid tournament"),
        ({"openings": 0}, "openings"),
    ],
)
def test_parse_experiment_bad_real_keys_raise(over: dict, match: str) -> None:
    raw = _cfg(**{"regime": "real", "verifiers": ["lr"], **over})
    with pytest.raises(X.ExperimentConfigError, match=match):
        X.parse_experiment(raw)
