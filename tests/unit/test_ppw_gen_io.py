from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from transformers import Qwen2Config

import pipelines.ppw_realgen as rg
import scripts.ppw_realgen as rg_script
from senior_design_ai_safety import ppw_gen_io as gio
from senior_design_ai_safety import ppw_hf_io as io
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.ppw import realeval as RE
from senior_design_ai_safety.ppw import sampler, tilt, tournament
from senior_design_ai_safety.ppw.codeword import feistel_tables, permute
from senior_design_ai_safety.ppw.experiments import master_secret
from senior_design_ai_safety.ppw.keys import Role, keyset_keyring
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.slots import chunk_of, layer_of
from senior_design_ai_safety.ppw.tournament import (
    TournamentConfig,
    TournamentState,
)
from senior_design_ai_safety.serving_io import GpuContendedError
from senior_design_ai_safety.utils.run_io import (
    IdentityDriftError,
    sha256_file,
    write_manifest,
)
from tests.unit.test_ppw_hf_io import (
    CHATML_PREFIX,
    PAD_ROWS,
    make_entry,
    make_qwen2,
    make_tokenizer,
)

MASTER = b"\x07" * 32
CYCLE = (10, 11, 12, 13, 14)


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


@pytest.fixture(scope="module")
def qwen(tok):
    return make_qwen2(len(tok))


@pytest.fixture(scope="module")
def entry(tok, qwen) -> io.ModelEntry:
    return make_entry(tok, qwen)


class CycleLM(torch.nn.Module):
    """Deterministic LM: the next token follows the last one in `CYCLE`."""

    def __init__(self, width: int, margin: float = 60.0) -> None:
        super().__init__()
        self.config = Qwen2Config(
            vocab_size=width,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
        self.width, self.margin = width, margin
        self.register_buffer("_anchor", torch.zeros(()))

    @property
    def device(self) -> torch.device:
        return self._anchor.device

    def forward(self, input_ids: torch.Tensor, **_: Any) -> SimpleNamespace:
        logits = torch.zeros(input_ids.shape[0], 1, self.width)
        for b, x in enumerate(input_ids[:, -1].tolist()):
            nxt = (
                CYCLE[(CYCLE.index(x) + 1) % len(CYCLE)]
                if x in CYCLE
                else CYCLE[0]
            )
            logits[b, 0, nxt] = self.margin
        return SimpleNamespace(logits=logits)


@dataclass
class Capture:
    """Chooser wrapper keeping each step's probabilities of active rows."""

    inner: io.Chooser
    steps: list[dict[int, np.ndarray]] = field(default_factory=list)

    def __call__(self, probs: torch.Tensor, state: io.DecodeState):
        rows = torch.nonzero(state.active.cpu()).flatten().tolist()
        self.steps.append({r: probs[r].cpu().numpy() for r in rows})
        return self.inner(probs, state)


def _prompts(tok, entry) -> list[list[int]]:
    texts = ["write a story about the sea", "the quick brown fox", "hi"]
    return [io.render_prompt_ids(tok, entry, t) for t in texts]


def _ppw_states(params, special, roles=("recipient", "external", "colleague")):
    return [
        sampler.start_message(
            keyset_keyring(MASTER, i, Role(role)),
            params,
            1000 + 17 * i,
            np.random.default_rng(100 + i),
            nu_P=(3 * i + 1) % 2**params.k_P,
            nu_O=(5 * i + 2) % 2**params.k_O,
            special_ids=special,
        )
        for i, role in enumerate(roles)
    ]


def _tourn_states(params, special, cfg=None, n=3):
    cfg = cfg or TournamentConfig()
    return [
        TournamentState(
            keyset_keyring(MASTER, i, Role.RECIPIENT),
            params,
            cfg,
            0xA1B2C3D4 + i,
            np.random.default_rng(200 + i),
            special_ids=special,
        )
        for i in range(n)
    ]


def _run(model, entry, prompts, chooser, budgets=(6, 9, 12), seeds=(1, 2, 3)):
    cap = Capture(chooser)
    out = io.decode_batch(
        model,
        prompts,
        list(budgets),
        cap,
        list(seeds),
        entry.eos_ids,
        real_vocab_size=entry.real_vocab_size,
    )
    return out, cap


def _replay(cap: Capture, row: int, step_fn) -> list[int]:
    return [step_fn(d[row]) for d in cap.steps if row in d]


# --- PPW chooser ------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "skip"),
    [
        (PPWParams(), True),
        (PPWParams(K=4, width=12), True),
        (PPWParams(h=1), True),
        (PPWParams(shares=(0.2, 0.2, 0.6), k_P=4), True),
        (PPWParams(), False),
    ],
)
def test_ppw_chooser_matches_numpy_reference_loop(
    tok, qwen, entry, params, skip
) -> None:
    special = frozenset(tok.all_special_ids)
    prompts = _prompts(tok, entry)
    states = _ppw_states(params, special)
    refs = _ppw_states(params, special)
    primed = [0] * 3
    if not skip:
        primed = [
            gio.prime_prompt_context(s, p)
            for s, p in zip(states, prompts, strict=True)
        ]
        for s, p in zip(refs, prompts, strict=True):
            gio.prime_prompt_context(s, p)
    chooser = gio.PPWChooser(states, primed)
    out, cap = _run(qwen, entry, prompts, chooser)
    for r in range(3):
        ref = _replay(cap, r, lambda p, s=refs[r]: sampler.sample_step(p, s))
        assert out.ids[r] == ref
        k = primed[r]
        assert states[r].tokens[k:] == ref
        truth = gio.ppw_truth(chooser, r, special)
        assert truth.layers == "".join(
            x or gio.PLAIN_CHAR for x in refs[r].layers[k:]
        )
    assert {
        c for r in range(3) for c in gio.ppw_truth(chooser, r, special).layers
    } >= {
        "A",
        "O",
        "P",
    }


def test_ppw_chooser_inactive_rows_untouched(tok, qwen, entry) -> None:
    special = frozenset(tok.all_special_ids)
    states = _ppw_states(PPWParams(), special)
    out, _ = _run(
        qwen, entry, _prompts(tok, entry), gio.PPWChooser(states), (2, 5, 3)
    )
    assert [len(s.tokens) for s in states] == [len(x) for x in out.ids]
    assert [len(x) for x in out.ids] == [2, 5, 3] or any(out.hit_eos)


def test_ppw_chooser_out_of_step_state_raises(tok, qwen, entry) -> None:
    states = _ppw_states(PPWParams(), frozenset())
    states[1].tokens.append(5)
    states[1].layers.append(sampler.PLAIN)
    with pytest.raises(RuntimeError, match="out of step"):
        _run(qwen, entry, _prompts(tok, entry), gio.PPWChooser(states))


def test_ppw_cycle_prompt_skip_and_dedup_respected(tok, entry) -> None:
    lm = CycleLM(len(tok) + PAD_ROWS)
    states = _ppw_states(PPWParams(), frozenset(), roles=("recipient",))
    chooser = gio.PPWChooser(states)
    batch = gio.generate(
        lm,
        _prompts(tok, entry)[:1],
        12,
        chooser,
        [0],
        entry.eos_ids,
        real_vocab_size=entry.real_vocab_size,
    )
    assert batch.ids[0] == [10, 11, 12, 13, 14] * 2 + [10, 11]
    truth = gio.ppw_truth(chooser, 0, frozenset())
    raced = [c != gio.PLAIN_CHAR for c in truth.layers]
    assert raced == [False] * 2 + [True] * 5 + [False] * 5
    assert truth.scored == tuple(raced)
    keys, p = states[0].keys, states[0].params
    for t in range(2, 7):
        ctx = batch.ids[0][t - 2 : t]
        assert truth.layers[t] == layer_of(keys.K_L, ctx, p.shares)
        want = (
            chunk_of(keys.K_P_chunk, ctx, p.K) if truth.layers[t] == "P" else -1
        )
        assert truth.chunk[t] == want
    assert batch.seconds_total >= batch.seconds_sampler > 0


def _first_ctx_keyset(tok, entry, layer: str) -> int:
    tail = _prompts(tok, entry)[0][-2:]
    for i in range(200):
        if (
            layer_of(
                keyset_keyring(MASTER, i, Role.RECIPIENT).K_L,
                tail,
                (0.25, 0.25, 0.5),
            )
            == layer
        ):
            return i
    raise AssertionError("no key set found")


def test_ppw_skip_off_forces_same_first_token_for_a_layer(
    tok, qwen, entry
) -> None:
    i = _first_ctx_keyset(tok, entry, "A")
    prompt = _prompts(tok, entry)[0]
    firsts, layers = [], []
    for skip in (False, True):
        states = [
            sampler.start_message(
                keyset_keyring(MASTER, i, role),
                PPWParams(),
                addr,
                np.random.default_rng(seed),
                nu_P=nu,
                nu_O=nu % 16,
            )
            for role, addr, nu, seed in (
                (Role.RECIPIENT, 11, 1, 5),
                (Role.EXTERNAL, 99, 200, 6),
            )
        ]
        primed = (
            [0, 0]
            if skip
            else [gio.prime_prompt_context(s, prompt) for s in states]
        )
        chooser = gio.PPWChooser(states, primed)
        out, _ = _run(qwen, entry, [prompt, prompt], chooser, (1, 1), (5, 6))
        firsts.append([x[0] for x in out.ids])
        layers.append(
            [gio.ppw_truth(chooser, r, frozenset()).layers for r in range(2)]
        )
    assert firsts[0][0] == firsts[0][1]
    assert layers[0] == ["A", "A"] and layers[1] == ["-", "-"]


def test_prime_prompt_context_needs_fresh_state() -> None:
    st = _ppw_states(PPWParams(), frozenset(), roles=("recipient",))[0]
    assert gio.prime_prompt_context(st, [7, 8, 9]) == 2
    assert st.tokens == [8, 9] and st.layers == ["", ""]
    with pytest.raises(ValueError, match="fresh"):
        gio.prime_prompt_context(st, [1, 2])


# --- tournament / tilt ------------------------------------------------------


@pytest.mark.parametrize(
    "rounds", [(2, 3, 20), (0, 0, 32), (8, 0, 0), (4, 4, 12)]
)
def test_round_bits_torch_equals_numpy_round_bits(rounds) -> None:
    cfg = TournamentConfig(*rounds)
    st = _tourn_states(PPWParams(), frozenset(), cfg, n=1)[0]
    ids = np.array([0, 1, 7, 300, 151664, 2**31 + 5], dtype=np.int64)
    for ctx in ((1, 2), (151000, 3)):
        want = tournament.round_bits(
            st.keys, st.params, cfg, ctx, ids, st.address
        )
        got = gio.round_bits_torch(st, ctx, torch.from_numpy(ids))
        assert np.array_equal(got.numpy(), want.astype(bool))


def test_reweight_matches_domain_update_and_tilt() -> None:
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(40))
    g = rng.integers(0, 2, size=(25, 40)).astype(bool)
    pt, gt = torch.from_numpy(p), torch.from_numpy(g)
    np.testing.assert_allclose(
        gio.reweight(pt, gt, None).numpy(),
        tournament.tournament_update(p, g),
        rtol=1e-12,
    )
    for lam in (0.0, 0.05, 0.5):
        np.testing.assert_allclose(
            gio.reweight(pt, gt, lam).numpy(),
            tilt.tilt(p, tilt.tilt_scores(g), lam),
            rtol=1e-12,
        )
    with pytest.raises(ValueError, match="lam"):
        gio.reweight(pt, gt, -1.0)


@pytest.mark.parametrize(
    ("lam", "skip"), [(None, True), (0.3, True), (None, False)]
)
def test_tournament_chooser_matches_numpy_reference(
    tok, qwen, entry, lam, skip
):
    special = frozenset(tok.all_special_ids)
    prompts = _prompts(tok, entry)
    states = _tourn_states(PPWParams(), special)
    refs = _tourn_states(PPWParams(), special)
    primed = [0] * 3
    if not skip:
        primed = [
            gio.prime_prompt_context(s, p)
            for s, p in zip(states, prompts, strict=True)
        ]
        for s, p in zip(refs, prompts, strict=True):
            gio.prime_prompt_context(s, p)
    chooser = gio.TournamentChooser(states, lam, primed)
    out, cap = _run(qwen, entry, prompts, chooser)

    def step(p, s):
        if lam is None:
            return tournament.sample_step(p, s)
        return tilt.sample_step(p, s, lam)

    for r in range(3):
        assert out.ids[r] == _replay(cap, r, lambda p, s=refs[r]: step(p, s))
        truth = gio.tournament_truth(chooser, r, special)
        k = primed[r]
        assert truth.layers == "".join(
            gio.ROUNDS_CHAR if e else gio.PLAIN_CHAR
            for e in refs[r].embedded[k:]
        )
        assert set(truth.chunk) == {-1}
    if skip:
        assert all(
            gio.tournament_truth(chooser, r, special).layers[:2] == "--"
            for r in range(3)
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_choosers_on_cuda_match_numpy_reference(tok, entry) -> None:
    model = make_qwen2(len(tok)).to("cuda")
    special = frozenset(tok.all_special_ids)
    prompts = _prompts(tok, entry)
    states, refs = (_ppw_states(PPWParams(), special) for _ in range(2))
    out, cap = _run(model, entry, prompts, gio.PPWChooser(states))
    for r in range(3):
        step = lambda p, s=refs[r]: sampler.sample_step(p, s)  # noqa: E731
        assert out.ids[r] == _replay(cap, r, step)
    states, refs = (_tourn_states(PPWParams(), special) for _ in range(2))
    out, cap = _run(model, entry, prompts, gio.TournamentChooser(states))
    for r in range(3):
        step = lambda p, s=refs[r]: tournament.sample_step(p, s)  # noqa: E731
        assert out.ids[r] == _replay(cap, r, step)


# --- plain, stats, dialogues ------------------------------------------------


def test_plain_chooser_deterministic_per_seed(tok, qwen, entry) -> None:
    prompts = _prompts(tok, entry)

    def go(seeds):
        return gio.generate(
            qwen,
            prompts,
            10,
            io.multinomial_chooser,
            seeds,
            entry.eos_ids,
            real_vocab_size=entry.real_vocab_size,
        )

    a, b, c = go([1, 2, 3]), go([1, 2, 3]), go([4, 5, 6])
    assert a.ids == b.ids and a.entropy == b.entropy
    assert a.ids != c.ids
    for ids, h, s2 in zip(a.ids, a.entropy, a.sum_p2, strict=True):
        assert len(ids) == len(h) == len(s2)
        assert all(0 < x <= 1 for x in s2) and all(x > 0 for x in h)


def test_stats_recorder_hand_values_and_truncation_raises() -> None:
    rec = gio.StatsRecorder(2)
    probs = torch.tensor([[0.5, 0.5], [0.9, 0.1]], dtype=torch.float64)
    rec(0, torch.tensor([1]), probs[1:], torch.tensor([0]))
    assert rec.entropy == [
        [],
        [pytest.approx(-(0.9 * math.log(0.9) + 0.1 * math.log(0.1)))],
    ]
    assert rec.sum_p2[1] == [pytest.approx(0.82)]
    with pytest.raises(FloatingPointError, match="untruncated"):
        rec(
            1,
            torch.tensor([0]),
            torch.tensor([[1.0, 0.0]], dtype=torch.float64),
            torch.tensor([0]),
        )
    with pytest.raises(FloatingPointError, match="untruncated"):
        rec(1, torch.tensor([0]), probs[:1].float(), torch.tensor([0]))


def _dialogue(tok, entry, scope: str):
    lm = CycleLM(len(tok) + PAD_ROWS)
    params = PPWParams(nonce_scope=scope)
    keys = keyset_keyring(MASTER, 0, Role.RECIPIENT)
    session = (
        sampler.new_session(params, nu_P=9, nu_O=3)
        if scope == "session"
        else None
    )
    choosers = []

    def start_turn(turn, prompt_ids):
        kw = {"session": session} if session else {"nu_P": 9, "nu_O": 3}
        st = sampler.start_message(
            keys, params, 42, np.random.default_rng(turn), **kw
        )
        choosers.append(gio.PPWChooser([st]))
        return choosers[-1], [turn]

    turns = gio.generate_dialogues(
        lm, tok, entry, [["tell a story", "continue"]], 9, start_turn
    )
    return turns, choosers


def test_generate_dialogues_session_scope_keeps_seen_across_turns(tok, entry):
    turns, choosers = _dialogue(tok, entry, "session")
    layers = [gio.ppw_truth(c, 0, frozenset()).layers for c in choosers]
    assert sum(c != "-" for c in layers[0]) == 5
    assert layers[1] == "-" * 9
    assert choosers[1].states[0].seen is choosers[0].states[0].seen
    assert choosers[1].states[0].nu_P == choosers[0].states[0].nu_P == 9
    assert gio.ppw_truth(choosers[1], 0, frozenset()).scored == (False,) * 9
    second = turns[1].prompt_ids[0]
    first_reply = io.decode_text(tok, turns[0].ids[0])
    assert second == io.render_prompt_ids(
        tok,
        entry,
        "continue",
        [
            {"role": "user", "content": "tell a story"},
            {"role": "assistant", "content": first_reply},
        ],
    )


def test_generate_dialogues_message_scope_rescores_each_turn(tok, entry):
    _, choosers = _dialogue(tok, entry, "message")
    layers = [gio.ppw_truth(c, 0, frozenset()).layers for c in choosers]
    assert [sum(c != "-" for c in x) for x in layers] == [5, 5]


def test_generate_dialogues_unequal_turns_raise(tok, entry) -> None:
    with pytest.raises(ValueError, match="same number"):
        gio.generate_dialogues(None, tok, entry, [["a"], ["b", "c"]], 3, None)


# --- round trip and parquet -------------------------------------------------


def test_roundtrip_canonical_special_and_noncanonical(tok) -> None:
    ids = tok("the quick brown fox", add_special_tokens=False)["input_ids"]
    rt = gio.roundtrip(tok, [*ids, tok.eos_token_id], {tok.eos_token_id})
    assert rt.ok and rt.first_diff == -1 and rt.retok_ids == tuple(ids)
    assert rt.text == "the quick brown fox"
    long = max(ids, key=lambda i: len(tok.convert_ids_to_tokens(i)))
    pieces = [
        tok.convert_tokens_to_ids(ch) for ch in tok.convert_ids_to_tokens(long)
    ]
    j = ids.index(long)
    split = [*ids[:j], *pieces, *ids[j + 1 :]]
    rt2 = gio.roundtrip(tok, split, set())
    assert not rt2.ok and rt2.first_diff == j and rt2.retok_ids == tuple(ids)


def _record(**over) -> gio.GenerationRecord:
    base = dict(
        gen_id="E03/tiny/ppw/3/0/0",
        experiment="E03",
        model_key="tiny",
        model_revision="0123456789abcdef0123456789abcdef01234567",
        arm="ppw",
        sampler="ppw",
        trial=3,
        member=0,
        turn_idx=0,
        session_id=None,
        condition=None,
        shard=1,
        prompt_id="C1-01",
        content_class="C1",
        sample_index=0,
        keyset=3,
        sender="recipient",
        true_record=77,
        true_address=2**32 - 1,
        nonce_P=255,
        nonce_O=15,
        codeword="4x12",
        h=2,
        k_P=8,
        shares=(0.25, 0.25, 0.5),
        nonce_scope="message",
        prompt_skip=True,
        rounds=(),
        lam=None,
        trial_seed=2**64 - 1,
        plain_seed=2**63 - 1,
        prompt_ids=(1, 2, 3),
        prompt_tail=(2, 3),
        gen_token_ids=(5, 6, 7),
        n_tokens=3,
        hit_eos=False,
        text="abc",
        retok_ids=(5, 6),
        n_observed=2,
        roundtrip_ok=False,
        roundtrip_first_diff=2,
        layers="--P",
        chunk=(-1, -1, 2),
        scored=(False, False, True),
        entropy=(0.5, 1.25, 2.0),
        sum_p2=(0.7, 0.3, 0.2),
        batch_index=0,
        batch_rows=4,
        time_total_ms=1.5,
        time_sampler_ms=0.25,
        time_stats_ms=0.125,
    )
    return gio.GenerationRecord(**{**base, **over})


TOURN = dict(nonce_P=None, nonce_O=None, rounds=(2, 3, 20))
PLAIN = dict(sender=None, true_record=None, true_address=None, **TOURN)


def test_generations_parquet_round_trip_and_realeval_parse(tmp_path) -> None:
    recs = [
        _record(),
        _record(sampler="tilt", lam=0.125, layers="-RR", **TOURN),
        _record(sampler="plain", layers="---", **PLAIN),
        _record(
            gen_token_ids=(),
            n_tokens=0,
            layers="",
            chunk=(),
            scored=(),
            entropy=(),
            sum_p2=(),
            session_id="E14/tiny/s/3",
            turn_idx=2,
        ),
    ]
    path = gio.write_generations(tmp_path / "g.parquet", recs)
    assert gio.read_generations(path) == recs
    empty = gio.write_generations(tmp_path / "e.parquet", [])
    assert gio.read_generations(empty) == []
    rows = [json.loads(json.dumps(dataclasses.asdict(r))) for r in recs]
    parsed = RE.parse_generation(rows[0])
    assert parsed.gen_token_ids == (5, 6, 7) and parsed.sender == "recipient"
    assert RE.parse_generation(rows[2]).sender is None
    assert RE.parse_generation(rows[3]).unit == "E14/tiny/s/3"


def test_read_generations_foreign_schema_raises(tmp_path) -> None:
    pq.write_table(pa.table({"x": [1]}), tmp_path / "x.parquet")
    with pytest.raises(ValueError, match="format"):
        gio.read_generations(tmp_path / "x.parquet")


@pytest.mark.parametrize(
    "over",
    [
        {"n_tokens": 4},
        {"layers": "--"},
        {"chunk": (1,)},
        {"n_observed": 3},
        {"layers": "--X"},
        {"sender": None},
        {"nonce_P": None},
        {"sampler": "tournament"},
        {"sampler": "plain", "sender": None},
    ],
)
def test_generation_record_inconsistent_fields_raise(over) -> None:
    with pytest.raises(ValueError, match="disagree"):
        _record(**over)


# --- pipeline: config, planning ---------------------------------------------


def test_repo_experiment_configs_resolve_with_a13_counts() -> None:
    want = {
        ("E03", "ppw"): (210, 1),
        ("E03", "ppw_agent_ext"): (70, 1),
        ("E04", "ppw60"): (210, 1),
        ("E05", "plain"): (210, 1),
        ("E08", "ppw_h1"): (210, 1),
        ("E12", "same_record"): (70, 2),
        ("E12", "same_record_noskip"): (1400, 2),
        ("E13", "ppw"): (90, 1),
        ("E13q25", "ppw"): (90, 1),
        ("E14", "ppw_session"): (20, 1),
        ("E16", "unwatermarked"): (210, 1),
        ("E16", "tourn_private_only"): (70, 1),
        ("E21", "cross_user_noskip"): (70, 2),
        ("E23w", "tourn_default"): (210, 1),
        ("E25", "tourn_same_harness"): (210, 1),
        ("E25", "ppw_external"): (210, 1),
    }
    got = {}
    root = rg.ROOT / rg.EXPERIMENTS_DIR
    for e in sorted({k[0] for k in want}):
        exp, gen = rg.load_experiment(root / f"{e}.yaml", e)
        for name, raw in gen.arms.items():
            if raw.get("sampler") == "tilt":
                with pytest.raises(ConfigError, match="calibrated lam"):
                    rg.resolve_arm(exp, gen, name)
                continue
            arm = rg.resolve_arm(exp, gen, name)
            prompts, follow = rg.select_arm_prompts(gen, arm)
            msgs = rg.plan_trial(exp, arm, prompts, 0, 1)
            n = len(prompts) * arm.samples_per_prompt
            got[(e, name)] = (n, len(msgs))
            if e == "E14":
                assert len(follow) == 2 and arm.nonce_scope == "session"
            if arm.sampler == "tournament" and exp.tournament is not None:
                t = exp.tournament
                assert arm.rounds == (t.n_A, t.n_O, t.n_P)
    assert {k: got[k] for k in want} == want
    e03, g03 = rg.load_experiment(root / "E03.yaml", "E03")
    assert rg.resolve_arm(e03, g03, "ppw").params.K == 4
    e13, g13 = rg.load_experiment(root / "E13.yaml", "E13")
    assert rg.resolve_arm(e13, g13, "ppw").codeword == "3x16"


def _exp(tmp_path, gen_over=None, top_over=None):
    prompts = tmp_path / "prompts.jsonl"
    rows = [
        ("C1-01", "C1", "write a story about the sea"),
        ("C1-02", "C1", "the quick brown fox"),
        ("C2-01", "C2", "please respond"),
        ("FOLLOWUP-1", "FOLLOWUP", "continue"),
    ]
    prompts.write_text(
        "".join(
            json.dumps(
                {
                    "id": i,
                    "class": c,
                    "prompt": p,
                    "min_words": None,
                    "notes": "",
                }
            )
            + "\n"
            for i, c, p in rows
        )
    )
    raw = {
        "experiment": "E99",
        "table": "test",
        "regime": "real",
        "trials_per_cell": 4,
        "codeword": "3x16",
        "shares": [0.25, 0.25, 0.5],
        "k_P": 8,
        "h": 2,
        "N": 1000,
        "keysets": 2,
        "verifiers": ["lr"],
        "prefixes": ["generic"],
        "lengths": [2, 4],
        "models": ["tiny"],
        "seed": 7,
        "openings": 3,
        "tournament": {"n_A": 2, "n_O": 3, "n_P": 20},
        "generation": {
            "models_file": str(tmp_path / "models.yaml"),
            "prompts_file": str(prompts),
            "prompts_sha256": sha256_file(prompts),
            "classes": ["C1", "C2"],
            "samples_per_prompt": 2,
            "max_new_tokens": 5,
            "batch_size": 4,
            "arms": {
                "ppw": {"sampler": "ppw"},
                "plain": {"sampler": "plain"},
                "tourn_pairs": {
                    "sampler": "tournament",
                    "design": "pairs",
                    "pair": "same_record",
                    "prompt_skip": False,
                },
                "tilt": {"sampler": "tilt", "lam": 0.4},
                "tilt_cal": {"sampler": "tilt", "tilt": "weak", "lam": None},
                "dialogue": {
                    "sampler": "ppw",
                    "design": "dialogue",
                    "nonce_scope": "session",
                    "prompt_ids": ["C2-01", "C1-01"],
                    "followups": ["FOLLOWUP-1"],
                    "samples_per_prompt": 1,
                },
                "harness": {"sampler": "ppw", "sender_class": "same_harness"},
                "cross": {
                    "sampler": "ppw",
                    "design": "pairs",
                    "pair": "cross_user",
                },
                "block": {
                    "sampler": "plain",
                    "design": "pairs",
                    "pair": "unwatermarked",
                    "keyset_mode": "block",
                },
            },
            **(gen_over or {}),
        },
        **(top_over or {}),
    }
    path = tmp_path / "exp" / "E99.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(raw))
    return rg.load_experiment(path, "E99")


@pytest.mark.parametrize(
    ("arm", "match"),
    [
        ({"sampler": "ppw", "pair": "same_record"}, "pair"),
        (
            {"sampler": "ppw", "design": "pairs", "pair": "unwatermarked"},
            "plain",
        ),
        ({"sampler": "tilt"}, "calibrated lam"),
        ({"sampler": "ppw", "lam": 0.2}, "calibrated lam"),
        ({"sampler": "plain", "prompt_skip": False}, "skip"),
        ({"sampler": "ppw", "nonce_scope": "session"}, "dialogue"),
        ({"sampler": "ppw", "codeword": "6x8"}, "codeword"),
        ({"sampler": "ppw", "sender_class": "cousin"}, "sender_class"),
        ({"sampler": "plain", "sender_class": "external"}, "sender_class"),
        ({"sampler": "tournament", "rounds": [0, 0, 32]}, "!= the experiment"),
        ({"sampler": "ppw", "rounds": [2, 3, 20]}, "rounds"),
        ({"sampler": "ppw", "colour": 1}, "unknown"),
        ({"sampler": "ppw", "shares": [0.5, 0.5, 0.5]}, "sum"),
    ],
)
def test_resolve_arm_invalid_raises(tmp_path, arm, match) -> None:
    exp, gen = _exp(tmp_path, {"arms": {"bad": arm}})
    with pytest.raises(ConfigError, match=match):
        rg.resolve_arm(exp, gen, "bad")


def test_resolve_arm_tournament_without_experiment_rounds(tmp_path) -> None:
    exp, gen = _exp(
        tmp_path,
        {"arms": {"t": {"sampler": "tournament"}}},
        {"tournament": None},
    )
    with pytest.raises(ConfigError, match="rounds"):
        rg.resolve_arm(exp, gen, "t")
    exp, gen = _exp(
        tmp_path,
        {"arms": {"t": {"sampler": "tournament", "rounds": [1, 1, 4]}}},
        {"tournament": None},
    )
    assert rg.resolve_arm(exp, gen, "t").rounds == (1, 1, 4)


def test_load_experiment_contract_errors(tmp_path) -> None:
    exp, gen = _exp(tmp_path)
    path = tmp_path / "exp" / "E99.yaml"
    with pytest.raises(ConfigError, match="E98"):
        rg.load_experiment(path, "E98")
    raw = yaml.safe_load(path.read_text())
    raw["generation"]["typo_key"] = 1
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="typo_key"):
        rg.load_experiment(path, "E99")
    raw["regime"] = "replay"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="replay arms"):
        rg.load_experiment(path, "E99")
    with pytest.raises(ConfigError, match="unknown arm"):
        rg.resolve_arm(exp, gen, "nope")


def test_plan_trial_draw_structure(tmp_path) -> None:
    exp, gen = _exp(tmp_path)
    prompts = rg.select_arm_prompts(gen, rg.resolve_arm(exp, gen, "ppw"))[0]
    same = rg.resolve_arm(exp, gen, "tourn_pairs")
    a, b = rg.plan_trial(exp, same, prompts, 4, 99)
    assert a.record == b.record and (a.sender, b.sender) == ("recipient",) * 2
    assert a.nu_P is None and a.seeds != b.seeds
    assert a.prompt.id == prompts[1].id == b.prompt.id
    assert rg.plan_trial(exp, same, prompts, 4, 99) == [a, b]
    assert rg.plan_trial(exp, same, prompts, 4, 98) != [a, b]
    assert a.sample_index == 1 and a.keyset == 0
    cross = rg.resolve_arm(exp, gen, "cross")
    x, y = rg.plan_trial(exp, cross, prompts, 1, 5)
    assert (x.sender, y.sender) == ("recipient", "colleague") and x.keyset == 1
    assert (
        x.nu_P is not None and y.nu_O is not None and cross.condition == "cross"
    )
    block = rg.resolve_arm(exp, gen, "block")
    plain = rg.plan_trial(exp, block, prompts, 4, 5)
    assert [(m.sender, m.record, m.nu_P, m.keyset) for m in plain] == [
        (None, None, None, 1)
    ] * 2
    dia = rg.resolve_arm(exp, gen, "dialogue")
    (d,) = rg.plan_trial(exp, dia, rg.select_arm_prompts(gen, dia)[0], 0, 3)
    assert len(d.seeds) == 2 and d.prompt.id == "C2-01"


def test_plan_trial_e25_classes_follow_realeval_rows(tmp_path) -> None:
    root = rg.ROOT / rg.EXPERIMENTS_DIR
    exp, gen = rg.load_experiment(root / "E25.yaml", "E25")
    prompts = None
    for name in gen.arms:
        arm = rg.resolve_arm(exp, gen, name)
        prompts = prompts or rg.select_arm_prompts(gen, arm)[0]
        assert arm.condition == arm.sender_class
        for i in range(20):
            (m,) = rg.plan_trial(exp, arm, prompts, i, 1000 + i)
            assert m.sender == RE.CLASS_SENDER[RE.SenderClass(arm.condition)]
            if arm.sender_class in ("same_harness", "same_project"):
                rel = RE.row_relationship(m.record)
                assert (
                    rel == RE.TRUE_RELATIONSHIP[RE.SenderClass(arm.condition)]
                )


# --- replay-calibrated tilt lambda (plan R4) ---------------------------------

E20_CAL = {
    "experiment": "E20",
    "table": "test",
    "regime": "replay",
    "sampler": "tilt",
    "rounds": [2, 3, 20],
    "tilts": ["weak", "default", "strong"],
    "tilt_targets": {"weak": 1.12, "default": 1.72},
    "tilt_strong_factor": 2.0,
    "calibration": {"trials": 2, "n": 10},
    "lengths": [10],
    "trials_per_cell": 2,
}
REV = "0123456789abcdef0123456789abcdef01234567"


def _replay_cell(run_dir: Path, shard: int, lams: dict, bank: dict) -> Path:
    d = run_dir / "replay-tilt" / f"experiment-E20_shard-{shard}"
    d.mkdir(parents=True)
    (d / "cell.yaml").write_text(
        yaml.safe_dump({"params": {"experiment": "E20", "shard": shard}})
    )
    (d / "metrics.json").write_text(
        json.dumps({"calibration": {"main": {"lambda": lams}}, "bank": bank})
    )
    cfg = SimpleNamespace(
        project="p",
        run_set_id="r",
        stage="replay-tilt",
        cell_id=d.name,
        code_sha="deadbeef",
    )
    write_manifest(d, cfg, {"x": 1}, [d / "metrics.json"])
    return d


@pytest.fixture
def cal(tmp_path):
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir(exist_ok=True)
    (exp_dir / "E20.yaml").write_text(yaml.safe_dump(E20_CAL))
    run_dir = tmp_path / "runs" / "rs"
    entry = SimpleNamespace(hub_id="local/tiny", revision=REV)
    bank = {"hub_id": entry.hub_id, "revision": REV}
    lams = {"weak": 0.15, "default": 0.3, "strong": 0.6}
    for shard in (0, 1):
        _replay_cell(run_dir, shard, lams, bank)
    src = {"stage": "replay-tilt", "experiment": "E20", "arm": "main"}
    return run_dir, exp_dir, entry, src


def test_calibrated_lam_reads_agreeing_replay_cells(cal) -> None:
    run_dir, exp_dir, entry, src = cal
    lam, prov = rg.calibrated_lam(
        run_dir, src, "default", (2, 3, 20), entry, exp_dir
    )
    assert lam == 0.3 and prov["tilt"] == "default"
    assert len(prov["metrics_sha256"]) == 2
    assert prov["experiment_sha256"] == sha256_file(exp_dir / "E20.yaml")


@pytest.mark.parametrize(
    ("tilt", "rounds", "match"),
    [
        ("medium", (2, 3, 20), "tilt in"),
        ("weak", (0, 0, 32), "do not calibrate"),
    ],
)
def test_calibrated_lam_bad_target_or_rounds_raise(
    cal, tilt, rounds, match
) -> None:
    run_dir, exp_dir, entry, src = cal
    with pytest.raises(ConfigError, match=match):
        rg.calibrated_lam(run_dir, src, tilt, rounds, entry, exp_dir)


def test_calibrated_lam_disagreeing_or_foreign_cells_raise(cal) -> None:
    run_dir, exp_dir, entry, src = cal
    bank = {"hub_id": entry.hub_id, "revision": REV}
    _replay_cell(run_dir, 2, {"weak": 0.2}, bank)
    with pytest.raises(ConfigError, match="disagree"):
        rg.calibrated_lam(run_dir, src, "weak", (2, 3, 20), entry, exp_dir)
    other = SimpleNamespace(hub_id="local/other", revision=REV)
    with pytest.raises(ConfigError, match="calibrated on"):
        rg.calibrated_lam(run_dir, src, "weak", (2, 3, 20), other, exp_dir)
    with pytest.raises(ConfigError, match="no replay-x cell"):
        rg.calibrated_lam(
            run_dir,
            {**src, "stage": "replay-x"},
            "weak",
            (2, 3, 20),
            entry,
            exp_dir,
        )


# --- pipeline end to end (CPU, tiny model) ----------------------------------


@pytest.fixture
def cell(tmp_path, monkeypatch, tok, qwen):
    exp, gen = _exp(tmp_path)
    spec = {
        "hub_id": "local/tiny",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "dtype": "float32",
        "attn_implementation": "sdpa",
        "real_vocab_size": len(tok),
        "logit_width": len(tok) + PAD_ROWS,
        "eos_ids": [tok.eos_token_id],
        "bos_count": 0,
        "template_kwargs": {},
        "chat_prefix": CHATML_PREFIX,
    }
    (tmp_path / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "generic_user": "Please respond to my request.",
                "models": {"tiny": spec},
            }
        )
    )
    loads = []

    def fake_load(entry, device):
        loads.append(device)
        io.check_loaded(entry, qwen, tok)
        return qwen, tok

    monkeypatch.setattr(io, "load_model", fake_load)

    def make(arm: str, **over) -> CellConfig:
        return CellConfig(
            run_set_id="20261007_ppw-repl_smoke0",
            project="senior-design-ai-safety",
            stage="realgen",
            cell_id=f"E99-{arm}",
            code_sha="deadbeef",
            params={
                "experiment": "E99",
                "experiments_dir": str(tmp_path / "exp"),
                "model_key": "tiny",
                "arm": arm,
                "shard": 0,
                "num_shards": 1,
                "device": "cpu",
                **over,
            },
            paths=Paths(tmp_path / "nfs" / arm, None),
        )

    return exp, gen, make, loads


@pytest.mark.parametrize(
    ("arm", "n_msgs", "sampler"),
    [
        ("ppw", 6, "ppw"),
        ("plain", 6, "plain"),
        ("tourn_pairs", 12, "tournament"),
        ("tilt", 6, "tilt"),
        ("dialogue", 4, "ppw"),
        ("harness", 6, "ppw"),
    ],
)
def test_run_end_to_end_writes_generations_metrics_manifest(
    cell, arm, n_msgs, sampler
) -> None:
    _, gen, make, loads = cell
    cfg = make(arm)
    rg.run(cfg)
    nfs = cfg.paths.cell_nfs
    recs = gio.read_generations(nfs / rg.GENERATIONS)
    assert len(recs) == n_msgs and {r.sampler for r in recs} == {sampler}
    lines = (nfs / rg.GENERATIONS_JSONL).read_text().splitlines()
    assert [json.loads(x) for x in lines] == [
        json.loads(json.dumps(dataclasses.asdict(r))) for r in recs
    ]
    if sampler != "tilt":
        parsed = [RE.parse_generation(json.loads(x)) for x in lines]
        assert len({g.gen_id for g in parsed}) == n_msgs
    man = json.loads((nfs / "manifest.json").read_text())
    assert {Path(o["path"]).name for o in man["outputs"]} == {
        rg.GENERATIONS,
        rg.GENERATIONS_JSONL,
        "metrics.json",
    }
    assert man["inputs"]["prompts_sha256"] == gen.prompts_sha256
    assert man["run_identity"]["arm"]["name"] == arm
    assert master_secret(7).hex() not in json.dumps(man)
    metrics = json.loads((nfs / "metrics.json").read_text())
    assert metrics["n_messages"] == n_msgs and metrics["gpu"] == "cpu"
    assert set(metrics["at_length"]) == {"2", "4"}
    for r in recs:
        assert 1 <= r.n_tokens <= 5 and len(r.entropy) == r.n_tokens
        assert r.prompt_tail == r.prompt_ids[-2:]
        if r.sender is not None:
            keys = keyset_keyring(master_secret(7), r.keyset, Role(r.sender))
            want = permute(feistel_tables(keys.K_R), r.true_record)
            assert r.true_address == int(want)
    if arm == "harness":
        assert {r.condition for r in recs} == {"same_harness"}
        assert all(
            RE.row_relationship(r.true_record).name == "SAME_HARNESS"
            for r in recs
        )
    if arm == "dialogue":
        order = [(r.trial, r.turn_idx) for r in recs]
        assert order == [(0, 0), (1, 0), (0, 1), (1, 1)]
        assert (
            len({(r.nonce_P, r.session_id) for r in recs if r.trial == 0}) == 1
        )
    if arm == "tourn_pairs":
        assert not any(r.prompt_skip for r in recs)
        assert all(r.layers[0] == gio.ROUNDS_CHAR for r in recs)
        assert {r.condition for r in recs} == {"tourn_pairs"}


def test_run_skips_done_cell_and_raises_on_drift(cell, tmp_path) -> None:
    *_, make, loads = cell
    rg.run(make("ppw"))
    rg.run(make("ppw"))
    assert loads == ["cpu"]
    with pytest.raises(IdentityDriftError, match="arm"):
        rg.run(make("ppw", arm_overrides={"max_new_tokens": 3}))
    _exp(tmp_path, top_over={"seed": 8})
    with pytest.raises(IdentityDriftError, match="seed"):
        rg.run(make("ppw"))


def test_run_tilt_arm_takes_replay_calibrated_lambda(cell, cal) -> None:
    *_, make, _ = cell
    run_dir, _, _, src = cal
    base = make("tilt_cal", tilt_calibration=src)
    nfs = run_dir / "realgen-e99" / "arm-tilt_cal"
    cfg = dataclasses.replace(base, paths=Paths(nfs, None))
    rg.run(cfg)
    man = json.loads((nfs / "manifest.json").read_text())
    assert man["run_identity"]["arm"]["lam"] == 0.15
    assert man["run_identity"]["arm"]["tilt"] == "weak"
    assert man["inputs"]["tilt_calibration"]["experiment"] == "E20"
    recs = gio.read_generations(nfs / rg.GENERATIONS)
    assert len(recs) == 6 and {r.lam for r in recs} == {0.15}
    with pytest.raises(ConfigError, match="calibrated lam"):
        rg.run(make("tilt_cal"))


def test_run_is_independent_of_sharding_and_batching(cell) -> None:
    *_, make, _ = cell
    full = make("ppw")
    rg.run(full)
    whole = gio.read_generations(full.paths.cell_nfs / rg.GENERATIONS)
    parts = []
    for s in range(2):
        c = make("ppw", shard=s, num_shards=2, batch_size=1)
        nfs = c.paths.cell_nfs.parent / f"s{s}"
        rg.run(dataclasses.replace(c, paths=Paths(nfs, None)))
        parts += gio.read_generations(nfs / rg.GENERATIONS)

    def key(r):
        return (r.trial, r.member, r.turn_idx)

    assert [(key(r), r.gen_token_ids, r.layers) for r in whole] == [
        (key(r), r.gen_token_ids, r.layers) for r in sorted(parts, key=key)
    ]


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"model_key": "other"}, "not in"),
        ({"arm": "nope"}, "unknown arm"),
        ({"shard": 3}, "shard"),
        ({"num_shards": 0}, "num_shards"),
    ],
)
def test_run_contract_errors(cell, over, match) -> None:
    *_, make, loads = cell
    rest = {k: v for k, v in over.items() if k != "arm"}
    with pytest.raises(ConfigError, match=match):
        rg.run(make(over.get("arm", "ppw"), **rest))
    assert not loads


def test_script_help_and_contract_error(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["ppw_realgen", "--help"])
    with pytest.raises(SystemExit) as exc:
        rg_script.main()
    assert exc.value.code == 0
    cell = tmp_path / "cell.yaml"
    cell.write_text(
        yaml.safe_dump(
            {
                "run_set_id": "20261007_ppw-repl_smoke0",
                "project": "senior-design-ai-safety",
                "stage": "realgen",
                "cell_id": "c",
                "params": {"experiment": "E03"},
            }
        )
    )
    monkeypatch.delenv("LAB_CELL_DIR_NFS", raising=False)
    monkeypatch.setattr(sys, "argv", ["ppw_realgen", "--cell", str(cell)])
    assert rg_script.main() == 2


def test_load_oom_maps_to_gpu_contended_and_script_exit_75(
    tmp_path, monkeypatch
) -> None:
    def oom(entry, device):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(io, "load_model", oom)
    with pytest.raises(GpuContendedError, match="model load"):
        rg._load(None, "cpu")

    def contended(cfg):
        raise GpuContendedError("busy")

    monkeypatch.setattr(rg, "run", contended)
    monkeypatch.setattr(rg_script, "load_config", lambda path: None)
    monkeypatch.setattr(sys, "argv", ["ppw_realgen", "--cell", "x.yaml"])
    assert rg_script.main() == 75
