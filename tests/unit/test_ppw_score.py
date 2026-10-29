"""Score (`ppw_score`) and real verification (`ppw_realverify`) on a tiny LM.

A word-level tokenizer makes `encode(decode(ids)) == ids` exact, so texts
sampled with known keys from a random 2-layer Qwen2 must verify.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import pipelines.ppw_realverify as verify
import pipelines.ppw_score as score
from senior_design_ai_safety import ppw_hf_io as io
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.evalstats import token_entropy
from senior_design_ai_safety.ppw import realeval as RE
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw import tournament as T
from senior_design_ai_safety.ppw.codeword import feistel_tables, permute
from senior_design_ai_safety.ppw.edits import unigram_from_counts
from senior_design_ai_safety.ppw.experiments import master_secret
from senior_design_ai_safety.ppw.keys import Role, keyset_keyring
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.scaling import SCORE_ARRAYS, SCORE_CONDITIONS
from senior_design_ai_safety.ppw_data_io import (
    ArtifactMismatchError,
    UnigramCounts,
    write_unigram_table,
)
from senior_design_ai_safety.utils.run_io import (
    IdentityDriftError,
    sha256_file,
    write_manifest,
)
from tests.unit.test_ppw_hf_io import (
    CHATML,
    CHATML_PREFIX,
    PAD_ROWS,
    make_qwen2,
)

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "senior-design-ai-safety"
RUN_SET = "20261007_ppw-repl_smoke0"
PREP_SET = "20261007_ppw-prep_smoke0"
MASTER = master_secret(0)  # key master of seed 0 (E03t), as realgen
REV = "0123456789abcdef0123456789abcdef01234567"
SPECIALS = ["<unk>", "<bos>", "<eos>", "<|im_start|>", "<|im_end|>"]
WORDS = [f"w{i}" for i in range(150)] + [
    "user",
    "assistant",
    "Please",
    "respond",
    "to",
    "my",
    "request.",
]
EOS = 2
P12 = PPWParams(K=4, width=12)
TCFG = T.TournamentConfig()
N_DB = 256


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def make_word_tokenizer() -> PreTrainedTokenizerFast:
    """Word-level tokenizer; decode joins words with spaces (exact)."""
    vocab = {w: i for i, w in enumerate(SPECIALS + WORDS)}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=t,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    fast.chat_template = CHATML
    return fast


def _address(role: Role, keyset: int, row: int) -> int:
    keys = keyset_keyring(MASTER, keyset, role)
    return int(permute(feistel_tables(keys.K_R), row))


def _dist(model, ids: list[int], v: int) -> np.ndarray:
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([ids])).logits[0, -1, :v]
    p = torch.softmax(logits.double(), -1).numpy().copy()
    p[: len(SPECIALS)] = 0.0
    return p / p.sum()


def _sample(model, prompt: list[int], n: int, step) -> tuple[list, list]:
    out, ent = [], []
    v = len(SPECIALS) + len(WORDS)
    for _ in range(n):
        p = _dist(model, prompt + out, v)
        ent.append(float(token_entropy(p)))
        out.append(int(step(p)))
    return out, ent


def _row(gen_id, trial, toks, ent, **over) -> dict:
    raw = {
        "gen_id": gen_id,
        "trial": trial,
        "model_key": "tiny",
        "model_revision": REV,
        "prompt_id": "C1-01",
        "content_class": "C1",
        "sampler": "ppw",
        "sender": "recipient",
        "keyset": 0,
        "true_record": 7,
        "nonce_P": 5,
        "nonce_O": 1,
        "gen_token_ids": [*toks, EOS],
        "entropy": [*ent, 0.0],
    }
    return {**raw, **over}


def _cfg(stage: str, cell_id: str, params: dict, nfs: Path) -> CellConfig:
    return CellConfig(
        run_set_id=RUN_SET,
        project=PROJECT,
        stage=stage,
        cell_id=cell_id,
        code_sha="deadbeef",
        params=params,
        paths=Paths(nfs, None),
    )


def _cell_dir(run_dir: Path, stage: str, exp: str, shard: int = 0) -> Path:
    d = run_dir / stage / f"experiment-{exp}_shard-{shard}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "cell.yaml").write_text(
        yaml.safe_dump({"params": {"experiment": exp, "shard": shard}})
    )
    return d


def _write_realgen(run_dir: Path, exp: str, rows: list[dict]) -> Path:
    d = _cell_dir(run_dir, "realgen", exp)
    verify.write_jsonl(d / verify.GEN_FILE, rows)
    write_manifest(
        d,
        _cfg("realgen", d.name, {}, d),
        {"x": 1},
        [d / verify.GEN_FILE],
    )
    return d


EXPERIMENTS = {
    "E03t": {
        "codeword": "4x12",
        "verifiers": ["text", "lr"],
        "lengths": [50, 150],
        "prefixes": ["generic", "true"],
        "edits": {"kind": "word", "rates": [0.0, 0.2]},
        "analyses": ["entropy"],
    },
    "E06t": {
        "codeword": "4x12",
        "generations": "E03t",
        "seed": 5,  # keys must come from the generating E03t (seed 0)
        "verifiers": ["dual"],
        "lengths": [150],
        "prefixes": ["true"],
        "analyses": ["match_win"],
    },
    "E14t": {
        "codeword": "4x12",
        "verifiers": ["lr"],
        "lengths": [],
        "prefixes": ["generic"],
        "scopes": ["session", "message"],
    },
    "E25t": {
        "codeword": "4x12",
        "verifiers": [],
        "lengths": [120],
        "prefixes": [],
        "tournament": {"n_A": 2, "n_O": 3, "n_P": 20},
        "analyses": ["relationship"],
    },
    "E12t": {
        "codeword": "4x12",
        "verifiers": [],
        "lengths": [],
        "prefixes": [],
        "analyses": ["regeneration"],
    },
}


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Iterator[dict]:
    """Run dir with realgen cells of every test experiment and the inputs."""
    root = tmp_path_factory.mktemp("ppw")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    limits = threadpool_limits(limits=1)
    mp = pytest.MonkeyPatch()
    mp.setenv("HOME", str(root / "home"))
    tok = make_word_tokenizer()
    model = make_qwen2(len(tok))
    spec = {
        "hub_id": "local/tiny-0.5B",
        "revision": REV,
        "dtype": "float32",
        "attn_implementation": "sdpa",
        "real_vocab_size": len(tok),
        "logit_width": len(tok) + PAD_ROWS,
        "eos_ids": [EOS],
        "bos_count": 0,
        "template_kwargs": {},
        "chat_prefix": CHATML_PREFIX,
    }
    registry = root / "models.yaml"
    registry.write_text(
        yaml.safe_dump(
            {
                "generic_user": "Please respond to my request.",
                "models": {"tiny": spec},
            }
        )
    )
    entry = io.model_entry(registry, "tiny")

    def fake_load_model(e, device):
        io.check_loaded(e, model, tok)
        return model, tok

    mp.setattr(score, "load_model", fake_load_model)
    mp.setattr(score, "load_tokenizer", lambda e: tok)
    prompts = root / "prompts.jsonl"
    lines = [
        {
            "id": pid,
            "class": "C1",
            "prompt": text,
            "min_words": None,
            "notes": "",
        }
        for pid, text in (("C1-01", "w1 w2 w3"), ("C1-02", "w4 w5"))
    ]
    prompts.write_text("".join(json.dumps(x) + "\n" for x in lines))
    exp_dir = root / "experiments"
    exp_dir.mkdir()
    for name, over in EXPERIMENTS.items():
        raw = {
            "experiment": name,
            "table": "test",
            "regime": "real",
            "trials_per_cell": 1,
            "N": N_DB,
            "keysets": 2,
            "models": ["tiny"],
            "seed": 0,
            **over,
        }
        (exp_dir / f"{name}.yaml").write_text(yaml.safe_dump(raw))
    prep = root / "home" / "labdata" / PROJECT / "smoke" / PREP_SET
    uni = prep / "nullprep" / "all"
    uni.mkdir(parents=True)
    words = tuple(WORDS[:150])
    write_unigram_table(
        uni / "results" / verify.UNIGRAM_FILE,
        UnigramCounts(words, np.arange(150, 0, -1, dtype=np.int64)),
    )
    write_manifest(
        uni,
        _cfg("nullprep", "all", {}, uni),
        {"x": 1},
        [uni / "results" / verify.UNIGRAM_FILE],
    )
    run_dir = root / "runs" / RUN_SET
    p1 = io.render_prompt_ids(tok, entry, "w1 w2 w3")
    rng = np.random.default_rng(0)

    def ppw(prompt, n, role, ks, row, nu, p=P12, session=None, nu_o=1):
        keys = keyset_keyring(MASTER, ks, role)
        state = S.start_message(
            keys,
            p,
            _address(role, ks, row),
            np.random.default_rng(nu + 100 * ks),
            nu_P=None if session else nu,
            nu_O=None if session else nu_o,
            session=session,
        )
        return _sample(model, prompt, n, lambda q: S.sample_step(q, state))

    def plain(prompt, n):
        return _sample(model, prompt, n, lambda q: rng.choice(q.size, p=q))

    e03 = [
        _row("g0", 0, *ppw(p1, 160, Role.RECIPIENT, 0, 7, 5)),
        _row(
            "g1",
            1,
            *ppw(p1, 160, Role.RECIPIENT, 1, 9, 6),
            keyset=1,
            true_record=9,
            nonce_P=6,
        ),
        _row(
            "g2",
            2,
            *plain(p1, 160),
            sampler="plain",
            sender=None,
            true_record=None,
            nonce_P=None,
            nonce_O=None,
        ),
        _row(
            "g3", 3, *ppw(p1, 160, Role.COLLEAGUE, 0, 7, 5), sender="colleague"
        ),
        _row(
            "g4",
            4,
            *ppw(p1, 40, Role.RECIPIENT, 0, 3, 2),
            true_record=3,
            nonce_P=2,
        ),
    ]
    _write_realgen(run_dir, "E03t", e03)
    e14 = []
    p_sess = PPWParams(K=4, width=12, nonce_scope="session")
    for d, (ks, row, nu) in enumerate(((0, 11, 9), (1, 12, 4))):
        sess = S.new_session(p_sess, nu, nu_O=d + 1)
        for turn in range(3):
            toks, ent = ppw(p1, 60, Role.RECIPIENT, ks, row, nu, p_sess, sess)
            e14.append(
                _row(
                    f"d{d}-{turn}",
                    d,
                    toks,
                    ent,
                    keyset=ks,
                    true_record=row,
                    nonce_P=nu,
                    nonce_O=sess.nu_O,
                    session_id=f"d{d}",
                    turn_idx=turn,
                    nonce_scope="session",
                )
            )
    _write_realgen(run_dir, "E14t", e14)
    e25 = []
    for trial, (cls, role, row) in enumerate(
        (
            ("same_harness", Role.RECIPIENT, 200),
            ("external", Role.EXTERNAL, 3),
            ("unwatermarked", None, None),
        )
    ):
        if role is None:
            toks, ent = plain(p1, 120)
            e25.append(
                _row(
                    f"t{trial}",
                    trial,
                    toks,
                    ent,
                    sampler="plain",
                    sender=None,
                    true_record=None,
                    nonce_P=None,
                    nonce_O=None,
                    condition=cls,
                )
            )
            continue
        state = T.TournamentState(
            keyset_keyring(MASTER, 0, role),
            P12,
            TCFG,
            _address(role, 0, row),
            np.random.default_rng(trial),
        )
        toks, ent = _sample(
            model, p1, 120, lambda q, s=state: T.sample_step(q, s)
        )
        e25.append(
            _row(
                f"t{trial}",
                trial,
                toks,
                ent,
                sampler="tournament",
                sender=role.value,
                true_record=row,
                nonce_P=None,
                nonce_O=None,
                condition=cls,
            )
        )
    _write_realgen(run_dir, "E25t", e25)
    e12 = []
    pairs = {
        "same_record": ([10, 11, 12, 13], [10, 11, 12, 14]),
        "unwatermarked": ([10, 20, 12, 13], [10, 21, 12, 13]),
    }
    for trial, pid in enumerate(("C1-01", "C1-02")):
        for cond, (a, b) in pairs.items():
            for member, toks in enumerate((a, b)):
                wm = cond != "unwatermarked"
                e12.append(
                    _row(
                        f"r{trial}-{cond}-{member}",
                        trial,
                        [t + trial for t in toks],
                        [1.0] * 4,
                        prompt_id=pid,
                        member=member,
                        condition=cond,
                        prompt_tail=p1[-2:],
                        **(
                            {}
                            if wm
                            else {
                                "sampler": "plain",
                                "sender": None,
                                "true_record": None,
                                "nonce_P": None,
                                "nonce_O": None,
                            }
                        ),
                    )
                )
    _write_realgen(run_dir, "E12t", e12)
    common = {
        "models_file": str(registry),
        "experiments_dir": str(exp_dir),
        "shard": 0,
        "num_shards": 1,
    }
    score_params = {
        **common,
        "prompts_file": str(prompts),
        "prompts_sha256": sha256_file(prompts),
        "top_k": 8,
        "batch_size": 4,
        "device": "cpu",
        "prep_run_set": PREP_SET,
        "prep_tree": "smoke",
    }
    verify_params = {
        **common,
        "threads": 1,
        "decode_method": "ta",
        "prep_run_set": PREP_SET,
        "prep_tree": "smoke",
    }
    yield {
        "tok": tok,
        "model": model,
        "entry": entry,
        "run_dir": run_dir,
        "score": score_params,
        "verify": verify_params,
        "prompt_ids": p1,
        "rows": {"E03t": e03, "E14t": e14, "E25t": e25, "E12t": e12},
    }
    mp.undo()
    limits.restore_original_limits()
    torch.set_num_threads(threads)


def _run_score(world: dict, exp: str, **over) -> Path:
    nfs = _cell_dir(world["run_dir"], "score", exp)
    params = {**world["score"], "experiment": exp, **over}
    score.run(_cfg("score", nfs.name, params, nfs))
    return nfs


def _run_verify(world: dict, exp: str, **over) -> tuple[Path, list[dict]]:
    nfs = _cell_dir(world["run_dir"], "realverify", exp)
    params = {**world["verify"], "experiment": exp, **over}
    verify.run(_cfg("realverify", nfs.name, params, nfs))
    recs = [
        json.loads(x) for x in (nfs / verify.TRIALS).read_text().splitlines()
    ]
    return nfs, recs


def _conds(nfs: Path) -> list[dict]:
    text = (nfs / SCORE_CONDITIONS).read_text()
    return [json.loads(x) for x in text.splitlines()]


@pytest.fixture(scope="module")
def e03(world) -> dict:
    s = _run_score(world, "E03t")
    v, recs = _run_verify(world, "E03t")
    return {"score": s, "verify": v, "records": recs}


# --- score stage --------------------------------------------------------------


def test_score_ids_texts_and_scores_match_the_model(world, e03) -> None:
    tok, model, entry = world["tok"], world["model"], world["entry"]
    conds = _conds(e03["score"])
    arrays = {n: np.load(e03["score"] / n) for n in SCORE_ARRAYS}
    off = arrays["seq_offsets.npy"]
    gens = {r["gen_id"]: r for r in world["rows"]["E03t"]}
    unigram = unigram_from_counts(
        dict(zip(WORDS[:150], range(150, 0, -1), strict=True))
    )
    prefixes = {
        "generic": io.generic_prefix_ids(tok, entry),
        "true": world["prompt_ids"],
    }
    assert {(c["gen_id"], c["n"]) for c in conds} == {
        (g, n) for g in ("g0", "g1", "g2", "g3") for n in (50, 150)
    }
    assert len(conds) == 4 * 2 * 3 * 2
    for c in conds:
        ids = gens[c["gen_id"]]["gen_token_ids"][: c["n"]]
        text = io.decode_text(tok, ids)
        if c["edit"] != "none":
            seed = RE.edit_seed(
                RUN_SET, "E03t", c["gen_id"], c["n"], c["edit_rate"]
            )
            assert c["base_text"] == text
            text = RE.edit_text(text, c["edit_rate"], unigram, seed).text
        else:
            assert c["roundtrip"] is True and c["base_text"] is None
        assert c["text_sha256"] == RE.text_sha256(text)
        expect = tok(text, add_special_tokens=False)["input_ids"]
        lo = int(off[c["seq"]])
        got = arrays["ids.npy"][lo : lo + c["n_observed"]].tolist()
        assert got == expect, c
        if c["edit"] == "none" and c["n"] == 50:
            assert c["reused"]
            pre = prefixes[c["prefix"]]
            with torch.inference_mode():
                logits = model(input_ids=torch.tensor([pre + expect])).logits
            lp = torch.log_softmax(
                logits[0, len(pre) - 1 : -1, : len(tok)].float(), -1
            )
            ref = lp[torch.arange(len(expect)), torch.tensor(expect)].exp()
            np.testing.assert_allclose(
                arrays["p_obs.npy"][lo : lo + len(expect)],
                ref.numpy(),
                rtol=1e-4,
            )
    assert arrays["top_ids.npy"].shape[1] == 0
    m = json.loads((e03["score"] / "metrics.json").read_text())
    assert m["roundtrip_rate"] == 1.0 and m["prefix_reuse_rate"] == 1.0
    assert m["n_short"] == {"50": 1, "150": 1}
    assert m["prefixes"] == ["generic", "true"]
    assert m["tokens_scored"] < m["tokens_referenced"]


def test_score_plan_rescoring_and_prefix_keys() -> None:
    def g(gid, pid):
        return RE.parse_generation(
            {
                **_row(gid, 0, [9, 9], [0.0, 0.0]),
                "prompt_id": pid,
            }
        )

    def c(gid, n, obs):
        return RE.TextCondition(gid, n, False, None, "x", None, obs, True)

    ga, gb = g("a", "C1-01"), g("b", "C1-02")
    conds = [
        (ga, c("a", 2, (5, 6))),
        (ga, c("a", 4, (5, 6, 7, 8))),
        (gb, c("b", 2, (5, 9))),
        (gb, c("b", 4, (5, 6, 7, 8))),
    ]
    rows, refs = score.score_plan(conds, ("generic", "true"))
    assert [r[0] for r in rows] == [
        "generic",
        "true:C1-01",
        "generic",
        "true:C1-02",
        "true:C1-02",
    ]
    (a2g, a2t), (a4g, _) = refs[0], refs[1]
    assert a2g["seq"] == a4g["seq"] and a2g["reused"] and not a4g["reused"]
    assert a2t["seq"] != a2g["seq"] and a2t["prefix_key"] == "true:C1-01"
    b2g, b4g = refs[2][0], refs[3][0]
    assert b4g["seq"] == a4g["seq"]
    assert b2g["seq"] not in (a4g["seq"],) and not b2g["reused"]
    assert rows[b2g["seq"]][1] == (5, 9)


def test_score_plan_true_prefix_for_later_turn_raises() -> None:
    g = RE.parse_generation({**_row("d", 0, [1], [0.0]), "turn_idx": 1})
    c = RE.TextCondition("d", 1, True, None, "x", None, (1,), True)
    with pytest.raises(ConfigError, match="turn"):
        score.score_plan([(g, c)], ("true",))


# --- realverify on E03t (text / lr, prefixes, word edits, entropy) ------------


def test_realverify_records_schema(e03) -> None:
    recs = e03["records"]
    need = {
        "experiment",
        "regime",
        "cell",
        "trial",
        "keyset",
        "true_record",
        "nonce_P",
        "nonce_O",
        "n_tokens",
        "n_observed",
        "scored",
        "ai_logp",
        "ai_detect",
        "org_logp",
        "org_detect",
        "priv_status",
        "priv_record",
        "priv_correct",
        "misattribution",
        "log_B_FA",
        "log_B_conf",
        "scan",
        "timings_ms",
        "roundtrip_ok",
    }
    ver = [r for r in recs if r["cell"]["verifier"] in ("text", "lr")]
    assert ver and all(need <= set(r) for r in ver)
    assert {tuple(sorted(r["cell"])) for r in recs} == {
        (
            "codeword",
            "condition",
            "edit_rate",
            "h",
            "model",
            "n",
            "prefix",
            "sampler",
            "scope",
            "verifier",
        )
    }
    per_gen = 2 * 3 * (1 + 2)
    assert len(ver) == 4 * per_gen
    assert all(r["regime"] == "real" for r in recs)
    assert {
        r["cell"]["prefix"] for r in ver if r["cell"]["verifier"] == "text"
    } == {None}
    table = pq.read_table(e03["verify"] / verify.TRIALS_PARQUET)
    assert table.num_rows == len(recs)


def test_realverify_owner_authenticates_and_foreign_never(e03) -> None:
    recs = [
        r for r in e03["records"] if r["cell"]["verifier"] in ("text", "lr")
    ]
    full_clean = [
        r
        for r in recs
        if r["cell"]["n"] == 150 and r["cell"]["edit_rate"] is None
    ]
    for r in full_clean:
        if r["sender"] == "recipient":
            assert r["priv_status"] == "authenticated", r["cell"]
            assert r["priv_correct"] and r["priv_record"] == r["true_record"]
            assert r["ai_detect"] and r["org_detect"]
        elif r["sender"] == "colleague":
            assert not r["priv_auth"] and r["org_detect"]
        else:
            assert not r["ai_detect"] and not r["priv_auth"]
    assert not any(r["misattribution"] for r in recs)
    assert all(
        r["roundtrip_ok"] for r in recs if r["cell"]["edit_rate"] is None
    )
    assert all(
        r["roundtrip_ok"] is None for r in recs if r["cell"]["edit_rate"]
    )


def test_realverify_entropy_records_and_metrics(e03) -> None:
    ent = [r for r in e03["records"] if r["cell"]["verifier"] == "entropy"]
    assert len(ent) == 5
    by = {r["gen_ids"][0]: r for r in ent}
    assert by["g4"]["n_tokens"] == 40 and by["g4"]["entropy_open_steps"] == 41
    assert by["g0"]["entropy_open_steps"] == 100
    assert 3.0 < by["g0"]["entropy_open_mean"] < 5.2
    m = json.loads((e03["verify"] / "metrics.json").read_text())
    assert m["misattributions"] == 0 and m["roundtrip_rate"] == 1.0
    assert m["edits_checked"] == 4 * 2 * 2 * 2
    assert m["n_short"] == {"50": 1, "150": 1}
    assert m["records_by_verifier"]["entropy"] == 5


def test_realverify_done_cell_skips_and_drift_raises(world, e03) -> None:
    trials = e03["verify"] / verify.TRIALS
    before = trials.stat().st_mtime_ns
    _run_verify(world, "E03t")
    assert trials.stat().st_mtime_ns == before
    with pytest.raises(IdentityDriftError):
        _run_verify(world, "E03t", decode_method="bruteforce")


def test_check_edits_detects_stage_mismatch(e03) -> None:
    rows = [c for c in _conds(e03["score"]) if c["edit"] != "none"]
    unigram, _ = verify.load_unigram(
        PROJECT, {"prep_run_set": PREP_SET, "prep_tree": "smoke"}
    )
    assert verify.check_edits(rows, unigram, RUN_SET, "E03t") == len(rows)
    edited = [r for r in rows if r["edit_rate"] > 0]
    with pytest.raises(ArtifactMismatchError, match="differs"):
        verify.check_edits(edited, unigram, "20261008_other", "E03t")
    bad = [{**edited[0], "text_sha256": "0" * 64}]
    with pytest.raises(ArtifactMismatchError):
        verify.check_edits(bad, unigram, RUN_SET, "E03t")


# --- E06t: dual + match wins on E03t's generations ---------------------------


def test_e06_match_win_and_dual_from_source_generations(world, e03) -> None:
    s = _run_score(world, "E06t")
    conds = _conds(s)
    assert {c["generations"] for c in conds} == {"E03t"}
    assert np.load(s / "top_ids.npy").shape[1] == 8
    _, recs = _run_verify(world, "E06t")
    mw = [r for r in recs if r["cell"]["verifier"] == "match_win"]
    assert {r["gen_ids"][0] for r in mw} == {"g0", "g1", "g3"}
    for r in mw:
        assert r["mw_slots"] > 10
        assert r["mw_wins"] >= 0.8 * r["mw_slots"] > r["mw_null_sum"]
    dual = [r for r in recs if r["cell"]["verifier"] == "dual"]
    owner = [r for r in dual if r["sender"] == "recipient"]
    assert owner and all(r["priv_correct"] for r in owner)
    assert not any(r["misattribution"] for r in dual)


# --- E14t: dialogues, session and message scopes ------------------------------


def test_e14_sessions_pool_messages(world) -> None:
    _run_score(world, "E14t")
    _, recs = _run_verify(world, "E14t")
    assert {(r["unit"], r["cell"]["scope"]) for r in recs} == {
        (d, s) for d in ("d0", "d1") for s in ("session", "message")
    }
    for r in recs:
        assert len(r["gen_ids"]) == 3 and r["n_tokens"] == 180
        assert r["cell"]["n"] is None and r["cell"]["prefix"] == "generic"
        assert len(set(r["nonce_P"])) == 1
    sess = [r for r in recs if r["cell"]["scope"] == "session"]
    assert all(r["priv_correct"] for r in sess)
    assert not any(r["misattribution"] for r in recs)


# --- E25t: tournament texts and relationship resolution -----------------------


def test_e25_tournament_relationships(world) -> None:
    s = _run_score(world, "E25t")
    assert {c["prefix"] for c in _conds(s)} == {"none"}
    assert np.isnan(np.load(s / "p_obs.npy")).all()
    _, recs = _run_verify(world, "E25t")
    by = {r["condition"]: r for r in recs}
    assert set(by) == {"same_harness", "external", "unwatermarked"}
    assert by["same_harness"]["cell"]["verifier"] == "binomial"
    assert by["same_harness"]["priv_correct"]
    assert by["same_harness"]["resolved"] == "same_harness"
    assert by["external"]["resolved"] == "external_agent"
    un = by["unwatermarked"]
    assert un["cell"]["verifier"] == "binomial" and un["resolved"] == "unknown"
    assert not un["ai_detect"] and not un["priv_auth"]
    assert all(r["resolution_correct"] for r in recs)
    assert not any(r["higher_than_true"] or r["misattribution"] for r in recs)


# --- E12t: regeneration pairs (no scoring) -----------------------------------


def test_e12_regeneration_pairs_and_auc(world) -> None:
    with pytest.raises(ConfigError, match="regeneration"):
        _run_score(world, "E12t")
    nfs, recs = _run_verify(world, "E12t")
    assert len(recs) == 4
    by = {(r["trial"], r["condition"]): r for r in recs}
    same = by[(0, "same_record")]
    assert (same["first_agree"], same["common_prefix"]) == (True, 3)
    assert same["agree_after_h"] is True
    un = by[(0, "unwatermarked")]
    assert (un["common_prefix"], un["agree_after_h"]) == (1, None)
    assert same["first_ctx_layer"] in ("A", "O", "P")
    assert {r["first_ctx_layer"] for r in recs} == {same["first_ctx_layer"]}
    m = json.loads((nfs / "metrics.json").read_text())
    auc = m["regeneration_auc_vs_unwatermarked"]["same_record"]
    assert auc["value"] == 1.0


# --- contract errors, scripts -------------------------------------------------


@pytest.mark.parametrize(
    ("stage", "over", "match"),
    [
        ("score", {"experiment": "E99"}, "no experiment config"),
        ("score", {"top_k": 0}, "top_k"),
        ("score", {"prompts_sha256": "0" * 64}, "prompts_sha256"),
        ("score", {"prep_tree": "nope"}, "prep_tree"),
        ("verify", {"shard": 3}, "shard"),
        ("verify", {"realgen_stage": "nothing"}, "no nothing cell"),
    ],
)
def test_contract_errors_raise(world, tmp_path, stage, over, match) -> None:
    params = {**world[stage], "experiment": "E03t", **over}
    nfs = world["run_dir"] / f"{stage}-errors" / "cell"
    run = score.run if stage == "score" else verify.run
    with pytest.raises(ConfigError, match=match):
        run(_cfg(stage, "cell", params, nfs))


def test_missing_params_raise(world, tmp_path) -> None:
    for run, key in ((score.run, "batch_size"), (verify.run, "threads")):
        params = {**world["score" if run is score.run else "verify"]}
        params["experiment"] = "E03t"
        del params[key]
        with pytest.raises(ConfigError, match=key):
            run(_cfg("x", "c", params, tmp_path / "x" / "y" / "c"))


def test_score_generations_of_another_revision_raise(world) -> None:
    entry = world["entry"]
    gens = [
        RE.parse_generation(
            {**_row("x", 0, [9], [0.0]), "model_revision": "f" * 40}
        )
    ]
    exp = RE.parse_real_experiment(
        {
            "experiment": "E",
            "regime": "real",
            "codeword": "4x12",
            "seed": 0,
            "models": ["tiny"],
        }
    )
    with pytest.raises(io.ArtifactMismatchError, match="registry"):
        score.generation_model(gens, exp, Path(world["score"]["models_file"]))
    assert entry.revision == REV
