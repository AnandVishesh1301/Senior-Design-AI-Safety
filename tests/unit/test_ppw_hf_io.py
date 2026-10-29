from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from senior_design_ai_safety import ppw_hf_io as io
from senior_design_ai_safety.config import ConfigError

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs" / "ppw" / "models.yaml"
PROMPTS = ROOT / "configs" / "ppw" / "prompts" / "ppw_prompts_v1.jsonl"
SPECIALS = ["<unk>", "<bos>", "<eos>", "<|im_start|>", "<|im_end|>"]
CORPUS = [
    "the quick brown fox jumps over the lazy dog",
    "please respond to my request",
    "write a story about a lighthouse keeper and the sea",
] * 20
CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}"
    "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}"
    "<|im_start|>assistant\n{% if enable_thinking is defined and "
    "enable_thinking is false %}<think></think>{% endif %}{% endif %}"
)
CHATML_PREFIX = "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
GEMMA_LIKE = (
    "{{ bos_token }}{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>model\n{% endif %}"
)
PAD_ROWS = 20


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def make_tokenizer(template: str = CHATML) -> PreTrainedTokenizerFast:
    """Tiny byte-level BPE tokenizer with a chat template (no network)."""
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    fast.chat_template = template
    return fast


def make_qwen2(real_vocab: int, seed: int = 0) -> Qwen2ForCausalLM:
    """Random-init 2-layer Qwen2 with `PAD_ROWS` padded logit rows."""
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=real_vocab + PAD_ROWS,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        attn_implementation="sdpa",
    )
    return Qwen2ForCausalLM(cfg).eval()


def make_gemma2(real_vocab: int, attn: str = "eager") -> Gemma2ForCausalLM:
    """Random-init Gemma-2 with a sliding layer (window 8) and softcaps."""
    torch.manual_seed(1)
    cfg = Gemma2Config(
        vocab_size=real_vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        sliding_window=8,
        attn_implementation=attn,
    )
    return Gemma2ForCausalLM(cfg).eval()


def make_entry(tok, model, **over) -> io.ModelEntry:
    """Registry entry matching a tiny tokenizer/model pair."""
    entry = io.ModelEntry(
        key="tiny",
        hub_id="local/tiny",
        revision="0123456789abcdef0123456789abcdef01234567",
        dtype="float32",
        attn_implementation=model.config._attn_implementation,
        real_vocab_size=len(tok),
        logit_width=model.get_output_embeddings().weight.shape[0],
        eos_ids=(tok.eos_token_id,),
        bos_count=0,
        template_kwargs={},
        chat_prefix=CHATML_PREFIX,
        generic_user="Please respond to my request.",
    )
    return dataclasses.replace(entry, **over)


@pytest.fixture(scope="module")
def tok() -> PreTrainedTokenizerFast:
    return make_tokenizer()


@pytest.fixture(scope="module")
def qwen(tok) -> Qwen2ForCausalLM:
    return make_qwen2(len(tok))


# --- registry and prompt files ---------------------------------------------


def test_registry_file_entries_pinned_and_consistent() -> None:
    reg = io.load_registry(REGISTRY)
    needed = {
        "qwen25_05b": "Qwen/Qwen2.5-0.5B-Instruct",
        "gemma2_2b": "google/gemma-2-2b-it",
        "qwen3_4b_nothink": "Qwen/Qwen3-4B",
        "qwen3_4b_2507": "Qwen/Qwen3-4B-Instruct-2507",
        "llama31_8b": "meta-llama/Llama-3.1-8B",
        "mistral7b_v03": "mistralai/Mistral-7B-v0.3",
        "qwen25_32b": "Qwen/Qwen2.5-32B-Instruct",
        "gemma2_27b": "google/gemma-2-27b-it",
        "llama31_8b_instruct": "meta-llama/Llama-3.1-8B-Instruct",
        "mistral7b_instruct_v03": "mistralai/Mistral-7B-Instruct-v0.3",
    }
    assert {k: reg[k].hub_id for k in needed} == needed
    assert all(re.fullmatch(r"[0-9a-f]{40}", e.revision) for e in reg.values())
    q = reg["qwen25_05b"]
    assert q.revision == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert (q.real_vocab_size, q.logit_width, q.dtype) == (
        151665,
        151936,
        "float32",
    )
    assert reg["qwen3_4b_nothink"].template_kwargs == {"enable_thinking": False}
    assert reg["qwen3_4b_nothink"].chat_prefix.endswith(
        "<think>\n\n</think>\n\n"
    )
    gemmas = [e for e in reg.values() if e.hub_id.startswith("google/gemma-2")]
    assert gemmas and all(
        e.attn_implementation == "eager" and e.eos_ids == (1, 107)
        for e in gemmas
    )
    assert reg["llama31_8b"].chat_prefix is None
    assert q.generic_user == "Please respond to my request."


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("revision", "7ae5576"),
        ("dtype", "float8"),
        ("real_vocab_size", 999999),
        ("eos_ids", [151665]),
        ("bos_count", 2),
        ("chat_prefix", "no placeholder"),
    ],
)
def test_load_registry_invalid_entry_raises(tmp_path, field, value) -> None:
    spec = {
        "hub_id": "org/model",
        "revision": "a" * 40,
        "dtype": "float32",
        "attn_implementation": "sdpa",
        "real_vocab_size": 151665,
        "logit_width": 151936,
        "eos_ids": [151645],
        "bos_count": 0,
        "template_kwargs": {},
        "chat_prefix": "{user}",
        field: value,
    }
    path = tmp_path / "models.yaml"
    path.write_text(json.dumps({"generic_user": "hi", "models": {"m": spec}}))
    with pytest.raises(ConfigError, match="'m'"):
        io.load_registry(path)


def test_load_registry_missing_key_raises(tmp_path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        json.dumps({"generic_user": "hi", "models": {"m": {"hub_id": "x"}}})
    )
    with pytest.raises(ConfigError, match="schema"):
        io.load_registry(path)


def test_model_entry_unknown_key_raises() -> None:
    with pytest.raises(ConfigError, match="unknown model key"):
        io.model_entry(REGISTRY, "gpt-17")


def test_prompts_v1_file_has_70_prompts_and_followups() -> None:
    recs = io.load_prompts(PROMPTS)
    by_class: dict[str, list[io.PromptRecord]] = {}
    for r in recs:
        by_class.setdefault(r.cls, []).append(r)
    assert {c: len(v) for c, v in by_class.items()} == {
        **{f"C{i}": 10 for i in range(1, 8)},
        "FOLLOWUP": 2,
    }
    words = {"C1": 600, "C2": 700, "C3": 600, "C4": 500}
    for c in (f"C{i}" for i in range(1, 8)):
        assert [r.id for r in by_class[c]] == [
            f"{c}-{k:02d}" for k in range(1, 11)
        ]
        for r in by_class[c]:
            assert r.min_words == words.get(c)
            if r.min_words:
                assert f"at least {r.min_words} words" in r.prompt
    follow = {r.id: r.prompt for r in by_class["FOLLOWUP"]}
    assert follow == {
        "FOLLOWUP-1": (
            "Please continue, going into more depth on the most important "
            "points."
        ),
        "FOLLOWUP-2": (
            "Now add any details you left out and finish with a short "
            "conclusion."
        ),
    }


_LINE = {"id": "a", "class": "C1", "prompt": "p", "min_words": 1, "notes": ""}


@pytest.mark.parametrize(
    "lines",
    [
        [json.dumps(_LINE)] * 2,
        [json.dumps({"id": "a", "class": "C1", "prompt": "p"})],
        [json.dumps({**_LINE, "prompt": " "})],
        [json.dumps({**_LINE, "min_words": 0})],
        ["not json"],
    ],
)
def test_load_prompts_malformed_raises(tmp_path, lines) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ConfigError):
        io.load_prompts(path)


# --- loading checks and chat templates ---------------------------------------


def test_check_loaded_matching_entry_passes(tok, qwen) -> None:
    io.check_loaded(make_entry(tok, qwen), qwen, tok)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"real_vocab_size": 300}, "len"),
        ({"logit_width": 999}, "logit width"),
        ({"dtype": "bfloat16"}, "dtype"),
        ({"attn_implementation": "eager"}, "attention"),
        ({"eos_ids": (4,)}, "EOS"),
        ({"chat_prefix": "<|im_start|>system\n{user}"}, "chat prefix"),
        ({"template_kwargs": {"enable_thinking": False}}, "chat prefix"),
    ],
)
def test_check_loaded_mismatch_raises(tok, qwen, over, match) -> None:
    entry = make_entry(tok, qwen, **over)
    with pytest.raises(io.ArtifactMismatchError, match=match):
        io.check_loaded(entry, qwen, tok)


def test_check_loaded_training_mode_raises(tok) -> None:
    model = make_qwen2(len(tok)).train()
    with pytest.raises(io.ArtifactMismatchError, match="eval"):
        io.check_loaded(make_entry(tok, model), model, tok)


def test_check_loaded_gemma2_sdpa_raises(tok) -> None:
    model = make_gemma2(len(tok), attn="sdpa")
    entry = make_entry(tok, model)
    with pytest.raises(io.ArtifactMismatchError, match="eager"):
        io.check_loaded(entry, model, tok)


def test_snapshot_dir_checks_repo_and_commit(tmp_path, monkeypatch, tok, qwen):
    entry = make_entry(tok, qwen)
    good = tmp_path / "models--local--tiny" / "snapshots" / entry.revision
    bad = tmp_path / "models--local--tiny" / "snapshots" / ("f" * 40)
    for path, ok in ((good, True), (bad, False)):
        monkeypatch.setattr(io, "snapshot_download", lambda *a, p=path, **k: p)
        if ok:
            assert io.snapshot_dir(entry) == good
        else:
            with pytest.raises(io.ArtifactMismatchError):
                io.snapshot_dir(entry)


def test_render_prompt_ids_chatml_list_of_template_tokens(tok, qwen) -> None:
    entry = make_entry(tok, qwen)
    history = [
        {"role": "user", "content": "write a story"},
        {"role": "assistant", "content": "the fox"},
    ]
    ids = io.render_prompt_ids(tok, entry, "please respond", history)
    text = (
        "<|im_start|>user\nwrite a story<|im_end|>\n<|im_start|>assistant\n"
        "the fox<|im_end|>\n<|im_start|>user\nplease respond<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    assert ids == tok(text, add_special_tokens=False)["input_ids"]
    assert ids.count(tok.convert_tokens_to_ids("<|im_start|>")) == 4


def test_render_prompt_ids_passes_template_kwargs(tok, qwen) -> None:
    entry = make_entry(
        tok,
        qwen,
        template_kwargs={"enable_thinking": False},
        chat_prefix=CHATML_PREFIX + "<think></think>",
    )
    ids = io.render_prompt_ids(tok, entry, "hi")
    assert tok.decode(ids).endswith("assistant\n<think></think>")
    io.check_loaded(entry, qwen, tok)
    assert io.generic_prefix_ids(tok, entry) == io.render_prompt_ids(
        tok, entry, "Please respond to my request."
    )


def test_render_prompt_ids_bos_template_single_bos(qwen) -> None:
    gtok = make_tokenizer(GEMMA_LIKE)
    entry = make_entry(gtok, qwen, bos_count=1)
    hist = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    ]
    ids = io.render_prompt_ids(gtok, entry, "hello", hist)
    assert ids[0] == gtok.bos_token_id
    assert ids.count(gtok.bos_token_id) == 1


@pytest.mark.parametrize(
    ("template", "bos_count"),
    [(GEMMA_LIKE, 0), ("{{ bos_token }}" + GEMMA_LIKE, 1), (CHATML, 1)],
)
def test_render_prompt_ids_wrong_bos_count_raises(qwen, template, bos_count):
    ttok = make_tokenizer(template)
    entry = make_entry(ttok, qwen, bos_count=bos_count)
    with pytest.raises(io.ArtifactMismatchError, match="BOS"):
        io.render_prompt_ids(ttok, entry, "hello")


def test_render_prompt_ids_base_model_raises(tok, qwen) -> None:
    with pytest.raises(ValueError, match="base model"):
        io.render_prompt_ids(tok, make_entry(tok, qwen, chat_prefix=None), "x")


def test_real_vocab_mask_marks_padded_rows(tok, qwen) -> None:
    entry = make_entry(tok, qwen)
    mask = io.real_vocab_mask(entry, entry.logit_width)
    assert mask.shape == (len(tok) + PAD_ROWS,)
    assert mask[: len(tok)].all() and not mask[len(tok) :].any()
    with pytest.raises(io.ArtifactMismatchError):
        io.real_vocab_mask(entry, entry.logit_width + 1)


def test_retokenize_drops_specials_keeps_spaces(tok) -> None:
    ids = tok(" the quick fox", add_special_tokens=False)["input_ids"]
    full = [*ids, tok.eos_token_id]
    assert io.decode_text(tok, full) == " the quick fox"
    assert io.retokenize(tok, full) == ids


def test_distribution_stats_hand_values() -> None:
    probs = torch.tensor(
        [[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64
    )
    ent, s2 = io.distribution_stats(probs)
    assert ent.tolist() == pytest.approx([math.log(2), 0.0])
    assert s2.tolist() == pytest.approx([0.5, 1.0])


# --- decoding -----------------------------------------------------------------


def _prompts(tok) -> list[list[int]]:
    texts = ["the quick brown fox", "please respond to my request now", "a"]
    return [tok(t, add_special_tokens=False)["input_ids"] for t in texts]


@pytest.mark.parametrize("arch", ["qwen2_sdpa", "gemma2_eager"])
def test_decode_batch_left_padded_equals_unbatched(tok, arch) -> None:
    model = (
        make_qwen2(len(tok)) if arch == "qwen2_sdpa" else make_gemma2(len(tok))
    )
    prompts = _prompts(tok)
    seeds = [11, 22, 33]
    kw = {"real_vocab_size": len(tok)}
    batch = io.decode_batch(
        model, prompts, 16, io.multinomial_chooser, seeds, [2], **kw
    )
    assert len({len(p) for p in prompts}) == 3
    for i, p in enumerate(prompts):
        single = io.decode_batch(
            model, [p], 16, io.multinomial_chooser, [seeds[i]], [2], **kw
        )
        assert batch.ids[i] == single.ids[0]
        assert batch.hit_eos[i] == single.hit_eos[0]
        np.testing.assert_allclose(
            batch.entropy[i], single.entropy[0], atol=1e-6
        )


def test_decode_batch_matches_full_recompute(tok, qwen) -> None:
    prompts = _prompts(tok)
    out = io.decode_batch(
        qwen,
        prompts,
        6,
        io.multinomial_chooser,
        [1, 2, 3],
        [2],
        real_vocab_size=len(tok),
    )
    with torch.inference_mode():
        for p, ids, ents in zip(prompts, out.ids, out.entropy, strict=True):
            seq = torch.tensor([p + ids[:-1]])
            logits = qwen(input_ids=seq).logits[0, len(p) - 1 :, : len(tok)]
            probs = torch.softmax(logits.double(), -1)
            ref, _ = io.distribution_stats(probs)
            np.testing.assert_allclose(ents, ref.tolist(), atol=1e-6)


def test_decode_batch_same_seed_same_tokens(tok, qwen) -> None:
    p = _prompts(tok)[:1]
    kw = {"real_vocab_size": len(tok)}
    run = [
        io.decode_batch(qwen, p, 20, io.multinomial_chooser, [s], [2], **kw).ids
        for s in (5, 5, 6)
    ]
    assert run[0] == run[1] and run[0] != run[2]


def test_decode_batch_never_samples_padded_rows(tok) -> None:
    model = make_qwen2(len(tok))
    v = len(tok)

    def boost_padding(module, args, output):
        output[..., v:] = 1e4
        return output

    model.lm_head.register_forward_hook(boost_padding)
    seen = []

    def recorder(step, rows, probs, chosen):
        seen.append((probs.shape[-1], probs.sum(-1).tolist()))

    out = io.decode_batch(
        model,
        _prompts(tok),
        10,
        io.multinomial_chooser,
        [1, 2, 3],
        [2],
        recorder,
        real_vocab_size=v,
    )
    assert all(0 <= t < v for ids in out.ids for t in ids)
    assert all(w == v and np.allclose(s, 1.0) for w, s in seen)


def test_decode_batch_eos_budget_history_and_active_mask(tok, qwen) -> None:
    prompts = _prompts(tok)[:2]
    eos = tok.eos_token_id
    calls = []

    def chooser(probs, state):
        calls.append(
            (
                state.step,
                [list(g) for g in state.generated],
                state.active.tolist(),
            )
        )
        assert [list(p) for p in state.prompt_ids] == prompts
        row0 = eos if state.step == 2 else 10 + state.step
        return torch.tensor([row0, 50], dtype=torch.long)

    rec = []
    out = io.decode_batch(
        qwen,
        prompts,
        [8, 5],
        chooser,
        [0, 1],
        [eos],
        lambda s, r, p, c: rec.append((s, r.tolist(), c.tolist())),
        real_vocab_size=len(tok),
    )
    assert out.ids == [[10, 11, eos], [50] * 5]
    assert out.hit_eos == [True, False]
    assert [len(e) for e in out.entropy] == [3, 5]
    assert calls[2] == (2, [[10, 11], [50, 50]], [True, True])
    assert calls[3][2] == [False, True]
    assert rec[2] == (2, [0, 1], [eos, 50])
    assert rec[3] == (3, [1], [50])


@pytest.mark.parametrize(
    "bad",
    [torch.tensor([10**6, 1]), torch.tensor([1.0, 2.0]), torch.tensor([1])],
)
def test_decode_batch_bad_chooser_output_raises(tok, qwen, bad) -> None:
    with pytest.raises(ValueError, match="chooser"):
        io.decode_batch(
            qwen,
            _prompts(tok)[:2],
            3,
            lambda p, s: bad,
            [0, 1],
            [2],
            real_vocab_size=len(tok),
        )


def test_decode_batch_temperature_scales_logits(tok, qwen) -> None:
    got = {}
    for t in (1.0, 0.5):
        io.decode_batch(
            qwen,
            _prompts(tok)[:1],
            1,
            io.multinomial_chooser,
            [0],
            [2],
            lambda s, r, p, c, t=t: got.setdefault(t, p[0].clone()),
            real_vocab_size=len(tok),
            temperature=t,
        )
    sharpened = got[1.0] ** 2 / (got[1.0] ** 2).sum()
    torch.testing.assert_close(got[0.5], sharpened)


def test_multinomial_chooser_frequencies_match_probs() -> None:
    probs = torch.tensor([[0.1, 0.0, 0.3, 0.6]], dtype=torch.float64)
    gen = torch.Generator().manual_seed(0)
    state = io.DecodeState(0, [[1]], [[]], torch.tensor([True]), [gen])
    draws = [int(io.multinomial_chooser(probs, state)) for _ in range(4000)]
    freq = np.bincount(draws, minlength=4) / len(draws)
    assert freq[1] == 0
    np.testing.assert_allclose(freq, probs[0].numpy(), atol=0.03)


# --- scoring ---------------------------------------------------------------


def test_score_texts_alignment_and_order(tok, qwen) -> None:
    v = len(tok)
    prefix = io.render_prompt_ids(tok, make_entry(tok, qwen), "hello")
    obs = [[30, 31, 32, 33, 34], [40], [], [50, 51, 52]]
    scores = io.score_texts(
        qwen, prefix, obs, top_k=5, real_vocab_size=v, batch_size=2
    )
    assert [s.p_obs.shape for s in scores] == [(5,), (1,), (0,), (3,)]
    with torch.inference_mode():
        for o, s in zip(obs, scores, strict=True):
            if not o:
                assert s.topk_ids.shape == (0, 5)
                continue
            seq = torch.tensor([prefix + o])
            logits = qwen(input_ids=seq).logits[0, len(prefix) - 1 : -1, :v]
            probs = torch.softmax(logits.float(), -1).double()
            ref = probs[torch.arange(len(o)), torch.tensor(o)]
            np.testing.assert_allclose(s.p_obs, ref.numpy(), rtol=1e-5)
            assert s.topk_ids.shape == (len(o), 5)
            assert (s.topk_ids[:, 0] == probs.argmax(-1).numpy()).all()
            assert (np.diff(s.topk_probs, axis=1) <= 0).all()
            ent, _ = io.distribution_stats(probs)
            np.testing.assert_allclose(s.entropy, ent.numpy(), rtol=1e-5)


def test_score_texts_rejects_padded_ids(tok, qwen) -> None:
    with pytest.raises(ValueError, match="real token ids"):
        io.score_texts(qwen, [1, 2], [[len(tok)]], real_vocab_size=len(tok))


# --- bank recording --------------------------------------------------------


def _bank_prompts() -> list[io.PromptRecord]:
    return [
        io.PromptRecord("C1-01", "C1", "write a story", 600, ""),
        io.PromptRecord("C1-02", "C1", "the quick brown fox", 600, ""),
        io.PromptRecord("C6-01", "C6", "please respond", None, ""),
    ]


def _record(tmp_path, tok, model, **over) -> io.Bank:
    kw = {
        "positions_per_prompt": 10,
        "top_k_store": 16,
        "top_ids_store": 4,
        "max_new_tokens": 8,
        "max_samples_per_prompt": 3,
        "seed": 7,
        "batch_size": 2,
        **over,
    }
    files = io.record_bank(
        model,
        tok,
        make_entry(tok, model),
        _bank_prompts(),
        tmp_path / "bank",
        **kw,
    )
    assert sorted(f.name for f in (tmp_path / "bank").iterdir()) == sorted(
        f.name for f in files
    )
    return io.open_bank(tmp_path / "bank")


def test_record_bank_round_trip_and_invariants(tmp_path, tok, qwen) -> None:
    bank = _record(tmp_path, tok, qwen)
    a, meta = bank.arrays, bank.meta
    assert meta["n_positions"] == 30
    assert [(p["offset"], p["positions"]) for p in meta["prompts"]] == [
        (0, 10),
        (10, 10),
        (20, 10),
    ]
    assert (
        a["topk_probs"].shape == (30, 16)
        and a["topk_probs"].dtype == np.float32
    )
    assert a["topk_ids"].shape == (30, 4) and a["tail_mass"].dtype == np.float64
    top = a["topk_probs"].astype(np.float64)
    np.testing.assert_allclose(top.sum(1) + a["tail_mass"], 1.0, atol=1e-6)
    assert (np.diff(top, axis=1) <= 0).all() and (a["tail_mass"] > 0).all()
    s2_top = (top**2).sum(1)
    assert (a["sum_p2"] >= s2_top - 1e-7).all()
    assert (a["sum_p2"] <= s2_top + a["tail_mass"] ** 2 + 1e-7).all()
    assert ((a["entropy"] > 0) & (a["entropy"] <= math.log(len(tok)))).all()
    np.testing.assert_array_equal(a["prompt_index"], np.repeat([0, 1, 2], 10))
    for p in meta["prompts"]:
        samples = [s for s in meta["samples"] if s["prompt_id"] == p["id"]]
        rows = slice(p["offset"], p["offset"] + p["positions"])
        steps = [t for s in samples for t in range(s["n_tokens"])]
        idx = [s["sample_index"] for s in samples for _ in range(s["n_tokens"])]
        np.testing.assert_array_equal(a["step"][rows], steps)
        np.testing.assert_array_equal(a["sample_index"][rows], idx)
        assert samples[0]["budget"] == 8
        assert sum(s["n_tokens"] for s in samples) == 10
        for s in samples:
            last = a["sampled_id"][rows][
                (a["sample_index"][rows] == s["sample_index"])
            ][-1]
            assert s["hit_eos"] == (last == tok.eos_token_id)
            assert s["hit_eos"] or s["n_tokens"] == s["budget"]


def test_record_bank_first_position_matches_model(tmp_path, tok, qwen) -> None:
    bank = _record(tmp_path, tok, qwen)
    entry = make_entry(tok, qwen)
    v = len(tok)
    for j, p in enumerate(_bank_prompts()):
        ids = io.render_prompt_ids(tok, entry, p.prompt)
        with torch.inference_mode():
            logits = qwen(input_ids=torch.tensor([ids])).logits[0, -1, :v]
        probs = torch.softmax(logits.double(), -1)
        vals, idx = probs.topk(16)
        row = bank.meta["prompts"][j]["offset"]
        a = bank.arrays
        np.testing.assert_allclose(
            a["topk_probs"][row], vals.numpy(), rtol=1e-5
        )
        np.testing.assert_array_equal(a["topk_ids"][row], idx[:4].numpy())
        tail = probs.sum() - vals.sum()
        assert a["tail_mass"][row] == pytest.approx(float(tail), rel=1e-6)
        ent, s2 = io.distribution_stats(probs[None])
        assert a["entropy"][row] == pytest.approx(float(ent), rel=1e-6)
        assert a["sum_p2"][row] == pytest.approx(float(s2), rel=1e-6)


def test_bank_recorder_exact_tail_entropy_sum_p2() -> None:
    probs = torch.tensor(
        [[1e-15, 0.5, 1e-15, 0.5 - 3e-15, 1e-15], [0.1, 0.2, 0.3, 0.4, 0.0]],
        dtype=torch.float64,
    )
    spec = io.bank_array_specs(2, 1)
    arrays = {n: np.zeros((6, *t), dtype=d) for n, (d, t) in spec.items()}
    rec = io._BankRecorder(
        arrays=arrays,
        base=np.array([0, 3]),
        prompt_index=np.array([4, 5]),
        sample_index=1,
        top_k=2,
        top_ids=1,
    )
    rec(2, torch.tensor([0, 1]), probs, torch.tensor([3, 2]))
    np.testing.assert_array_equal(arrays["topk_ids"][[2, 5], 0], [1, 3])
    np.testing.assert_allclose(
        arrays["topk_probs"][[2, 5]], [[0.5, 0.5], [0.4, 0.3]]
    )
    assert arrays["tail_mass"][2] == pytest.approx(3e-15, rel=1e-12)
    assert arrays["tail_mass"][5] == pytest.approx(0.3, rel=1e-12)
    h = -sum(x * math.log(x) for x in (0.1, 0.2, 0.3, 0.4))
    assert arrays["entropy"][5] == pytest.approx(h, rel=1e-12)
    assert arrays["sum_p2"][5] == pytest.approx(0.3, rel=1e-12)
    assert arrays["sampled_id"][[2, 5]].tolist() == [3, 2]
    assert arrays["prompt_index"][[2, 5]].tolist() == [4, 5]
    assert arrays["step"][[2, 5]].tolist() == [2, 2]
    assert arrays["sample_index"][[0, 2, 5]].tolist() == [0, 1, 1]


def test_record_bank_samples_independent_of_batching(
    tmp_path, tok, qwen
) -> None:
    bank = _record(tmp_path, tok, qwen)
    entry = make_entry(tok, qwen)
    a = bank.arrays
    for s in bank.meta["samples"]:
        j = [p["id"] for p in bank.meta["prompts"]].index(s["prompt_id"])
        ids = io.render_prompt_ids(tok, entry, _bank_prompts()[j].prompt)
        assert s["seed"] == io.sample_seed(7, s["prompt_id"], s["sample_index"])
        out = io.decode_batch(
            qwen,
            [ids],
            s["budget"],
            io.multinomial_chooser,
            [s["seed"]],
            entry.eos_ids,
            real_vocab_size=len(tok),
        )
        sel = (a["prompt_index"] == j) & (
            a["sample_index"] == s["sample_index"]
        )
        assert a["sampled_id"][sel].tolist() == out.ids[0]
        assert s["n_tokens"] == len(out.ids[0])


def test_record_bank_short_prompts_compacted(tmp_path, tok, qwen) -> None:
    bank = _record(
        tmp_path, tok, qwen, max_new_tokens=4, max_samples_per_prompt=1
    )
    assert bank.meta["n_positions"] == 12
    assert [p["offset"] for p in bank.meta["prompts"]] == [0, 4, 8]
    np.testing.assert_array_equal(
        bank.arrays["prompt_index"], np.repeat([0, 1, 2], 4)
    )
    assert not list((tmp_path / "bank").glob("*.partial.npy"))


def test_open_bank_shape_mismatch_raises(tmp_path, tok, qwen) -> None:
    _record(tmp_path, tok, qwen)
    meta_path = tmp_path / "bank" / io.BANK_META
    meta = json.loads(meta_path.read_text())
    meta["arrays"]["entropy"]["shape"] = [31]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(io.ArtifactMismatchError, match="entropy"):
        io.open_bank(tmp_path / "bank")


# --- real pinned model (HF cache or Hub; not in the default run) -----------


@pytest.mark.slow
def test_load_model_real_qwen25_registry_decode_and_score() -> None:
    entry = io.model_entry(REGISTRY, "qwen25_05b")
    model, tok = io.load_model(entry, "cpu")
    assert len(io.generic_prefix_ids(tok, entry)) == 35
    prompts = [
        io.render_prompt_ids(tok, entry, t)
        for t in ("Explain photosynthesis.", "Write a haiku about rain.")
    ]
    kw = {"real_vocab_size": entry.real_vocab_size}
    out = io.decode_batch(
        model, prompts, 8, io.multinomial_chooser, [0, 1], entry.eos_ids, **kw
    )
    single = io.decode_batch(
        model, prompts[1:], 8, io.multinomial_chooser, [1], entry.eos_ids, **kw
    )
    assert out.ids[1] == single.ids[0]
    assert all(0 <= t < entry.real_vocab_size for ids in out.ids for t in ids)
    scores = io.score_texts(model, prompts[0], [out.ids[0]], **kw)[0]
    np.testing.assert_allclose(scores.entropy, out.entropy[0], rtol=1e-3)
    assert (scores.p_obs > 0).all()


@pytest.mark.parametrize(
    ("device", "expected"), [("cuda", 0), ("cuda:0", 0), ("cuda:3", 3)]
)
def test_cuda_index_bare_cuda_is_first_visible_gpu(device: str, expected: int):
    from senior_design_ai_safety.ppw_hf_io import cuda_index

    assert cuda_index(device) == expected


def test_decode_batch_no_eos_left_padded_runs_full_budget(tok, qwen) -> None:
    prompts = _prompts(tok)
    assert len({len(p) for p in prompts}) == 3
    out = io.decode_batch(
        qwen,
        prompts,
        8,
        io.multinomial_chooser,
        [1, 2, 3],
        (),
        real_vocab_size=len(tok),
    )
    assert [len(x) for x in out.ids] == [8, 8, 8]
    assert out.hit_eos == [False, False, False]


@pytest.mark.parametrize("bad", [(-1,), (10**9,)])
def test_decode_batch_rejects_non_vocab_eos_ids(tok, qwen, bad) -> None:
    with pytest.raises(ValueError, match="eos_ids"):
        io.decode_batch(
            qwen,
            _prompts(tok),
            4,
            io.multinomial_chooser,
            [1, 2, 3],
            bad,
            real_vocab_size=len(tok),
        )
