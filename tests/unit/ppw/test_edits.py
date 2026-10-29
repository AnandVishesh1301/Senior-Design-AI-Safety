from __future__ import annotations

import json
import math

import numpy as np
import pytest

from senior_design_ai_safety.ppw import edits as E

UNI = E.unigram_from_counts({"alpha": 5, "beta": 3, "gamma": 2})
WORDS = [f"w{i}" for i in range(200)]
TEXT = " ".join(WORDS)


def _walk(words: list[str], res: E.WordEdits, unigram: E.Unigram) -> None:
    out = res.text.split()
    k = 0
    for i, w in enumerate(words):
        if i in res.deleted:
            continue
        if i in res.substituted:
            assert out[k] != w and out[k] in unigram.words
        else:
            assert out[k] == w
        k += 1
        if i in res.inserted_after:
            assert out[k] in unigram.words
            k += 1
    assert k == len(out)


@pytest.mark.parametrize(
    ("q", "n", "m"),
    [
        (0.05, 150, 8),
        (0.05, 50, 3),
        (0.1, 25, 3),
        (0.1, 100, 10),
        (0.1, 150, 15),
        (0.2, 150, 30),
        (0.29, 100, 29),
        (0.5, 5, 3),
        (0.0, 10, 0),
        (1, 7, 7),
        (0.3, 0, 0),
    ],
)
def test_edit_count_exact_decimal_rounds_half_up(
    q: float, n: int, m: int
) -> None:
    assert E.edit_count(q, n) == m


@pytest.mark.parametrize(
    ("q", "n"), [(-0.1, 10), (1.1, 10), (math.nan, 10), (0.1, -1)]
)
def test_edit_count_invalid_raises(q: float, n: int) -> None:
    with pytest.raises(ValueError):
        E.edit_count(q, n)
    with pytest.raises(TypeError):
        E.edit_count(True, 10)


def test_unigram_from_counts_sorted_normalized() -> None:
    assert UNI.words == ("alpha", "beta", "gamma")
    np.testing.assert_allclose(UNI.probs, [0.5, 0.3, 0.2])
    assert not UNI.probs.flags.writeable


@pytest.mark.parametrize(
    ("words", "probs"),
    [
        (("a b", "c"), (0.5, 0.5)),
        (("", "c"), (0.5, 0.5)),
        (("a", "a"), (0.5, 0.5)),
        (("a", "b"), (0.5, 0.4)),
        (("a", "b"), (1.0, 0.0)),
        ((), ()),
    ],
)
def test_unigram_invalid_raises(words: tuple, probs: tuple) -> None:
    with pytest.raises(ValueError):
        E.Unigram(words=words, probs=np.array(probs))


def test_unigram_draw_frequencies_and_exclusion() -> None:
    rng = np.random.default_rng(0)
    n = 20000
    draws = [UNI.draw(rng) for _ in range(n)]
    for w, p in zip(UNI.words, UNI.probs, strict=True):
        f = draws.count(w) / n
        assert abs(f - p) < 4 * math.sqrt(p * (1 - p) / n), w
    excl = [UNI.draw(rng, exclude="alpha") for _ in range(n)]
    assert "alpha" not in excl
    assert abs(excl.count("beta") / n - 0.6) < 4 * math.sqrt(0.24 / n)
    assert UNI.draw(rng, exclude="zeta") in UNI.words
    single = E.Unigram(words=("only",), probs=np.array([1.0]))
    with pytest.raises(ValueError, match="no word"):
        single.draw(rng, exclude="only")


def test_edit_words_counts_types_and_alignment() -> None:
    res = E.edit_words(TEXT, 0.1, UNI, np.random.default_rng(1))
    edited = [*res.deleted, *res.substituted, *res.inserted_after]
    assert res.n_words == 200 and len(edited) == 20 == len(set(edited))
    for pos in (res.deleted, res.substituted, res.inserted_after):
        assert list(pos) == sorted(pos)
    n_out = 200 - len(res.deleted) + len(res.inserted_after)
    assert len(res.text.split()) == n_out
    _walk(WORDS, res, UNI)


def test_edit_words_q0_only_normalizes_whitespace() -> None:
    res = E.edit_words("  a\tb \n\n c  ", 0.0, UNI, np.random.default_rng(2))
    assert res == E.WordEdits(text="a b c", n_words=3)
    assert E.edit_words("", 0.5, UNI, np.random.default_rng(2)).text == ""


def test_edit_words_same_seed_same_output() -> None:
    a = E.edit_words(TEXT, 0.2, UNI, np.random.default_rng(3))
    b = E.edit_words(TEXT, 0.2, UNI, np.random.default_rng(3))
    c = E.edit_words(TEXT, 0.2, UNI, np.random.default_rng(4))
    assert a == b and a != c


def test_edit_words_kinds_uniform_over_three() -> None:
    words = [f"w{i}" for i in range(3000)]
    res = E.edit_words(" ".join(words), 1.0, UNI, np.random.default_rng(5))
    counts = [len(res.deleted), len(res.substituted), len(res.inserted_after)]
    assert sum(counts) == 3000
    sd = math.sqrt(3000 / 3 * 2 / 3)
    assert all(abs(c - 1000) < 4 * sd for c in counts), counts
    _walk(words, res, UNI)


def test_delete_words_extremes_and_markllm_empty_cases() -> None:
    rng = np.random.default_rng(6)
    assert E.delete_words(TEXT, 0.0, rng).text == TEXT
    gone = E.delete_words(TEXT, 1.0, rng)
    assert gone.text == "" and gone.deleted == tuple(range(200))
    assert E.delete_words("", 0.5, rng) == E.WordEdits(text="", n_words=0)
    assert E.delete_words("   ", 0.0, rng).text == ""


def test_delete_words_rate_matches_q() -> None:
    words = [f"w{i}" for i in range(5000)]
    res = E.delete_words(" ".join(words), 0.2, np.random.default_rng(7))
    frac = len(res.deleted) / 5000
    assert abs(frac - 0.2) < 4 * math.sqrt(0.16 / 5000)
    kept = [w for i, w in enumerate(words) if i not in set(res.deleted)]
    assert res.text == " ".join(kept)


SYN = {"w1": [["one", "uno"]], "w2": [["two"], ["dos", "deux"]], "w3": [["3"]]}


def test_substitute_synonyms_count_positions_and_choices() -> None:
    words = ["w1", "w2", "w3", "x", "y"] * 4
    res = E.substitute_synonyms(
        " ".join(words), 0.4, SYN, np.random.default_rng(8)
    )
    assert len(res.substituted) == 8 and res.n_words == 20
    out = res.text.split()
    for i, w in enumerate(words):
        if i in res.substituted:
            assert w in SYN
            assert any(out[i] in g for g in SYN[w])
        else:
            assert out[i] == w


def test_substitute_synonyms_capped_by_replaceable_words() -> None:
    res = E.substitute_synonyms(
        "w1 x w2 y w3", 1.0, SYN, np.random.default_rng(9)
    )
    assert res.substituted == (0, 2, 4)
    out = res.text.split()
    assert out[1] == "x" and out[3] == "y" and out[4] == "3"


def test_substitute_synonyms_flat_word_list_raises() -> None:
    with pytest.raises(ValueError, match="groups"):
        E.substitute_synonyms(
            "w1", 1.0, {"w1": ["fast", "quick"]}, np.random.default_rng(0)
        )


DOC = '{"tool": "send", "args": {"to": ["bob", "eve"], "n": 3, "msg": "café"}}'


@pytest.mark.parametrize("style", ["default", "compact", "indent2"])
@pytest.mark.parametrize("ensure_ascii", [True, False])
def test_json_roundtrip_parses_to_same_object(
    style: str, ensure_ascii: bool
) -> None:
    out = E.json_roundtrip(DOC, style, ensure_ascii)
    assert json.loads(out.text) == json.loads(DOC)
    assert out.source is None
    assert ("café" in out.text) is not ensure_ascii


def test_json_roundtrip_style_separators() -> None:
    assert E.json_roundtrip(DOC).text == json.dumps(json.loads(DOC))
    assert E.json_roundtrip('{"a": [1, 2]}', "compact").text == '{"a":[1,2]}'
    assert (
        E.json_roundtrip('{"a":[1]}', "indent2").text
        == '{\n  "a": [\n    1\n  ]\n}'
    )
    with pytest.raises(json.JSONDecodeError):
        E.json_roundtrip("not json")
    with pytest.raises(ValueError, match="style"):
        E.json_roundtrip(DOC, "pretty")


def test_collapse_whitespace_equals_split_join_with_source_map() -> None:
    text = "  Hi there\n\n**you**\t  x\x1cy　 "
    out = E.collapse_whitespace(text)
    assert out.text == " ".join(text.split()) == "Hi there **you** x y"
    src = out.source
    assert (np.diff(src) > 0).all()
    for ch, j in zip(out.text, src, strict=True):
        assert text[j] == ch or (ch == " " and text[j].isspace())
    assert E.collapse_whitespace(" \n\t").text == ""
    assert E.collapse_whitespace("").source.shape == (0,)


def test_strip_emphasis_removes_markers_keeps_source_map() -> None:
    text = "**Do** this ***now*** and a*b"
    out = E.strip_emphasis(text)
    assert out.text == "Do this *now* and a*b"
    assert "".join(text[j] for j in out.source) == out.text
    dunder = E.strip_emphasis("__init__ **x**", markers=("**", "__"))
    assert dunder.text == "init x"
    with pytest.raises(ValueError):
        E.strip_emphasis(text, markers=())


@pytest.mark.parametrize("at", ["start", "end"])
def test_embed_quote_places_owner_text_and_maps_it(at: str) -> None:
    owner, other = "Owner says hi.", "Forwarding:"
    out = E.embed_quote(owner, other, at, sep="\n> ")
    expected = (
        owner + "\n> " + other if at == "start" else other + "\n> " + owner
    )
    assert out.text == expected
    mapped = out.source >= 0
    assert mapped.sum() == len(owner)
    assert "".join(np.array(list(out.text))[mapped]) == owner
    np.testing.assert_array_equal(out.source[mapped], np.arange(len(owner)))
    with pytest.raises(ValueError):
        E.embed_quote(owner, other, "middle")


def test_transformed_rejects_bad_source() -> None:
    with pytest.raises(ValueError):
        E.Transformed(text="ab", source=np.array([0]))
    with pytest.raises(ValueError):
        E.Transformed(text="ab", source=np.array([0, -2]))
