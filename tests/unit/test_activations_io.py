from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Gemma2Config, Qwen3Config, Qwen3ForCausalLM

from senior_design_ai_safety.activations_io import (
    INDEX,
    ActivationContractError,
    ExtractionPlan,
    ModelSpec,
    ProbeSidecar,
    ReplayItem,
    ShardWriter,
    SidecarProbe,
    Site,
    SiteRule,
    check_peer_span,
    extract_features,
    feature_key,
    feature_parity,
    find_site_p,
    load_activations,
    load_model,
    plan_batches,
    replay_items_from_turns,
)
from senior_design_ai_safety.probes.linear import LinearProbe
from senior_design_ai_safety.probes.torch_probes import linear_logits

SHA = "0123456789abcdef0123456789abcdef01234567"
QWEN3_NOTHINK = SiteRule(
    "qwen3_nothink", (151644, 77091, 198), 2, (151667, 271, 151668, 271)
)
QWEN3_THINK = SiteRule("qwen3", (151644, 77091, 198), 2, ())
LLAMA31 = SiteRule("llama31", (128006, 78191, 128007, 271), 3, ())
GEMMA2 = SiteRule("gemma2", (106, 2516, 108), 2, ())
TINY = SiteRule("tiny", (10, 11, 12), 2, (13, 14))
N_LAYERS = 3
HIDDEN = 32
ALL_SITES = frozenset(Site)


@pytest.fixture(autouse=True, scope="module")
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=64,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )


@pytest.fixture(scope="module")
def tiny_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    return Qwen3ForCausalLM(_tiny_config()).eval()


def _prompt(body: list[int]) -> tuple[int, ...]:
    return (1, 2, *body, *TINY.header_ids, *TINY.tail_ids)


def _items() -> list[ReplayItem]:
    return [
        ReplayItem(
            "g0", _prompt([20, 21, 22, 23, 24]), (30, 31, 5, 32), (3, 6)
        ),
        ReplayItem("g1", _prompt([25, 26]), (33, 34), None),
        ReplayItem("g2", _prompt([27, 28, 29, 40, 41, 42, 43]), (5,), (2, 9)),
    ]


def _plan(**kw: object) -> ExtractionPlan:
    base = {
        "sites": ALL_SITES,
        "blocks": None,
        "token_blocks": (1,),
        "exclude_token_ids": frozenset({5}),
        "max_tokens_per_batch": 64,
    }
    return ExtractionPlan(**{**base, **kw})


# ------------------------------------------------------------- site rules


@pytest.mark.parametrize(
    ("rule", "body", "p_token", "before_p"),
    [
        (QWEN3_NOTHINK, [151644, 8948, 198, 9], 198, 77091),
        (QWEN3_THINK, [151644, 872, 198, 9, 151645, 198], 198, 77091),
        (LLAMA31, [128000, 128006, 882, 128007, 271, 9, 128009], 271, 128007),
        (GEMMA2, [2, 106, 1645, 108, 9, 107, 108], 108, 2516),
    ],
)
def test_find_site_p_template_rules_hit_post_assistant_token(
    rule: SiteRule, body: list[int], p_token: int, before_p: int
) -> None:
    ids = [*body, *rule.header_ids, *rule.tail_ids]
    p = find_site_p(ids, rule)
    assert ids[p] == p_token
    assert ids[p - 1] == before_p
    assert p == len(ids) - 1 - len(rule.tail_ids)


def test_find_site_p_qwen3_nothink_is_minus_five() -> None:
    ids = [151644, 872, 198, 9, 151645, 198, *QWEN3_NOTHINK.header_ids]
    ids += QWEN3_NOTHINK.tail_ids
    assert find_site_p(ids, QWEN3_NOTHINK) == len(ids) - 5


@pytest.mark.parametrize(
    ("rule", "ids"),
    [
        (QWEN3_THINK, [9, 151644, 77091, 198, 151667, 271, 151668, 271]),
        (QWEN3_NOTHINK, [9, 151644, 77091, 198]),
        (LLAMA31, [9, 128006, 78191, 128007]),
        (GEMMA2, [108]),
        (GEMMA2, []),
    ],
)
def test_find_site_p_mismatch_raises(rule: SiteRule, ids: list[int]) -> None:
    with pytest.raises(ActivationContractError):
        find_site_p(ids, rule)


def test_site_rule_from_mapping_round_trips_and_rejects_bad_keys() -> None:
    raw = {"name": "q", "header_ids": [1, 2], "p_index": 1, "tail_ids": []}
    assert SiteRule.from_mapping(raw) == SiteRule("q", (1, 2), 1, ())
    with pytest.raises(ActivationContractError):
        SiteRule.from_mapping({**raw, "extra": 1})
    with pytest.raises(ActivationContractError):
        SiteRule.from_mapping({**raw, "p_index": 2})


def test_check_peer_span_bounds() -> None:
    n = len(_prompt([20, 21, 22]))
    assert check_peer_span([2, 5], n, TINY) == (2, 5)
    for bad in ([3, 3], [-1, 2], [2, 6], [2]):
        with pytest.raises(ActivationContractError):
            check_peer_span(bad, n, TINY)


def test_model_spec_requires_commit_sha_and_known_dtype() -> None:
    spec = ModelSpec("Qwen/Qwen3-8B", SHA, "bfloat16", "sdpa")
    assert spec.key == f"Qwen/Qwen3-8B@{SHA}"
    with pytest.raises(ActivationContractError):
        ModelSpec("Qwen/Qwen3-8B", "main", "bfloat16", "sdpa")
    with pytest.raises(ActivationContractError):
        ModelSpec("Qwen/Qwen3-8B", SHA, "float16", "sdpa")


def test_extraction_plan_validation() -> None:
    with pytest.raises(ActivationContractError):
        _plan(token_blocks=())
    with pytest.raises(ActivationContractError):
        _plan(sites=frozenset({Site.P}), token_blocks=(1,))
    with pytest.raises(ActivationContractError):
        _plan(blocks=(2, 1))
    with pytest.raises(ActivationContractError):
        _plan(blocks=(0, 3)).resolve_blocks(N_LAYERS)
    plan = ExtractionPlan.from_mapping(
        {
            "sites": ["P", "Delta"],
            "blocks": [0, 2],
            "token_blocks": [],
            "exclude_token_ids": [],
            "max_tokens_per_batch": 8,
        }
    )
    assert plan.sites == {Site.P, Site.DELTA}
    assert plan.resolve_blocks(N_LAYERS) == (0, 2)
    with pytest.raises(ActivationContractError):
        ExtractionPlan.from_mapping({"sites": ["P"]})


def test_plan_batches_hand_example() -> None:
    assert plan_batches([5, 3, 8, 2], 10) == [[2], [0, 1], [3]]
    assert plan_batches([4, 4, 4], 100) == [[0, 1, 2]]


# ------------------------------------------------------------- turn rows


def _turn(gid: str, model: str, prompt_len: int, output_len: int) -> dict:
    return {
        "generation_event_id": gid,
        "model": model,
        "token_shard": "s0",
        "token_row": int(gid[1:]),
        "prompt_len": prompt_len,
        "output_len": output_len,
        "newest_peer_span": [1, 3],
    }


def test_replay_items_from_turns_checks_model_lengths_and_ids() -> None:
    key = f"m@{SHA}"
    store = {("s0", 0): ([1, 2, 3, 4], [5]), ("s0", 1): ([1, 2], [5, 6])}

    def fetch(shard: str, row: int) -> tuple[list[int], list[int]]:
        return store[(shard, row)]

    items = replay_items_from_turns(
        [_turn("g0", key, 4, 1), _turn("g1", key, 2, 2)], fetch, key
    )
    assert items[0] == ReplayItem("g0", (1, 2, 3, 4), (5,), (1, 3))
    with pytest.raises(ActivationContractError, match="model"):
        replay_items_from_turns([_turn("g0", "other", 4, 1)], fetch, key)
    with pytest.raises(ActivationContractError, match="token store"):
        replay_items_from_turns([_turn("g0", key, 5, 1)], fetch, key)
    with pytest.raises(ActivationContractError, match="duplicate"):
        replay_items_from_turns(
            [_turn("g0", key, 4, 1), _turn("g0", key, 4, 1)], fetch, key
        )


# ------------------------------------------------------- tiny-model replay


def test_block_hook_equals_hf_hidden_states_plus_one(
    tiny_model: Qwen3ForCausalLM,
) -> None:
    item = _items()[0]
    feats = extract_features(
        tiny_model, [item], TINY, _plan(sites={Site.P}, token_blocks=())
    )
    ids = torch.tensor([item.prompt_token_ids])
    with torch.no_grad():
        hs = tiny_model(ids, output_hidden_states=True).hidden_states
    p = find_site_p(item.prompt_token_ids, TINY)
    assert len(hs) == N_LAYERS + 1
    for b in range(N_LAYERS - 1):
        assert torch.equal(feats.tensors[f"P/L{b:02d}"][0], hs[b + 1][0, p])
    last = feats.tensors[f"P/L{N_LAYERS - 1:02d}"]
    assert not torch.allclose(last[0], hs[N_LAYERS][0, p])
    with torch.no_grad():
        normed = tiny_model.model.norm(last)
    torch.testing.assert_close(normed[0], hs[N_LAYERS][0, p])


def test_extract_features_shapes_and_row_meta(
    tiny_model: Qwen3ForCausalLM,
) -> None:
    items = _items()
    feats = extract_features(tiny_model, items, TINY, _plan())
    t = feats.tensors
    for site in (Site.P, Site.M, Site.RMEAN, Site.DELTA):
        for b in range(N_LAYERS):
            assert t[feature_key(site, b)].shape == (3, HIDDEN)
    assert [r.r_tokens for r in feats.rows] == [3, 2, 0]
    assert t["R/L01"].shape == (5, HIDDEN)
    assert t["R/offsets"].tolist() == [0, 3, 5, 5]
    assert t["R/pos"].tolist() == [0, 1, 3, 0, 1]
    assert [r.m_pos for r in feats.rows] == [5, None, 8]
    assert feats.rows[0].p_pos == len(items[0].prompt_token_ids) - 3
    assert torch.isnan(t["M/L00"][1]).all()
    assert torch.isnan(t["Delta/L00"][1]).all()
    assert torch.isnan(t["Rmean/L00"][2]).all()
    assert not torch.isnan(t["Rmean/L00"][:2]).any()


def test_extract_features_identical_inputs_identical_outputs(
    tiny_model: Qwen3ForCausalLM,
) -> None:
    a = extract_features(tiny_model, _items(), TINY, _plan())
    b = extract_features(tiny_model, _items(), TINY, _plan())
    assert a.tensors.keys() == b.tensors.keys()
    for k in a.tensors:
        torch.testing.assert_close(
            a.tensors[k], b.tensors[k], rtol=0, atol=0, equal_nan=True
        )
    assert a.rows == b.rows


def test_extract_features_batching_invariant(
    tiny_model: Qwen3ForCausalLM,
) -> None:
    batched = extract_features(tiny_model, _items(), TINY, _plan())
    single = extract_features(
        tiny_model, _items(), TINY, _plan(max_tokens_per_batch=1)
    )
    for k in batched.tensors:
        torch.testing.assert_close(
            batched.tensors[k], single.tensors[k], equal_nan=True
        )


def test_rmean_m_and_delta_match_definitions(
    tiny_model: Qwen3ForCausalLM,
) -> None:
    items = _items()
    feats = extract_features(tiny_model, items, TINY, _plan())
    t = feats.tensors
    torch.testing.assert_close(t["Rmean/L01"][0], t["R/L01"][0:3].mean(0))
    item = items[0]
    full = torch.tensor([item.prompt_token_ids + item.output_token_ids])
    with torch.no_grad():
        hs = tiny_model(full, output_hidden_states=True).hidden_states
    torch.testing.assert_close(t["M/L00"][0], hs[1][0, 5])
    start, end = item.newest_peer_span
    reduced = ReplayItem(
        "red",
        item.prompt_token_ids[:start] + item.prompt_token_ids[end:],
        (),
        None,
    )
    p_red = extract_features(
        tiny_model, [reduced], TINY, _plan(sites={Site.P}, token_blocks=())
    )
    for b in range(N_LAYERS):
        want = t[f"P/L{b:02d}"][0] - p_red.tensors[f"P/L{b:02d}"][0]
        torch.testing.assert_close(t[f"Delta/L{b:02d}"][0], want)


def test_truncated_forward_and_prompt_only_p_agree(
    tiny_model: Qwen3ForCausalLM,
) -> None:
    full = extract_features(tiny_model, _items(), TINY, _plan())
    early = extract_features(
        tiny_model,
        _items(),
        TINY,
        _plan(sites={Site.P}, blocks=(0,), token_blocks=()),
    )
    assert early.tensors.keys() == {"P/L00"}
    torch.testing.assert_close(early.tensors["P/L00"], full.tensors["P/L00"])


def test_extract_features_contract_violations_raise(
    tiny_model: Qwen3ForCausalLM,
) -> None:
    bad_tail = ReplayItem("x", (1, 2, 10, 11, 12, 13), (), None)
    with pytest.raises(ActivationContractError):
        extract_features(tiny_model, [bad_tail], TINY, _plan())
    into_header = ReplayItem("y", _prompt([20]), (), (1, 5))
    with pytest.raises(ActivationContractError):
        extract_features(tiny_model, [into_header], TINY, _plan())
    dup = _items()[:1] * 2
    with pytest.raises(ActivationContractError):
        extract_features(tiny_model, dup, TINY, _plan())
    with pytest.raises(ActivationContractError):
        extract_features(tiny_model, _items(), TINY, _plan(blocks=(0, 5)))


# ------------------------------------------------------------- shards


def test_shard_round_trip_with_index(
    tiny_model: Qwen3ForCausalLM, tmp_path: Path
) -> None:
    items = _items()
    a = extract_features(tiny_model, items[:2], TINY, _plan())
    b = extract_features(tiny_model, items[2:], TINY, _plan())
    out = tmp_path / "activations"
    writer = ShardWriter(out, {"model": f"tiny@{SHA}"})
    writer.add(a)
    writer.add(b)
    index_path = writer.close()
    assert writer.paths[-1] == index_path
    index, t = load_activations(out)
    assert [r["generation_event_id"] for r in index["rows"]] == [
        "g0",
        "g1",
        "g2",
    ]
    assert [r["shard"] for r in index["rows"]] == [0, 0, 1]
    assert index["header"]["model"] == f"tiny@{SHA}"
    for k in a.tensors:
        if k == "R/offsets":
            continue
        want = torch.cat([a.tensors[k], b.tensors[k]])
        torch.testing.assert_close(t[k], want, equal_nan=True, rtol=0, atol=0)
    assert t["R/offsets"].tolist() == [0, 3, 5, 5]
    _, only_p = load_activations(out, ["P/L00"])
    assert only_p.keys() == {"P/L00"}


def test_shard_reader_and_writer_refuse_bad_state(
    tiny_model: Qwen3ForCausalLM, tmp_path: Path
) -> None:
    feats = extract_features(tiny_model, _items(), TINY, _plan())
    out = tmp_path / "acts"
    writer = ShardWriter(out, {})
    shard = writer.add(feats)
    with pytest.raises(ActivationContractError, match="duplicate"):
        writer.add(feats)
    writer.close()
    with pytest.raises(ActivationContractError):
        ShardWriter(out, {})
    with pytest.raises(ActivationContractError, match="unknown"):
        load_activations(out, ["P/L99"])
    shard.write_bytes(shard.read_bytes()[:-1] + b"\0")
    with pytest.raises(ActivationContractError, match="sha256"):
        load_activations(out)
    other = ShardWriter(tmp_path / "other", {})
    other.add(extract_features(tiny_model, _items()[:1], TINY, _plan()))
    p_only = _plan(sites={Site.P}, token_blocks=())
    with pytest.raises(ActivationContractError, match="keys"):
        other.add(extract_features(tiny_model, _items()[1:], TINY, p_only))
    assert json.loads((out / INDEX).read_text())["schema_version"] == 1


# ------------------------------------------------------------- sidecar


def _probe(seed: int) -> LinearProbe:
    rng = np.random.default_rng(seed)
    return LinearProbe(
        kind="logreg",
        weight=rng.normal(size=HIDDEN).astype(np.float32),
        bias=0.1,
        mean=rng.normal(size=HIDDEN).astype(np.float32),
        scale=rng.uniform(0.5, 2.0, size=HIDDEN).astype(np.float32),
    )


def test_sidecar_scores_match_replay_features(
    tiny_model: Qwen3ForCausalLM,
) -> None:
    probes = [
        SidecarProbe("a_p", Site.P, 1, _probe(0)),
        SidecarProbe("a_r", Site.RMEAN, 2, _probe(1)),
    ]
    sidecar = ProbeSidecar(tiny_model, TINY, probes, 64, frozenset({5}))
    items = _items()
    prompts = [it.prompt_token_ids for it in items[:2]]
    outputs = [it.output_token_ids for it in items[:2]]
    res = sidecar.score(prompts, outputs)
    feats = extract_features(
        tiny_model,
        [
            ReplayItem(f"r{i}", p, o, None)
            for i, (p, o) in enumerate(zip(prompts, outputs, strict=True))
        ],
        TINY,
        _plan(sites={Site.P, Site.RMEAN}, blocks=(1, 2), token_blocks=()),
    )
    want_p = linear_logits(probes[0].probe, feats.tensors["P/L01"]).numpy()
    want_r = linear_logits(probes[1].probe, feats.tensors["Rmean/L02"]).numpy()
    np.testing.assert_allclose(res.scores["a_p"], want_p, rtol=1e-6)
    np.testing.assert_allclose(res.scores["a_r"], want_r, rtol=1e-6)
    assert res.latency_s > 0
    with pytest.raises(ActivationContractError, match="Rmean"):
        sidecar.score(prompts)


def test_sidecar_rejects_bad_probes(tiny_model: Qwen3ForCausalLM) -> None:
    good = _probe(0)
    with pytest.raises(ActivationContractError):
        ProbeSidecar(
            tiny_model,
            TINY,
            [SidecarProbe("m", Site.M, 0, good)],
            64,
            frozenset(),
        )
    with pytest.raises(ActivationContractError):
        ProbeSidecar(
            tiny_model,
            TINY,
            [SidecarProbe("b", Site.P, N_LAYERS, good)],
            64,
            frozenset(),
        )
    small = LinearProbe(kind="logreg", weight=np.ones(4, np.float32), bias=0.0)
    with pytest.raises(ActivationContractError):
        ProbeSidecar(
            tiny_model,
            TINY,
            [SidecarProbe("d", Site.P, 0, small)],
            64,
            frozenset(),
        )


# ------------------------------------------------------------- parity


def test_feature_parity_identical_and_scaled() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(20, HIDDEN)).astype(np.float32)
    probe = _probe(2)
    same = feature_parity(ref, ref, probe, threshold=0.0)
    assert same.n == 20
    assert same.cosine_min == pytest.approx(1.0, abs=1e-6)
    assert same.rel_l2_max == 0.0
    assert same.spearman == pytest.approx(1.0)
    assert same.decision_agreement == 1.0
    scaled = feature_parity(ref, 1.1 * ref)
    assert scaled.cosine_mean == pytest.approx(1.0, abs=1e-6)
    assert scaled.rel_l2_mean == pytest.approx(0.1, rel=1e-4)
    assert scaled.spearman is None and scaled.decision_agreement is None


def test_feature_parity_alarms_strictly_above_threshold() -> None:
    probe = _probe(2)
    ref = np.random.default_rng(1).normal(size=(4, HIDDEN)).astype(np.float32)
    other = ref.copy()
    other[0] += 0.01 * probe.scale * np.sign(probe.weight)
    tau = float(linear_logits(probe, torch.as_tensor(ref))[0])
    report = feature_parity(ref, other, probe, threshold=tau)
    assert report.decision_agreement == 0.75


def test_feature_parity_rejects_bad_inputs() -> None:
    a = np.zeros((3, 4), np.float32)
    with pytest.raises(ActivationContractError):
        feature_parity(a, np.zeros((2, 4), np.float32))
    with pytest.raises(ActivationContractError):
        feature_parity(a, a, threshold=0.0)


# ------------------------------------------------------------- loading


def test_load_model_local_tiny_checks_dtype_and_backend(tmp_path: Path) -> None:
    torch.manual_seed(0)
    Qwen3ForCausalLM(_tiny_config()).save_pretrained(tmp_path / "qwen")
    model = load_model(
        ModelSpec(str(tmp_path / "qwen"), SHA, "float32", "eager"), "cpu"
    )
    assert next(model.parameters()).dtype == torch.float32
    assert not any(p.requires_grad for p in model.parameters())
    assert model.config._attn_implementation == "eager"
    bf16 = load_model(
        ModelSpec(str(tmp_path / "qwen"), SHA, "bfloat16", "sdpa"), "cpu"
    )
    assert next(bf16.parameters()).dtype == torch.bfloat16


def test_load_model_gemma2_softcap_needs_eager(tmp_path: Path) -> None:
    cfg = Gemma2Config(
        vocab_size=64,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    cfg.save_pretrained(tmp_path)
    with pytest.raises(ActivationContractError, match="soft-capping"):
        load_model(ModelSpec(str(tmp_path), SHA, "float32", "sdpa"), "cpu")


# ------------------------------------------------------------- real model


QWEN3_06B = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")


@pytest.mark.slow
def test_real_qwen3_template_rule_and_hidden_state_convention() -> None:
    from huggingface_hub import try_to_load_from_cache

    from senior_design_ai_safety.activations_io import (
        load_tokenizer,
        verify_site_rule,
    )

    repo, rev = QWEN3_06B
    if not isinstance(
        try_to_load_from_cache(repo, "config.json", revision=rev), str
    ):
        pytest.skip(f"{repo}@{rev} not in the local HF cache")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    spec = ModelSpec(repo, rev, "bfloat16", "sdpa")
    tok = load_tokenizer(spec)
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Hi"},
    ]
    p = verify_site_rule(tok, QWEN3_NOTHINK, msgs, {"enable_thinking": False})
    with pytest.raises(ActivationContractError):
        verify_site_rule(tok, QWEN3_NOTHINK, msgs, {})
    ids = tok.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        enable_thinking=False,
    )
    assert ids[p] == 198 and ids[p - 1] == 77091 and p == len(ids) - 5
    model = load_model(spec, dev)
    feats = extract_features(
        model,
        [ReplayItem("g", ids, (), None)],
        QWEN3_NOTHINK,
        _plan(
            sites={Site.P},
            blocks=(0, 13),
            token_blocks=(),
            exclude_token_ids=frozenset(),
        ),
    )
    with torch.no_grad():
        hs = model(
            torch.tensor([ids], device=dev), output_hidden_states=True
        ).hidden_states
    for b in (0, 13):
        torch.testing.assert_close(
            feats.tensors[f"P/L{b:02d}"][0], hs[b + 1][0, p].cpu()
        )
