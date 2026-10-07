from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from senior_design_ai_safety.probes.linear import LinearProbe
from senior_design_ai_safety.probes.torch_probes import (
    AttentionProbe,
    AttentionProbeConfig,
    AttnAggregation,
    PackedSequences,
    ProbeInputError,
    TokenAggregation,
    TokenLinearConfig,
    TsinghuaConfig,
    aggregate_token_scores,
    linear_logits,
    train_attention_probe,
    train_token_linear,
    train_tsinghua_linear,
)

D = 8


@pytest.fixture(autouse=True, scope="module")
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _planted_vectors(
    n: int, seed: int, shift: float = 6.0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(n, generator=g) < 0.3).long()
    x = torch.randn(n, D, generator=g) * 2.0 + 5.0
    x[:, 0] += shift * y
    return x, y


def _planted_sequences(
    n: int, seed: int
) -> tuple[PackedSequences, torch.Tensor]:
    """Positives hide one needle token (+5 on feature 0) among noise."""
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(n, generator=g) < 0.5).long()
    lengths = torch.randint(3, 16, (n,), generator=g)
    tokens = torch.randn(int(lengths.sum()), D, generator=g)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)])
    for i in torch.nonzero(y).flatten().tolist():
        j = int(torch.randint(int(lengths[i]), (1,), generator=g))
        tokens[offsets[i] + j, 0] += 5.0
    return PackedSequences(tokens, offsets), y


TSINGHUA = TsinghuaConfig(
    lr=1e-2,
    batch_size=64,
    epochs=20,
    weight_decay=0.0,
    pos_weight_auto=True,
    std_floor=1e-8,
)


def _attn_cfg(agg: AttnAggregation, steps: int = 150) -> AttentionProbeConfig:
    return AttentionProbeConfig(
        mlp_width=16,
        n_heads=3,
        window=4,
        lr=3e-2,
        weight_decay=3e-3,
        betas=(0.9, 0.999),
        steps=steps,
        train_aggregation=agg,
        standardize=True,
    )


def test_linear_logits_matches_numpy_score() -> None:
    rng = np.random.default_rng(0)
    probe = LinearProbe(
        kind="logreg",
        weight=rng.normal(size=D).astype(np.float32),
        bias=0.3,
        mean=rng.normal(size=D).astype(np.float32),
        scale=rng.uniform(0.5, 2, size=D).astype(np.float32),
    )
    x = rng.normal(size=(5, D)).astype(np.float32)
    got = linear_logits(probe, torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(got, probe.score(x), rtol=1e-6, atol=1e-6)


def test_linear_logits_wrong_dim_raises() -> None:
    probe = LinearProbe(kind="logreg", weight=np.ones(D, np.float32), bias=0.0)
    with pytest.raises(ProbeInputError):
        linear_logits(probe, torch.zeros(2, D + 1))


@pytest.mark.parametrize(
    "offsets",
    [[1, 3], [0, 2], [0, 3, 3], [0, 3, 1]],
)
def test_packed_sequences_bad_offsets_raise(offsets: list[int]) -> None:
    with pytest.raises(ProbeInputError):
        PackedSequences(torch.zeros(3, D), torch.tensor(offsets))


def test_tsinghua_learns_planted_direction_and_is_seeded() -> None:
    x, y = _planted_vectors(600, seed=1)
    xt, yt = _planted_vectors(400, seed=2)
    probe = train_tsinghua_linear(x, y, TSINGHUA, seed=7)
    again = train_tsinghua_linear(x, y, TSINGHUA, seed=7)
    other = train_tsinghua_linear(x, y, TSINGHUA, seed=8)
    auc = roc_auc_score(yt.numpy(), probe.score(xt.numpy()))
    assert auc > 0.95
    np.testing.assert_array_equal(probe.weight, again.weight)
    assert not np.array_equal(probe.weight, other.weight)
    np.testing.assert_allclose(probe.scale, x.std(0).numpy(), rtol=1e-6)
    np.testing.assert_allclose(probe.mean, x.mean(0).numpy(), rtol=1e-6)
    assert probe.meta["recipe"] == "b3_tsinghua"
    assert probe.meta["seed"] == 7


def test_tsinghua_single_class_raises() -> None:
    x, _ = _planted_vectors(50, seed=1)
    with pytest.raises(ProbeInputError):
        train_tsinghua_linear(x, torch.zeros(50), TSINGHUA, seed=0)


def test_tsinghua_config_invalid_raises() -> None:
    with pytest.raises(ProbeInputError):
        TsinghuaConfig(
            lr=0.0,
            batch_size=64,
            epochs=20,
            weight_decay=0.0,
            pos_weight_auto=True,
            std_floor=1e-8,
        )


def test_token_linear_matches_sklearn_objective() -> None:
    seqs, y = _planted_sequences(120, seed=3)
    cfg = TokenLinearConfig(
        c=0.1, fit_intercept=False, max_iter=500, tolerance=1e-7
    )
    probe = train_token_linear(seqs, y, cfg)
    x = seqs.tokens.numpy()
    xs = (x - x.mean(0)) / x.std(0)
    y_tok = np.repeat(y.numpy(), seqs.lengths.numpy())
    ref = LogisticRegression(
        C=0.1, fit_intercept=False, l1_ratio=0.0, max_iter=5000, tol=1e-10
    ).fit(xs, y_tok)
    np.testing.assert_allclose(probe.weight, ref.coef_[0], rtol=1e-3, atol=1e-4)
    assert probe.bias == 0.0
    assert probe.meta["recipe"] == "b4_token_linear"


def test_token_linear_max_aggregation_detects_needles() -> None:
    seqs, y = _planted_sequences(300, seed=4)
    test, yt = _planted_sequences(200, seed=5)
    cfg = TokenLinearConfig(
        c=1.0, fit_intercept=True, max_iter=200, tolerance=1e-6
    )
    probe = train_token_linear(seqs, y, cfg)
    tok = linear_logits(probe, test.tokens).numpy()
    scores = aggregate_token_scores(
        tok,
        test.offsets.numpy(),
        TokenAggregation.MAX,
        ema_alpha=0.5,
        swim_window=16,
    )
    assert roc_auc_score(yt.numpy(), scores) > 0.95


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (TokenAggregation.MEAN, [2.0, 4.0]),
        (TokenAggregation.MAX, [3.0, 4.0]),
        (TokenAggregation.EMA_MAX, [1.875, 2.0]),
        (TokenAggregation.SWIM_MAX, [2.5, 4.0]),
    ],
)
def test_aggregate_token_scores_hand_values(
    method: TokenAggregation, expected: list[float]
) -> None:
    scores = np.array([1.0, 3.0, 2.0, 4.0])
    got = aggregate_token_scores(
        scores, np.array([0, 3, 4]), method, ema_alpha=0.5, swim_window=2
    )
    np.testing.assert_allclose(got, expected)


def test_aggregate_token_scores_bad_offsets_raise() -> None:
    with pytest.raises(ProbeInputError):
        aggregate_token_scores(
            np.zeros(3),
            np.array([0, 2]),
            TokenAggregation.MEAN,
            ema_alpha=0.5,
            swim_window=2,
        )


def _loopy_scores(
    model: AttentionProbe, seqs: PackedSequences, agg: AttnAggregation
) -> list[float]:
    w = model.cfg.window
    q = model.query.weight.detach()
    v = model.value.weight.detach()
    out = []
    for i in range(seqs.n):
        x = seqs.tokens[seqs.offsets[i] : seqs.offsets[i + 1]]
        with torch.no_grad():
            y = model.mlp((x - model.input_mean) / model.input_scale)
        n = y.shape[0]
        total = 0.0
        for h in range(q.shape[0]):
            s = [float(q[h] @ y[j]) for j in range(n)]
            val = [float(v[h] @ y[j]) for j in range(n)]
            if agg is AttnAggregation.ATTENTION:
                z = sum(math.exp(sj) for sj in s)
                total += sum(math.exp(s[j]) * val[j] for j in range(n)) / z
            elif agg is AttnAggregation.MULTIMAX:
                total += max(val)
            else:
                best = -math.inf
                for t in range(min(w, n) - 1, n):
                    win = range(max(0, t - w + 1), t + 1)
                    z = sum(math.exp(s[j]) for j in win)
                    mean = sum(math.exp(s[j]) * val[j] for j in win) / z
                    best = max(best, mean)
                total += best
        out.append(total + float(model.bias.detach()))
    return out


@pytest.mark.parametrize("agg", list(AttnAggregation))
def test_attention_probe_matches_loopy_reference(agg: AttnAggregation) -> None:
    torch.manual_seed(0)
    model = AttentionProbe(D, _attn_cfg(agg)).eval()
    with torch.no_grad():
        model.bias.fill_(0.25)
    lengths = [1, 3, 4, 7, 12]
    tokens = torch.randn(sum(lengths), D)
    offsets = torch.tensor(np.concatenate([[0], np.cumsum(lengths)]))
    seqs = PackedSequences(tokens, offsets)
    with torch.no_grad():
        got = model(seqs, agg).numpy()
    np.testing.assert_allclose(got, _loopy_scores(model, seqs, agg), rtol=1e-5)


@pytest.mark.parametrize("agg", list(AttnAggregation))
def test_attention_probe_learns_needle_and_is_seeded(
    agg: AttnAggregation,
) -> None:
    train, y = _planted_sequences(120, seed=10)
    val, yv = _planted_sequences(60, seed=11)
    test, yt = _planted_sequences(150, seed=12)
    cfg = _attn_cfg(agg)
    fit = train_attention_probe(train, y, val, yv, cfg, seeds=[0, 1])
    again = train_attention_probe(train, y, val, yv, cfg, seeds=[0, 1])
    with torch.no_grad():
        scores = fit.model(test).numpy()
        scores_again = again.model(test).numpy()
    assert roc_auc_score(yt.numpy(), scores) > 0.9
    np.testing.assert_array_equal(scores, scores_again)
    assert fit.val_losses == again.val_losses
    assert fit.val_loss == min(loss for _, loss in fit.val_losses)
    assert dict(fit.val_losses)[fit.seed] == fit.val_loss


def test_attention_probe_eval_aggregation_override_changes_scores() -> None:
    train, y = _planted_sequences(100, seed=20)
    cfg = _attn_cfg(AttnAggregation.ROLLING, steps=50)
    fit = train_attention_probe(train, y, train, y, cfg, seeds=[0])
    with torch.no_grad():
        rolling = fit.model(train)
        multimax = fit.model(train, AttnAggregation.MULTIMAX)
    assert torch.equal(rolling, fit.model(train, AttnAggregation.ROLLING))
    assert not torch.allclose(rolling, multimax)


def test_attention_probe_config_and_inputs_validated() -> None:
    with pytest.raises(ProbeInputError):
        _attn_cfg(AttnAggregation.ROLLING, steps=0)
    with pytest.raises(ValueError):
        _attn_cfg("bogus")  # type: ignore[arg-type]
    train, y = _planted_sequences(20, seed=1)
    with pytest.raises(ProbeInputError):
        train_attention_probe(
            train, y, train, y, _attn_cfg(AttnAggregation.MULTIMAX), seeds=[]
        )
