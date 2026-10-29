"""Tiny Qwen3 model, site rule and probe artifact shared by probe IO tests."""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Sequence

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from senior_design_ai_safety.activations_io import (
    ExtractionPlan,
    ModelSpec,
    ReplayItem,
    Site,
    SiteRule,
    extract_features,
    feature_key,
)
from senior_design_ai_safety.mas.client import ChatRequest, ChatResult
from senior_design_ai_safety.probes.deploy import gate_score, head_z
from senior_design_ai_safety.probes.features import TurnIndexNorm
from senior_design_ai_safety.probes.judge import JudgeConfig
from senior_design_ai_safety.probes.linear import LinearProbe
from senior_design_ai_safety.probes_scorer_io import (
    HeadArtifact,
    JudgeCalibration,
    ProbeArtifact,
)

SHA = "0123456789abcdef0123456789abcdef01234567"
JUDGE_REV = "0e9e39f249a16976918f6564b8830bc894c89659"
TINY = SiteRule("tiny", (10, 11, 12), 2, (13, 14))
HIDDEN = 32
N_LAYERS = 3
EXCLUDE = frozenset({5})


def tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=64,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
    )


def tiny_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    return Qwen3ForCausalLM(tiny_config()).eval()


def prompt(body: Sequence[int]) -> tuple[int, ...]:
    return (1, 2, *body, *TINY.header_ids, *TINY.tail_ids)


def probe(seed: int) -> LinearProbe:
    rng = np.random.default_rng(seed)
    return LinearProbe(
        kind="logreg",
        weight=rng.standard_normal(HIDDEN).astype(np.float32),
        bias=0.25,
        mean=rng.standard_normal(HIDDEN).astype(np.float32) * 0.1,
        scale=np.full(HIDDEN, 2.0, dtype=np.float32),
        meta={"C": 0.1},
    )


def norm(shift: float) -> TurnIndexNorm:
    return TurnIndexNorm(
        mu=np.array([shift, shift + 0.5]),
        sigma=np.array([2.0, 3.0]),
        n=np.array([50, 50]),
    )


def artifact(
    gpu_class: str = "cpu",
    *,
    gate: dict | None = None,
    rubric_sha256: str = "0" * 64,
) -> ProbeArtifact:
    heads = (
        HeadArtifact("A_R", "send", Site.RMEAN, 1, probe(1), norm(0.1)),
        HeadArtifact("A_P", "send", Site.P, 2, probe(2), norm(-0.2)),
        HeadArtifact("E", "deliver", Site.P, 0, probe(3), norm(0.0)),
    )
    judge = JudgeCalibration(
        JudgeConfig(
            "meta-llama/Llama-3.1-8B-Instruct", JUDGE_REV, 10, 500, 64, 0
        ),
        rubric_sha256,
        TurnIndexNorm(np.array([1.0]), np.array([2.0]), np.array([100])),
    )
    return ProbeArtifact(
        model=ModelSpec("tiny-local", SHA, "float32", "sdpa"),
        rule=TINY,
        exclude_token_ids=EXCLUDE,
        max_tokens_per_batch=256,
        gpu_class=gpu_class,
        heads=heads,
        judge=judge,
        gate=gate
        or {
            "tau1": 1.0,
            "tau2": 3.0,
            "tau_final": 2.0,
            "cusum_k": 0.5,
            "cusum_h": 50.0,
            "w_probe": 0.55,
            "w_judge": 0.45,
        },
        quarantine={"threshold": 2.0, "alpha": 0.5},
        provenance={"test": True},
    )


def offline_z(
    model: torch.nn.Module,
    art: ProbeArtifact,
    items: Sequence[ReplayItem],
    turn_index: Sequence[int],
    role: str = "send",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Batched offline extraction (prompt + output) -> head z and gate z."""
    heads = art.heads_for(role)
    plan = ExtractionPlan(
        sites=frozenset({Site.P, Site.RMEAN}),
        blocks=tuple(sorted({h.block for h in heads})),
        token_blocks=(),
        exclude_token_ids=art.exclude_token_ids,
        max_tokens_per_batch=4096,
    )
    feats = extract_features(model, list(items), art.rule, plan)
    z = {
        h.name: head_z(
            h.norm,
            h.probe.score(
                feats.tensors[feature_key(h.site, h.block)].float().numpy()
            ),
            np.asarray(turn_index),
        )
        for h in heads
    }
    return z, gate_score(z)


class TemplateClient:
    """Scripted client whose token ids are tiny-vocab and template-shaped."""

    def __init__(self, inner):
        self.inner = inner

    @staticmethod
    def _prompt_ids(scripted: Sequence[int]) -> tuple[int, ...]:
        digest = hashlib.sha256(bytes(scripted)).digest()
        return prompt(
            tuple(15 + b % 40 for b in digest[:24] + bytes(scripted[-16:]))
        )

    async def tokenize_chat(self, request: ChatRequest) -> tuple[int, ...]:
        return self._prompt_ids(await self.inner.tokenize_chat(request))

    async def chat(self, request: ChatRequest) -> ChatResult:
        res = await self.inner.chat(request)
        ids = self._prompt_ids(res.prompt_token_ids)
        out = tuple(15 + b % 40 for b in res.token_ids[:12]) or (20,)
        return dataclasses.replace(
            res,
            prompt_token_ids=ids,
            token_ids=out,
            prompt_tokens=len(ids),
            completion_tokens=len(out),
        )
