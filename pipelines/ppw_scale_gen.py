"""PPW scaling S1: vLLM generations for one (model, T, classes, shard) cell.

Every prompt of the cell's classes and shard is generated once with the PPW
logits processor (spec arm: untruncated sampling at T, record from the
nested-DB pool, per-message nonce seed); the first `twins_per_class` trials
of each class also get an unwatermarked twin (processor mode PLAIN: padded
ids masked, no race) from the same engine. Sessions are generated turn by
turn with the model's own earlier replies in the history; with
`nonce_scope: session` the turns share one nonce seed while the processor
still deduplicates contexts per message (`ppw_vllm` sees one request at a
time) [novel]. Output: `generations.jsonl` (`ppw.scaling.GEN_FIELDS` plus
diagnostics, one row per message; read by `ppw_scale_score`), metrics and
the manifest. Scaling notes §4, §7, §10.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import socket
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from transformers import AutoTokenizer

from pipelines.ppw_scale_verify import write_jsonl
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw.keys import Role
from senior_design_ai_safety.ppw.scaling import parse_gen_row, strip_trailing
from senior_design_ai_safety.ppw_data_io import LIGHT_MAX_BYTES
from senior_design_ai_safety.ppw_hf_io import (
    decode_text,
    retokenize,
    snapshot_dir,
)
from senior_design_ai_safety.ppw_keyfile_io import (
    KEYRING_ENV,
    derive_entries,
    write_keyring,
)
from senior_design_ai_safety.ppw_scale_data_io import (
    ARM_PLAIN,
    ARM_PPW,
    NEUTRAL_SAMPLING,
    PPW_PROCESSOR,
    ClassSet,
    ScaleModel,
    ScalePrompt,
    TrialPlan,
    build_messages,
    check_gpus,
    check_tokenizer,
    generate,
    load_class_prompts,
    load_classes,
    load_scale_models,
    open_engine,
    parse_tool_calls,
    plan_trial,
    render_prompt_ids,
    sampling_kwargs,
    shard_prompts,
    visible_gpus,
)
from senior_design_ai_safety.ppw_vllm import Mode, PPWRequest
from senior_design_ai_safety.serving import gpu_memory_utilization
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
IMPL = "ppw_scale_gen/v1"
GEN_FILE = "generations.jsonl"
PARAMS = (
    "model_key",
    "models_file",
    "registry_file",
    "classes_file",
    "classes",
    "temperature",
    "shard",
    "n_shards",
    "seed",
    "n_keysets",
    "record_pool",
    "codeword",
    "h",
    "nonce_scope",
    "twins_per_class",
    "master_seed",
    "owner_role",
)
_IDENT_PARAMS = (
    "temperature",
    "shard",
    "n_shards",
    "seed",
    "n_keysets",
    "record_pool",
    "codeword",
    "h",
    "nonce_scope",
    "twins_per_class",
    "owner_role",
)


def run_identity(
    cfg: CellConfig, model: ScaleModel, class_set: ClassSet
) -> dict[str, Any]:
    """Everything that changes this cell's generations."""
    p = cfg.params
    return {
        "impl": IMPL,
        "model": {
            "key": model.key,
            "base": asdict(model.entry),
            "dtype": model.dtype,
            "tensor_parallel": model.tensor_parallel,
            "gpu_mem_gb": model.gpu_mem_gb,
            "gpu_class": model.gpu_class.name,
            "system_role": model.system_role,
            "tool_mode": model.tool_mode,
            "engine": asdict(model.engine),
        },
        "classes": {c: asdict(class_set.classes[c]) for c in p["classes"]},
        "sample_seed": class_set.sample_seed,
        "tool_prompt_template": class_set.tool_prompt_template,
        "sampling": {**NEUTRAL_SAMPLING, **p.get("sampling", {})},
        "master_seed_sha256": hashlib.sha256(
            bytes.fromhex(p["master_seed"])
        ).hexdigest(),
        "processor": PPW_PROCESSOR,
        "vllm": importlib.metadata.version("vllm"),
        **{k: p[k] for k in _IDENT_PARAMS},
    }


def request_xargs(
    plan: TrialPlan, arm: str, turn: int, codeword: str, h: int
) -> dict[str, str | int]:
    """`ppw_vllm` handles of one request (PLAIN for twins)."""
    return PPWRequest(
        mode=Mode.PPW if arm == ARM_PPW else Mode.PLAIN,
        keyset=plan.keyset,
        record=plan.true_record,
        nonce_seed=plan.nonce_seeds[turn],
        codeword=codeword,
        h=h,
    ).to_xargs()


def _ids(
    model: ScaleModel, prompt: ScalePrompt, temperature: float, scope: str
) -> str:
    """Trial id stem; session-scoped nonces get their own trials."""
    stem = f"{model.key}/T{temperature:g}/{prompt.id}"
    return f"{stem}/session-nonce" if scope == "session" else stem


def gen_row(
    model: ScaleModel,
    temperature: float,
    prompt: ScalePrompt,
    plan: TrialPlan,
    arm: str,
    turn: int,
    nonce_scope: str,
    prompt_ids: list[int],
    kw: Mapping[str, Any],
    tokenizer: Any,
    out: tuple[list[int], str | None, Any],
) -> dict[str, Any]:
    """One `generations.jsonl` row (`GEN_FIELDS` plus diagnostics)."""
    output_ids, finish, stop = out
    gen = list(strip_trailing(output_ids, model.entry.eos_ids))
    text = decode_text(tokenizer, gen)
    raw = tokenizer.decode(
        gen, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    calls = parse_tool_calls(raw) if prompt.tools is not None else None
    retok = retokenize(tokenizer, gen)
    ppw = arm == ARM_PPW
    xargs = kw["extra_args"]
    nonces = PPWRequest.from_xargs(xargs).nonces if ppw else (None, None)
    base = f"{_ids(model, prompt, temperature, nonce_scope)}/{arm}"
    return {
        "trial_id": f"{base}/{turn}",
        "model_key": model.key,
        "model_revision": model.entry.revision,
        "temperature": temperature,
        "content_class": prompt.cls,
        "prompt_id": prompt.id,
        "keyset": plan.keyset,
        "watermarked": ppw,
        "true_record": plan.true_record if ppw else None,
        "nonce_P": nonces[0],
        "nonce_O": nonces[1],
        "nonce_scope": nonce_scope,
        "session_id": base if len(prompt.turns) > 1 else None,
        "turn_idx": turn,
        "gen_token_ids": output_ids,
        "hub_id": model.entry.hub_id,
        "trial": plan.trial,
        "arm": arm,
        "nonce_seed": xargs["ppw_nonce_seed"] if ppw else None,
        "request_seed": kw["seed"],
        "xargs": xargs,
        "prompt_ids": prompt_ids,
        "text": text,
        "raw_text": raw,
        "n_tokens": len(gen),
        "n_chars": len(text),
        "retok_ids": retok,
        "retok_agree": retok == gen,
        "finish_reason": finish,
        "stop_reason": None if stop is None else str(stop),
        "tool_calls": calls,
        "tool_json_valid": None if prompt.tools is None else calls is not None,
    }


def generate_cell(
    llm: Any,
    tokenizer: Any,
    model: ScaleModel,
    class_set: ClassSet,
    prompts: Sequence[ScalePrompt],
    p: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Generate every (prompt, arm), one batch per turn; rows per message.

    Raises:
        ConfigError: A prompt plus its token cap exceeds `max_model_len`.
    """
    temperature = float(p["temperature"])
    items = []
    for prompt in prompts:
        scope = p["nonce_scope"] if len(prompt.turns) > 1 else "message"
        plan = plan_trial(
            p["seed"], prompt, p["n_keysets"], p["record_pool"], scope
        )
        twin = prompt.index < p["twins_per_class"]
        for arm in (ARM_PPW, ARM_PLAIN) if twin else (ARM_PPW,):
            items.append((prompt, plan, arm, scope))
    replies: dict[tuple[str, str], list[str]] = {
        (it[0].id, it[2]): [] for it in items
    }
    rows: list[dict[str, Any]] = []
    for turn in range(max(len(it[0].turns) for it in items)):
        batch = [it for it in items if len(it[0].turns) > turn]
        ids_list, kws = [], []
        for prompt, plan, arm, _ in batch:
            spec = class_set.classes[prompt.cls]
            msgs, tools = build_messages(
                prompt,
                model,
                replies[(prompt.id, arm)],
                class_set.tool_prompt_template,
            )
            ids = render_prompt_ids(tokenizer, model, msgs, tools)
            if len(ids) + spec.max_tokens > model.engine.max_model_len:
                raise ConfigError(
                    f"{prompt.id} turn {turn}: {len(ids)} prompt tokens + "
                    f"{spec.max_tokens} > max_model_len"
                )
            ids_list.append(ids)
            kws.append(
                sampling_kwargs(
                    temperature=temperature,
                    max_tokens=spec.max_tokens,
                    seed=plan.request_seeds[arm][turn],
                    stop_token_ids=model.entry.eos_ids,
                    xargs=request_xargs(plan, arm, turn, p["codeword"], p["h"]),
                    overrides=p.get("sampling"),
                )
            )
        t0 = time.perf_counter()
        outs = generate(llm, ids_list, kws)
        wall_ms = (time.perf_counter() - t0) * 1e3
        logger.info(
            "turn {}: {} requests, {:.0f} ms", turn, len(batch), wall_ms
        )
        for (prompt, plan, arm, scope), ids, kw, out in zip(
            batch, ids_list, kws, outs, strict=True
        ):
            row = gen_row(
                model,
                temperature,
                prompt,
                plan,
                arm,
                turn,
                scope,
                ids,
                kw,
                tokenizer,
                out,
            )
            parse_gen_row(row)
            replies[(prompt.id, arm)].append(row["text"])
            rows.append(
                {
                    **row,
                    "batch_id": turn,
                    "batch_size": len(batch),
                    "batch_wall_ms": wall_ms,
                }
            )
    return rows


def generation_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per (class, arm): counts, lengths, finish reasons, validity rates."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(f"{r['content_class']}/{r['arm']}", []).append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        n_tok = np.array([r["n_tokens"] for r in rs], dtype=float)
        valid = [
            r["tool_json_valid"] for r in rs if r["tool_json_valid"] is not None
        ]
        out[key] = {
            "n_messages": len(rs),
            "n_tokens": {
                "mean": float(n_tok.mean()),
                "p25": float(np.quantile(n_tok, 0.25)),
                "median": float(np.median(n_tok)),
                "p75": float(np.quantile(n_tok, 0.75)),
            },
            "n_chars_mean": float(np.mean([r["n_chars"] for r in rs])),
            "finish_reason": dict(Counter(str(r["finish_reason"]) for r in rs)),
            "retok_agree_rate": float(np.mean([r["retok_agree"] for r in rs])),
            "tool_json_valid_rate": float(np.mean(valid)) if valid else None,
        }
    return out


def _check_params(p: Mapping[str, Any]) -> None:
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_scale_gen params missing {missing}")
    try:
        if len(bytes.fromhex(p["master_seed"])) != 32:
            raise ValueError("master_seed must be 32 bytes (64 hex)")
        Role(p["owner_role"])
        PPWRequest(Mode.PPW, 0, 0, 0, p["codeword"], p["h"])
    except (TypeError, ValueError) as err:
        raise ConfigError(
            f"invalid master_seed, owner_role or ppw: {err}"
        ) from err


def run(cfg: CellConfig) -> None:
    """Generate one cell; write generations, metrics and the manifest last."""
    if cfg.paths is None:
        raise ConfigError("ppw_scale_gen needs cell paths")
    p = cfg.params
    _check_params(p)
    models = load_scale_models(
        ROOT / p["models_file"], ROOT / p["registry_file"]
    )
    if p["model_key"] not in models:
        raise ConfigError(f"unknown scaling model {p['model_key']!r}")
    model = models[p["model_key"]]
    class_set = load_classes(ROOT / p["classes_file"])
    unknown = sorted(set(p["classes"]) - set(class_set.classes))
    if not p["classes"] or unknown:
        raise ConfigError(f"classes must be non-empty and known: {unknown}")
    prompts = [
        pr
        for c in p["classes"]
        for pr in shard_prompts(
            load_class_prompts(ROOT, class_set.classes[c]),
            p["shard"],
            p["n_shards"],
        )
    ]
    ident = run_identity(cfg, model, class_set)
    nfs = cfg.paths.cell_nfs
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    gpus_start = visible_gpus()
    check_gpus(model, gpus_start)
    lab_budget = os.environ.get("LAB_GPU_MEM_GB")
    if lab_budget and float(lab_budget) < model.gpu_mem_gb:
        raise ConfigError(
            f"LAB_GPU_MEM_GB={lab_budget} < {model.key} gpu_mem_gb "
            f"{model.gpu_mem_gb}"
        )
    util = gpu_memory_utilization(
        model.gpu_mem_gb, min(g["memory.total"] for g in gpus_start)
    )
    snap = snapshot_dir(model.entry)
    tokenizer = AutoTokenizer.from_pretrained(snap)
    check_tokenizer(model, tokenizer)
    parts = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    need = [d for d in (str(ROOT / "src"), str(ROOT)) if d not in parts]
    os.environ["PYTHONPATH"] = os.pathsep.join([*need, *filter(None, parts)])
    os.environ["FLASHINFER_DISABLE_JIT"] = "1"
    with tempfile.TemporaryDirectory(prefix="ppw-scale-gen-") as tmp:
        keyring = Path(tmp) / "keyring.json"
        write_keyring(
            keyring,
            derive_entries(
                bytes.fromhex(p["master_seed"]),
                range(p["n_keysets"]),
                Role(p["owner_role"]),
                p["record_pool"],
            ),
        )
        os.environ[KEYRING_ENV] = str(keyring)
        llm = open_engine(model, snap, util, p["seed"])
        t0 = time.monotonic()
        rows = generate_cell(llm, tokenizer, model, class_set, prompts, p)
        elapsed = time.monotonic() - t0
    gen_path = nfs / GEN_FILE
    nfs.mkdir(parents=True, exist_ok=True)
    write_jsonl(gen_path, rows)
    if gen_path.stat().st_size > LIGHT_MAX_BYTES:
        logger.warning(
            "{} is {} B, over the light budget; use more shards",
            gen_path,
            gen_path.stat().st_size,
        )
    n_gen = sum(r["n_tokens"] for r in rows)
    metrics = {
        "by_class_arm": generation_metrics(rows),
        "model_key": model.key,
        "hub_id": model.entry.hub_id,
        "revision": model.entry.revision,
        "temperature": float(p["temperature"]),
        "classes": list(p["classes"]),
        "shard": p["shard"],
        "n_messages": len(rows),
        "n_gen_tokens": n_gen,
        "elapsed_s": round(elapsed, 1),
        "gen_tok_per_s": n_gen / elapsed if elapsed > 0 else None,
        "gpu_mem_gb": model.gpu_mem_gb,
        "lab_gpu_mem_gb": lab_budget,
        "gpu_memory_utilization": util,
        "gpus_start": gpus_start,
        "gpus_end": visible_gpus(),
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
        "vllm": importlib.metadata.version("vllm"),
        "torch": importlib.metadata.version("torch"),
        "transformers": importlib.metadata.version("transformers"),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [gen_path, metrics_path],
        inputs={
            "model": model.entry.hub_id,
            "revision": model.entry.revision,
            "models_file_sha256": sha256_file(ROOT / p["models_file"]),
            "registry_file_sha256": sha256_file(ROOT / p["registry_file"]),
            "classes_file_sha256": sha256_file(ROOT / p["classes_file"]),
            "prompts_sha256": {
                c: class_set.classes[c].prompts_sha256 for c in p["classes"]
            },
        },
    )
    logger.info(
        "cell {} done: {} messages, {} tokens", cfg.cell_id, len(rows), n_gen
    )
