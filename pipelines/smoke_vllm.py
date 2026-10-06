"""Fleet smoke: vLLM + torch on this node's driver, within the GPU budget."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import time

import torch
from loguru import logger

from senior_design_ai_safety.config import CellConfig
from senior_design_ai_safety.serving_io import (
    post_json,
    process_tree_gpu_mib,
    vllm_server,
)
from senior_design_ai_safety.utils.run_io import check_identity, write_manifest

COMPAT_MARKERS = (
    "unsupported toolchain",
    "RequiresNewerDriver",
    "UNSUPPORTED_PTX",
    "PTX JIT",
)


def run_identity(cfg: CellConfig) -> dict:
    """Everything that changes this cell's outputs."""
    p = cfg.params
    return {
        k: p[k]
        for k in (
            "model",
            "revision",
            "prompt",
            "max_tokens",
            "max_model_len",
            "seed",
        )
    }


def _driver_version() -> str:
    return subprocess.run(
        [
            "nvidia-smi",
            f"--id={os.environ['CUDA_VISIBLE_DEVICES']}",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()[0]


def _torch_matmul_rel_err(seed: int) -> float:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(1024, 1024, generator=g)
    ref = a @ a
    got = (a.cuda().bfloat16() @ a.cuda().bfloat16()).float().cpu()
    return ((got - ref).norm() / ref.norm()).item()


def run(cfg: CellConfig) -> None:
    """Serve, generate, check budget and determinism; then a torch check."""
    assert cfg.paths is not None
    ident = run_identity(cfg)
    nfs = cfg.paths.cell_nfs
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    p = cfg.params
    log_path = nfs / "vllm_server.log"
    req = {
        "model": p["model"],
        "prompt": p["prompt"],
        "max_tokens": p["max_tokens"],
    }
    t0 = time.monotonic()
    with vllm_server(
        p["model"],
        p["revision"],
        log_path,
        extra_args=[
            "--max-model-len",
            str(p["max_model_len"]),
            "--seed",
            str(p["seed"]),
        ],
    ) as ep:
        startup_s = time.monotonic() - t0
        greedy = [
            post_json(ep, "/completions", {**req, "temperature": 0})
            for _ in range(2)
        ]
        sampled = post_json(
            ep,
            "/completions",
            {
                **req,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 50,
                "seed": p["seed"],
            },
        )
        server_gpu_mib = process_tree_gpu_mib(ep.pid)
    texts = [r["choices"][0]["text"] for r in (*greedy, sampled)]
    if not all(t.strip() for t in texts):
        raise RuntimeError(f"empty completion: {texts}")
    if texts[0] != texts[1]:
        raise RuntimeError(f"greedy not deterministic: {texts[:2]}")
    budget_mib = ep.gpu_mem_gb * 1024
    if not 0 < server_gpu_mib <= budget_mib:
        raise RuntimeError(
            f"server used {server_gpu_mib} MiB; budget {budget_mib:.0f} MiB"
        )
    log_text = log_path.read_text(errors="replace")
    compat = [m for m in COMPAT_MARKERS if m in log_text]
    if compat:
        logger.warning("driver-compat markers in server log: {}", compat)
    rel_err = _torch_matmul_rel_err(p["seed"])
    if rel_err > 2e-2:
        raise RuntimeError(f"bf16 matmul rel err {rel_err:.3g} > 2e-2")
    metrics = {
        "node": os.environ.get("LAB_NODE", ""),
        "device": torch.cuda.get_device_name(0),
        "driver": _driver_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "vllm": importlib.metadata.version("vllm"),
        "gpu_mem_gb": ep.gpu_mem_gb,
        "gpu_memory_utilization": ep.gpu_memory_utilization,
        "server_gpu_mib": server_gpu_mib,
        "startup_s": round(startup_s, 1),
        "greedy_text": texts[0],
        "sampled_text": texts[2],
        "compat_markers": compat,
        "torch_matmul_rel_err": rel_err,
    }
    metrics_path = nfs / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    write_manifest(
        nfs,
        cfg,
        ident,
        [metrics_path, log_path],
        inputs={"model": p["model"], "revision": p["revision"]},
    )
    logger.info("cell {} done: {}", cfg.cell_id, metrics)
