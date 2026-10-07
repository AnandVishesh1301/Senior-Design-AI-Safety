"""In-job vLLM OpenAI-compatible server: start, wait until healthy, stop.

The server lives inside one labkit job (no serve job type): it binds
127.0.0.1 on a free port, takes its API key from `VLLM_API_KEY` (never
argv), sizes itself from `LAB_GPU_MEM_GB`, and dies with the job. Its
environment is `os.environ` plus the caller's `env` (e.g. a co-located
sidecar's own `CUDA_VISIBLE_DEVICES`, a `PPW_KEYRING_PATH`), never a
mutation of `os.environ`. FlashInfer runs only its prebuilt
`flashinfer-jit-cache` kernels: JIT would compile with each node's own
nvcc (too old on most nodes).
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
from loguru import logger

from senior_design_ai_safety.serving import (
    gpu_memory_utilization,
    is_transient_startup_failure,
)

HOST = "127.0.0.1"
POLL_S = 2.0
MANAGED_FLAGS = frozenset(
    {
        "--host",
        "--port",
        "--api-key",
        "--gpu-memory-utilization",
        "--revision",
        "--tokenizer-revision",
    }
)
MANAGED_ENV = frozenset({"VLLM_API_KEY", "FLASHINFER_DISABLE_JIT"})
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ServerStartupError(RuntimeError):
    """vLLM exited or timed out before it became healthy."""


class GpuContendedError(ServerStartupError):
    """Startup lost a race with other GPU users; retry later (exit 75)."""


@dataclass(frozen=True)
class VllmEndpoint:
    """A healthy local vLLM server.

    Attributes:
        base_url: OpenAI-compatible base URL (`.../v1`).
        api_key: Bearer token for `/v1`.
        model: Served model name (the Hub id).
        pid: Server process id.
        gpu_mem_gb: Per-GPU budget the server was sized to.
        gpu_memory_utilization: Value passed to vLLM.
    """

    base_url: str
    api_key: str
    model: str
    pid: int
    gpu_mem_gb: float
    gpu_memory_utilization: float


def visible_gpu_total_mib(env: Mapping[str, str] | None = None) -> int:
    """Smallest total memory (MiB) among `CUDA_VISIBLE_DEVICES`.

    Args:
        env: Environment to read; None = `os.environ`.
    """
    env = os.environ if env is None else env
    ids = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not ids:
        raise RuntimeError("CUDA_VISIBLE_DEVICES is unset or empty")
    if env.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError(
            "CUDA_DEVICE_ORDER must be PCI_BUS_ID so CUDA and nvidia-smi "
            "indices agree"
        )
    out = subprocess.run(
        [
            "nvidia-smi",
            f"--id={ids}",
            "--query-gpu=memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return min(int(v) for v in out.split())


def process_tree_gpu_mib(pid: int) -> int:
    """GPU memory (MiB) used by `pid` and its descendants (nvidia-smi)."""
    try:
        root = psutil.Process(pid)
        pids = {pid, *(c.pid for c in root.children(recursive=True))}
    except psutil.NoSuchProcess:
        return 0
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    total = 0
    for line in out.splitlines():
        p, mib = (v.strip() for v in line.split(","))
        if int(p) in pids:
            total += int(mib)
    return total


def post_json(
    endpoint: VllmEndpoint, path: str, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """POST JSON to `base_url + path` with the endpoint's key."""
    req = urllib.request.Request(
        endpoint.base_url + path,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {endpoint.api_key}",
        },
    )
    with _NO_PROXY.open(req, timeout=600) as resp:
        return json.loads(resp.read())


def _free_port() -> int:
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def _serve_argv(
    model: str,
    revision: str,
    port: int,
    utilization: float,
    extra_args: Sequence[str],
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        model,
        "--revision",
        revision,
        "--tokenizer-revision",
        revision,
        "--host",
        HOST,
        "--port",
        str(port),
        "--gpu-memory-utilization",
        str(utilization),
        *extra_args,
    ]


def _log_tail(path: Path, n_bytes: int = 65536) -> str:
    with path.open("rb") as fh:
        fh.seek(max(0, path.stat().st_size - n_bytes))
        return fh.read().decode(errors="replace")


def _healthy(port: int) -> bool:
    try:
        with _NO_PROXY.open(f"http://{HOST}:{port}/health", timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


def _wait_healthy(
    proc: subprocess.Popen, port: int, log_path: Path, timeout_s: float
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = _log_tail(log_path)
            msg = f"vLLM exited with rc {proc.returncode}; see {log_path}"
            if is_transient_startup_failure(tail):
                raise GpuContendedError(msg)
            raise ServerStartupError(msg)
        if _healthy(port):
            return
        time.sleep(POLL_S)
    raise ServerStartupError(
        f"vLLM not healthy after {timeout_s:.0f} s; see {log_path}"
    )


def _stop(proc: subprocess.Popen, grace_s: float = 30) -> None:
    try:
        procs = [psutil.Process(proc.pid)]
        procs += procs[0].children(recursive=True)
    except psutil.NoSuchProcess:
        proc.wait(timeout=grace_s)
        return
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=grace_s)
    for p in alive:
        logger.warning("vLLM process {} ignored SIGTERM; killing", p.pid)
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=grace_s)
    proc.wait(timeout=grace_s)


@contextmanager
def vllm_server(
    model: str,
    revision: str,
    log_path: Path,
    *,
    gpu_mem_gb: float | None = None,
    extra_args: Sequence[str] = (),
    startup_timeout_s: float = 900.0,
    env: Mapping[str, str] | None = None,
) -> Iterator[VllmEndpoint]:
    """Run `vllm serve` for the duration of the block.

    Args:
        model: Hub model id.
        revision: Pinned Hub commit (model and tokenizer).
        log_path: Server stdout/stderr (appended).
        gpu_mem_gb: Per-GPU budget; default `LAB_GPU_MEM_GB`.
        extra_args: Further `vllm serve` flags (not the managed ones).
        startup_timeout_s: Max wait for `/health`.
        env: Variables set for the server only, over `os.environ` (its
            `CUDA_VISIBLE_DEVICES` also sizes the budget); not the
            managed `VLLM_API_KEY` / `FLASHINFER_DISABLE_JIT`.

    Yields:
        The healthy endpoint; the server is stopped on exit.

    Raises:
        GpuContendedError: Startup lost a race with other GPU users.
        ServerStartupError: Any other failed or timed-out start.
    """
    if not revision:
        raise ValueError(f"{model}: a pinned `revision` commit is required")
    clash = MANAGED_FLAGS & {a.split("=", 1)[0] for a in extra_args}
    if clash:
        raise ValueError(f"extra_args may not set {sorted(clash)}")
    if MANAGED_ENV & set(env or {}):
        raise ValueError(f"env may not set {sorted(MANAGED_ENV & set(env))}")
    proc_env = {
        **os.environ,
        **{str(k): str(v) for k, v in (env or {}).items()},
    }
    if gpu_mem_gb is None:
        raw = os.environ.get("LAB_GPU_MEM_GB", "")
        if not raw:
            raise ValueError(
                "no GPU budget: set `gpu_mem_gb` in the run-set requirements "
                "(labkit exports LAB_GPU_MEM_GB) or pass gpu_mem_gb"
            )
        gpu_mem_gb = float(raw)
    util = gpu_memory_utilization(gpu_mem_gb, visible_gpu_total_mib(proc_env))
    port = _free_port()
    api_key = secrets.token_urlsafe(24)
    argv = _serve_argv(model, revision, port, util, extra_args)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        "starting vLLM {}@{} on port {} (gpu_mem_gb={}, utilization={})",
        model,
        revision[:12],
        port,
        gpu_mem_gb,
        util,
    )
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **proc_env,
                "VLLM_API_KEY": api_key,
                "FLASHINFER_DISABLE_JIT": "1",
            },
        )
    try:
        _wait_healthy(proc, port, log_path, startup_timeout_s)
        yield VllmEndpoint(
            base_url=f"http://{HOST}:{port}/v1",
            api_key=api_key,
            model=model,
            pid=proc.pid,
            gpu_mem_gb=gpu_mem_gb,
            gpu_memory_utilization=util,
        )
    finally:
        _stop(proc)
