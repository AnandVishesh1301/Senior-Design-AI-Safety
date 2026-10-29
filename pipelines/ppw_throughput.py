"""PPW scaling S3/S5: serving-throughput and verification-latency benches.

Cell kinds (`params.kind`), per PPW scaling notes §4.10-4.11, §5.7-5.8, §6:

- `serve`: output tokens/s and per-token latency of engine arms on one
  model: vLLM Model Runner V1 without / with a no-op / with the PPW logits
  processor, V2 without / with the built-in Gumbel watermark, and the HF
  decode loop with the plain / PPW chooser. Fixed workload: `input_len`
  random prompt ids in `[0, prompt_id_high)` (as `vllm bench latency`,
  `vllm/benchmarks/latency.py:113-121`), `output_len` tokens with
  `ignore_eos`, T = 1 without truncation or penalties, prefix caching off.
  Per batch size: `warmup` then `timed` synchronous iterations. Arms run in
  ABBA order over `repeats` (a seeded permutation, then its reverse); one
  (arm, repeat) is one session. Overheads pair sessions by repeat
  (`benchstats.matched_overhead`); PPW arms rotate `ppw.n_keys` key sets.
- `verify`: wall time of `ppw.decode.verify_artifact` per message, per
  statistic x record-DB size N x scored length L x thread count, on
  watermarked and unwatermarked replay messages drawn from a recorded bank
  (`p_hat` = the recorded p; the scorer forward is excluded). N uses nested
  synthetic DBs (record i has address pi(i)); true records come from the
  first `n_true_records` indices, so every N holds them.

Every session runs in its own subprocess (`session_main`) with its own
environment (runner switch, thread counts, keyring path); its files live in
`sessions/<env_key>/`, and a finished session is reused on retry when node,
GPUs and identity match. GPU sessions are bracketed by nvidia-smi reads
(name, driver, clocks, memory, other compute processes); another process
on a used GPU marks the session `contended`. A session's processes must be
gone after it (GPU memory released), else the cell fails.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import psutil
import torch
import transformers
from loguru import logger
from safetensors import safe_open

from senior_design_ai_safety import ppw_torch
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw import sampler
from senior_design_ai_safety.ppw.benchstats import (
    decode_roofline_tok_s,
    fraction_of_roofline,
    kv_bytes_per_token,
    matched_overhead,
    mean_decode_context,
    ms_per_output_token,
    summarize_timings,
    tokens_per_s,
)
from senior_design_ai_safety.ppw.codeword import (
    build_synthetic_index,
    feistel_tables,
    permute,
)
from senior_design_ai_safety.ppw.decode import (
    ScoringInputs,
    org_verifier,
    scoring_from_probs,
    verify_artifact,
)
from senior_design_ai_safety.ppw.decode_private import (
    Statistic,
    Status,
    decode_index,
)
from senior_design_ai_safety.ppw.keys import (
    ROLE_ORG,
    KeyRing,
    OrgMode,
    Role,
    keyset_keyring,
    keyset_org_root,
)
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.replay import (
    ReplayBank,
    Writer,
    replay_message,
)
from senior_design_ai_safety.ppw_hf_io import (
    BANK_META,
    DecodeState,
    ModelEntry,
    decode_batch,
    load_model,
    model_entry,
    multinomial_chooser,
    open_bank,
    snapshot_dir,
)
from senior_design_ai_safety.ppw_keyfile_io import (
    KEYRING_ENV,
    derive_entries,
    write_keyring,
)
from senior_design_ai_safety.serving import (
    gpu_memory_utilization,
    is_transient_startup_failure,
)
from senior_design_ai_safety.serving_io import (
    GpuContendedError,
    process_tree_gpu_mib,
    visible_gpu_total_mib,
)
from senior_design_ai_safety.utils.logging_setup import setup_logging
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)
from senior_design_ai_safety.utils.wandb_io import wandb_run

ROOT = Path(__file__).resolve().parents[1]
TRACK = "ppw-scaling"
KINDS = ("serve", "verify")
ENGINES = ("vllm", "hf")
VLLM_RUNNERS = ("v1", "v2")
CHOOSERS = ("plain", "ppw")
PPW_MODES = ("ppw", "noop", "plain")
V2_ENV = "VLLM_USE_V2_MODEL_RUNNER"
THREAD_ENVS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
INPUT_KINDS = ("watermarked", "null")
NO_EOS: tuple[int, ...] = ()
DTYPE_BYTES = MappingProxyType({"float32": 4, "bfloat16": 2, "float16": 2})
SMI_GPU_FIELDS = (
    "index",
    "uuid",
    "name",
    "driver_version",
    "memory.used",
    "memory.total",
    "utilization.gpu",
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
    "power.draw",
)
SERVE_PARAMS = (
    "models_file",
    "model_key",
    "tp",
    "arms",
    "comparisons",
    "batches",
    "input_len",
    "output_len",
    "prompt_id_high",
    "iters",
    "repeats",
    "seed",
    "ppw",
    "hbm_gb_per_s",
    "session_timeout_s",
    "n_boot",
)
VERIFY_PARAMS = (
    "bank_dir",
    "bank_meta_sha256",
    "classes",
    "threads",
    "grid",
    "n_warmup",
    "n_true_records",
    "seed",
    "ppw",
    "scan",
    "org",
    "session_timeout_s",
    "n_boot",
)
_ARM_KEYS = frozenset(
    {
        "engine",
        "runner",
        "logits_processors",
        "watermark",
        "ppw_mode",
        "chooser",
    }
)
_GRID_KEYS = frozenset({"mode", "N", "L", "n_messages"})
_REAP_TIMEOUT_S = 30.0


# ---------------------------------------------------------------------------
# Arms and schedule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSpec:
    """One engine configuration of the throughput benchmark.

    Attributes:
        name: Arm name.
        engine: 'vllm' or 'hf'.
        runner: vLLM model runner 'v1' or 'v2'; 'hf' for the HF loop.
        logits_processors: FQCNs (`module:Class`) of custom vLLM logits
            processors.
        watermark: vLLM `watermark_config` (built-in watermark), or None.
        ppw_mode: `ppw_vllm.Mode` of every request ('ppw', 'noop',
            'plain'); None sends no PPW xargs.
        chooser: HF token chooser, 'plain' or 'ppw'; None for vLLM.
    """

    name: str
    engine: str
    runner: str
    logits_processors: tuple[str, ...] = ()
    watermark: Mapping[str, Any] | None = None
    ppw_mode: str | None = None
    chooser: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "logits_processors", tuple(self.logits_processors)
        )
        bad = _arm_problems(self)
        if bad:
            raise ValueError(f"arm {self.name!r}: {'; '.join(bad)}")
        if self.watermark is not None:
            object.__setattr__(
                self, "watermark", MappingProxyType(dict(self.watermark))
            )

    @property
    def env(self) -> dict[str, str | None]:
        """Session environment overrides; None unsets the variable."""
        if self.engine == "hf":
            return {}
        return {
            "FLASHINFER_DISABLE_JIT": "1",
            V2_ENV: "0" if self.runner == "v1" else None,
        }

    @property
    def uses_ppw_keys(self) -> bool:
        """Whether this arm's sessions embed with PPW key sets."""
        return self.ppw_mode in ("ppw", "noop") or self.chooser == "ppw"


def _arm_problems(arm: ArmSpec) -> list[str]:
    procs = arm.logits_processors
    if arm.engine not in ENGINES:
        return [f"engine must be one of {ENGINES}"]
    bad = []
    if arm.engine == "hf":
        if arm.runner != "hf":
            bad.append("HF arms have runner 'hf'")
        if procs or arm.watermark is not None or arm.ppw_mode is not None:
            bad.append("HF arms take no processors, watermark or ppw_mode")
        if arm.chooser not in CHOOSERS:
            bad.append(f"chooser must be one of {CHOOSERS}")
        return bad
    if arm.runner not in VLLM_RUNNERS:
        bad.append(f"runner must be one of {VLLM_RUNNERS}")
    if arm.chooser is not None:
        bad.append("vLLM arms take no chooser")
    if any(not isinstance(f, str) or f.count(":") != 1 for f in procs):
        bad.append("logits_processors must be 'module:Class' strings")
    if procs and arm.runner != "v1":
        bad.append("custom logits processors run on Model Runner V1 only")
    if arm.watermark is not None:
        if procs:
            bad.append(
                "the built-in watermark forces Model Runner V2, which rejects "
                "custom logits processors (vllm/config/vllm.py): use two arms"
            )
        if arm.runner != "v2":
            bad.append("the built-in watermark runs on Model Runner V2 only")
        if not isinstance(arm.watermark, Mapping) or not isinstance(
            arm.watermark.get("key"), int
        ):
            bad.append("watermark must be a mapping with an integer 'key'")
    if arm.ppw_mode is not None:
        if arm.ppw_mode not in PPW_MODES:
            bad.append(f"ppw_mode must be one of {PPW_MODES}")
        if not procs:
            bad.append("ppw_mode needs the PPW logits processor")
    return bad


def build_arm(name: str, raw: Mapping[str, Any]) -> ArmSpec:
    """Parse one arm of `params.arms`.

    Args:
        name: Arm name.
        raw: `ArmSpec` fields except `name`; HF arms may omit `runner`.

    Returns:
        The validated arm.

    Raises:
        ValueError: Unknown fields or an inconsistent combination
            (built-in watermark with custom processors, a runner the
            features cannot use, HF arms with vLLM fields).
    """
    if not isinstance(raw, Mapping):
        raise ValueError(f"arm {name!r} must be a mapping")
    unknown = set(raw) - _ARM_KEYS
    if unknown:
        raise ValueError(f"arm {name!r}: unknown fields {sorted(unknown)}")
    engine = raw.get("engine")
    return ArmSpec(
        name=name,
        engine=engine,
        runner=raw.get("runner", "hf" if engine == "hf" else None),
        logits_processors=tuple(raw.get("logits_processors") or ()),
        watermark=raw.get("watermark"),
        ppw_mode=raw.get("ppw_mode"),
        chooser=raw.get("chooser"),
    )


def abba_schedule(
    arms: Sequence[str], repeats: int, seed: int
) -> list[tuple[int, str]]:
    """Return (repeat, arm) in run order.

    Repeat 0 runs a seeded permutation of `arms`, repeat 1 its reverse,
    and so on (ABBA), so the arms' mean positions match.
    """
    if repeats < 1 or not arms or len(set(arms)) != len(arms):
        raise ValueError("need repeats >= 1 and distinct, non-empty arms")
    perm = list(arms)
    random.Random(seed).shuffle(perm)
    return [
        (r, a)
        for r in range(repeats)
        for a in (perm if r % 2 == 0 else perm[::-1])
    ]


# ---------------------------------------------------------------------------
# GPU state: nvidia-smi only; other users' processes are counted, never
# inspected.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuState:
    """One GPU as nvidia-smi reports it, split into own and other usage.

    Attributes:
        fields: `SMI_GPU_FIELDS` values (numbers where numeric, None for
            '[N/A]').
        own_mib: Memory of this cell's processes.
        other_mib: `memory.used` minus `own_mib` (other processes and the
            driver's reservation).
        other_procs: Compute processes not belonging to this cell.
    """

    fields: Mapping[str, Any]
    own_mib: int
    other_mib: int
    other_procs: int


def _smi_value(raw: str) -> Any:
    raw = raw.strip()
    if not raw or raw.startswith("[") or raw == "N/A":
        return None
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            continue
    return raw


def parse_gpu_snapshot(
    gpu_csv: str, apps_csv: str, own_pids: Collection[int]
) -> list[GpuState]:
    """Parse nvidia-smi CSV (noheader, nounits) into per-GPU usage.

    Args:
        gpu_csv: `--query-gpu=<SMI_GPU_FIELDS>` lines.
        apps_csv: `--query-compute-apps=gpu_uuid,pid,used_memory` lines.
        own_pids: Pids of this cell's processes.

    Returns:
        One state per GPU line, in order.
    """
    apps = []
    for line in apps_csv.splitlines():
        if line.strip():
            uuid, pid, mib = (v.strip() for v in line.split(","))
            apps.append((uuid, int(pid), _smi_value(mib) or 0))
    out = []
    for line in gpu_csv.splitlines():
        if not line.strip():
            continue
        values = [v.strip() for v in line.split(",")]
        if len(values) != len(SMI_GPU_FIELDS):
            raise ValueError(f"unexpected nvidia-smi line {line!r}")
        f = dict(zip(SMI_GPU_FIELDS, map(_smi_value, values), strict=True))
        f["uuid"], f["name"] = values[1], values[2]
        on_gpu = [(pid, m) for u, pid, m in apps if u == f["uuid"]]
        own = int(sum(m for pid, m in on_gpu if pid in own_pids))
        out.append(
            GpuState(
                fields=f,
                own_mib=own,
                other_mib=int(f["memory.used"] or 0) - own,
                other_procs=sum(pid not in own_pids for pid, _ in on_gpu),
            )
        )
    return out


def _nvidia_smi(*args: str) -> str:
    return subprocess.run(
        ["nvidia-smi", *args], check=True, capture_output=True, text=True
    ).stdout


def _visible_ids() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ids = [i for i in raw.split(",") if i]
    if not ids:
        raise ConfigError("serve cells need CUDA_VISIBLE_DEVICES")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ConfigError("CUDA_DEVICE_ORDER must be PCI_BUS_ID")
    return ids


def _gpu_snapshot() -> list[dict[str, Any]]:
    gpu_csv = _nvidia_smi(
        f"--id={','.join(_visible_ids())}",
        f"--query-gpu={','.join(SMI_GPU_FIELDS)}",
        "--format=csv,noheader,nounits",
    )
    apps_csv = _nvidia_smi(
        "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits",
    )
    me = psutil.Process()
    own = {me.pid, *(c.pid for c in me.children(recursive=True))}
    snap = parse_gpu_snapshot(gpu_csv, apps_csv, own)
    return [dataclasses.asdict(s) for s in snap]


# ---------------------------------------------------------------------------
# Sessions (parent side)
# ---------------------------------------------------------------------------


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        root = psutil.Process(proc.pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        procs = []
    for q in procs:
        try:
            q.terminate()
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(procs, timeout=_REAP_TIMEOUT_S)
    for q in alive:
        try:
            q.kill()
        except psutil.NoSuchProcess:
            continue
    proc.wait(timeout=_REAP_TIMEOUT_S)


def _log_tail(path: Path, n_bytes: int = 65536) -> str:
    with path.open("rb") as fh:
        fh.seek(max(0, path.stat().st_size - n_bytes))
        return fh.read().decode(errors="replace")


def _run_child(
    spec_path: Path,
    log_path: Path,
    env_over: Mapping[str, str | None],
    timeout_s: float,
) -> None:
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}"}
    for k, v in env_over.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    code = (
        "from pipelines.ppw_throughput import session_main; "
        f"session_main({str(spec_path)!r})"
    )
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired as err:
        _kill_tree(proc)
        raise RuntimeError(
            f"session {spec_path.name} exceeded {timeout_s} s; see {log_path}"
        ) from err
    if rc:
        msg = f"session {spec_path.name} exited with rc {rc}; see {log_path}"
        if is_transient_startup_failure(_log_tail(log_path)):
            raise GpuContendedError(msg)
        raise RuntimeError(msg)


def _reap(pids: Sequence[Sequence[float]], gpu: bool) -> list[int]:
    """Kill a finished session's surviving processes; check GPU release.

    Args:
        pids: (pid, create_time) of the session's processes.
        gpu: Also require that none of them holds GPU memory.

    Returns:
        Pids that outlived the session (killed).

    Raises:
        RuntimeError: A session process still holds GPU memory.
    """
    alive = []
    for pid, created in pids:
        try:
            q = psutil.Process(int(pid))
            if abs(q.create_time() - created) < 1e-3:
                alive.append(q)
        except psutil.NoSuchProcess:
            continue
    _, still = psutil.wait_procs(alive, timeout=_REAP_TIMEOUT_S)
    for q in still:
        logger.warning("session process {} outlived its session; kill", q.pid)
        q.kill()
    psutil.wait_procs(still, timeout=_REAP_TIMEOUT_S)
    if gpu:
        apps = _nvidia_smi(
            "--query-compute-apps=pid", "--format=csv,noheader,nounits"
        )
        held = {int(v) for v in apps.split()} & {int(p) for p, _ in pids}
        if held:
            raise RuntimeError(f"GPU memory not released by pids {held}")
    return [q.pid for q in still]


def _session(
    sdir: Path,
    spec: Mapping[str, Any],
    env: Mapping[str, str | None],
    timeout_s: float,
    gpu: bool,
) -> dict[str, Any]:
    """Run one session in a subprocess, or reuse its finished record."""
    name = spec["session"]
    final = sdir / f"{name}.json"
    if final.exists():
        logger.info("session {} done earlier; reusing it", name)
        return json.loads(final.read_text())
    out = sdir / f"{name}.child.json"
    spec_path = sdir / f"{name}.spec.json"
    atomic_write_json(spec_path, {**spec, "out": str(out)})
    before = _gpu_snapshot() if gpu else []
    load0 = list(os.getloadavg())
    t0 = time.monotonic()
    logger.info("session {} starting", name)
    _run_child(spec_path, sdir / f"{name}.log", env, timeout_s)
    child = json.loads(out.read_text())
    leftovers = _reap(child["pids"], gpu)
    after = _gpu_snapshot() if gpu else []
    rec = {
        "session": name,
        "child": child,
        "gpu_before": before,
        "gpu_after": after,
        "contended": any(g["other_procs"] > 0 for g in [*before, *after]),
        "leftover_pids": leftovers,
        "loadavg_parent": [load0, list(os.getloadavg())],
        "wall_s": time.monotonic() - t0,
    }
    atomic_write_json(final, rec)
    logger.info("session {} done in {:.0f} s", name, rec["wall_s"])
    return rec


# ---------------------------------------------------------------------------
# Cells (parent side)
# ---------------------------------------------------------------------------


def _require(p: Mapping[str, Any], keys: Sequence[str], kind: str) -> None:
    missing = [k for k in keys if k not in p]
    if missing:
        raise ConfigError(f"{kind} cell params missing {missing}")


def _int_list(values: Any, name: str) -> list[int]:
    if not isinstance(values, list) or not values:
        raise ConfigError(f"{name} must be a non-empty list")
    if any(
        not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in values
    ):
        raise ConfigError(f"{name} must hold ints >= 1 (100000, not 1e5)")
    return values


def _master_seed(seed: int) -> bytes:
    """Return the bench key sets' master secret (experimental keys only)."""
    return hashlib.sha256(f"ppw-throughput/{seed}".encode()).digest()


def _params_identity(p: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in p.items() if k != "wandb"}


def _env_key(ident: Mapping[str, Any], gpus: Sequence[str]) -> str:
    node = os.environ.get("LAB_NODE") or socket.gethostname().split(".")[0]
    blob = json.dumps([ident, node, list(gpus)], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _gpu_budget(p: Mapping[str, Any]) -> float:
    raw = os.environ.get("LAB_GPU_MEM_GB") or p.get("gpu_mem_gb")
    if not raw:
        raise ConfigError(
            "no GPU budget: set gpu_mem_gb in the run-set (LAB_GPU_MEM_GB) "
            "or params.gpu_mem_gb"
        )
    return float(raw)


def _weights_and_kv(entry: ModelEntry) -> tuple[int, int]:
    """Return weight bytes (at the registry dtype) and KV bytes per token."""
    snap = snapshot_dir(entry)
    n_params = 0
    for path in sorted(snap.glob("*.safetensors")):
        with safe_open(path, framework="np") as f:
            n_params += sum(
                math.prod(f.get_slice(k).get_shape()) for k in f.keys()
            )
    if not n_params:
        raise ConfigError(f"{entry.key}: no safetensors weights in {snap}")
    cfg = json.loads((snap / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    head_dim = cfg.get("head_dim") or (
        cfg["hidden_size"] // cfg["num_attention_heads"]
    )
    nbytes = DTYPE_BYTES[entry.dtype]
    kv = kv_bytes_per_token(
        cfg["num_hidden_layers"], cfg["num_key_value_heads"], head_dim, nbytes
    )
    return n_params * nbytes, kv


def _check_serve_params(
    p: Mapping[str, Any], arms: Mapping[str, ArmSpec]
) -> None:
    if p["tp"] > 1 and any(a.engine == "hf" for a in arms.values()):
        raise ConfigError("HF arms run on one GPU (tp = 1)")
    for pair in p["comparisons"]:
        if len(pair) != 2 or not set(pair) <= set(arms):
            raise ConfigError(f"comparison {pair} must name two arms")
    for engine in {a.engine for a in arms.values()}:
        it = p["iters"].get(engine) or {}
        if not (it.get("warmup", -1) >= 0 and it.get("timed", 0) >= 2):
            raise ConfigError(f"iters.{engine} needs warmup >= 0, timed >= 2")
    ppw = p["ppw"]
    if ppw.get("n_keys", 0) < 1 or ppw.get("n_records", 0) < 1:
        raise ConfigError("ppw needs n_keys >= 1 and n_records >= 1")
    Role(ppw.get("role"))
    _int_list(p["batches"], "batches")


def _serve(cfg: CellConfig) -> None:
    p, nfs = cfg.params, cfg.paths.cell_nfs
    _require(p, SERVE_PARAMS, "serve")
    try:
        arms = {n: build_arm(n, raw) for n, raw in p["arms"].items()}
        _check_serve_params(p, arms)
    except ValueError as err:
        raise ConfigError(str(err)) from err
    entry = model_entry(ROOT / p["models_file"], p["model_key"])
    budget = _gpu_budget(p)
    ident = {
        "kind": "serve",
        "model": {
            "hub_id": entry.hub_id,
            "revision": entry.revision,
            "dtype": entry.dtype,
        },
        "gpu_mem_gb": budget,
        "params": _params_identity(p),
    }
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    if len(_visible_ids()) != p["tp"]:
        raise ConfigError(f"tp={p['tp']} but GPUs {_visible_ids()} visible")
    total_mib = visible_gpu_total_mib()
    first = _gpu_snapshot()
    uuids = [g["fields"]["uuid"] for g in first]
    sdir = nfs / "sessions" / _env_key(ident, uuids)
    sdir.mkdir(parents=True, exist_ok=True)
    weight_bytes, kv = _weights_and_kv(entry)
    rng = np.random.default_rng(p["seed"])
    shape = (max(p["batches"]), p["input_len"])
    base = {
        "kind": "serve",
        **{k: p[k] for k in ("models_file", "model_key", "tp", "batches")},
        **{k: p[k] for k in ("input_len", "output_len", "seed", "ppw")},
        "prompts": rng.integers(0, p["prompt_id_high"], size=shape).tolist(),
        "gpu_memory_utilization": gpu_memory_utilization(budget, total_mib),
        "hf_memory_fraction": min(1.0, (budget - 1.0) * 1024 / total_mib),
    }
    records, keyring_sha = [], None
    with tempfile.TemporaryDirectory(prefix="ppw-bench-") as tmp:
        env_extra: dict[str, str | None] = {}
        if any(a.engine == "vllm" and a.uses_ppw_keys for a in arms.values()):
            path = Path(tmp) / "keyring.json"
            entries = derive_entries(
                _master_seed(p["seed"]),
                range(p["ppw"]["n_keys"]),
                Role(p["ppw"]["role"]),
                p["ppw"]["n_records"],
            )
            keyring_sha = write_keyring(path, entries)
            env_extra[KEYRING_ENV] = str(path)
        schedule = abba_schedule(sorted(arms), p["repeats"], p["seed"])
        for pos, (rep, name) in enumerate(schedule):
            arm = arms[name]
            key = rep % p["ppw"]["n_keys"] if arm.uses_ppw_keys else None
            spec = {
                **base,
                "session": f"{pos:03d}_{name}_r{rep}",
                "order_pos": pos,
                "repeat": rep,
                "arm": name,
                "arm_spec": p["arms"][name],
                "key_idx": key,
                "iters": p["iters"][arm.engine],
            }
            env = {**env_extra, **arm.env}
            rec = _session(sdir, spec, env, p["session_timeout_s"], gpu=True)
            records.append({**rec, "spec": spec})
    rows = throughput_rows(records, entry, p)
    metrics = serve_metrics(rows, p, weight_bytes, kv, first[0]["fields"])
    metrics["keyring_sha256"] = keyring_sha
    inputs = {
        "model": entry.hub_id,
        "revision": entry.revision,
        "keyring_sha256": keyring_sha,
    }
    _finish(cfg, ident, rows, metrics, "bench_throughput.jsonl", inputs)


def throughput_rows(
    records: Sequence[Mapping[str, Any]],
    entry: ModelEntry,
    p: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Flatten session records into one row per (session, batch).

    Args:
        records: Session records with their `spec` attached.
        entry: Benchmarked model.
        p: Cell params.

    Returns:
        Rows of `bench_throughput.jsonl`.
    """
    rows = []
    out_len = p["output_len"]
    for rec in records:
        spec, info = rec["spec"], rec["child"]["info"]
        snaps = (rec["gpu_before"], rec["gpu_after"])

        def per_gpu(key: str, snaps: tuple = snaps) -> list[list[Any]]:
            return [
                [g["fields"][key] if key in g["fields"] else g[key] for g in s]
                for s in snaps
            ]

        for res in rec["child"]["batches"]:
            b = res["batch"]
            tps = tokens_per_s(res["elapsed_s"], b, out_len)
            lat = ms_per_output_token(res["elapsed_s"], out_len)
            rows.append(
                {
                    **{k: spec[k] for k in ("session", "arm", "repeat")},
                    **{k: spec[k] for k in ("order_pos", "key_idx", "tp")},
                    "model_key": entry.key,
                    "hub_id": entry.hub_id,
                    "revision": entry.revision,
                    "dtype": entry.dtype,
                    "batch": b,
                    "input_len": p["input_len"],
                    "output_len": out_len,
                    "warmup_s": res["warmup_s"],
                    "elapsed_s": res["elapsed_s"],
                    "tok_per_s": tps.tolist(),
                    "ms_per_token": lat.tolist(),
                    "tok_per_s_median": float(np.median(tps)),
                    "proc_gpu_mib": res.get("proc_gpu_mib"),
                    "peak_mem_reserved_bytes": res.get(
                        "peak_mem_reserved_bytes"
                    ),
                    "runner": info["runner"],
                    "async_scheduling": info.get("async_scheduling"),
                    "node": info["node"],
                    "gpu_names": per_gpu("name")[0],
                    "driver": per_gpu("driver_version")[0][0],
                    "clocks_sm_mhz": per_gpu("clocks.sm"),
                    "util_gpu_pct": per_gpu("utilization.gpu"),
                    "other_mem_mib": per_gpu("other_mib"),
                    "other_procs": per_gpu("other_procs"),
                    "contended": rec["contended"],
                }
            )
    return rows


def _summary(
    values: Sequence[float], sessions: Sequence[str], n_boot: int, seed: int
) -> dict[str, Any]:
    labels = sessions if len(set(sessions)) >= 2 else None
    s = summarize_timings(values, clusters=labels, n_boot=n_boot, seed=seed)
    unit = "session" if labels is not None else "iteration"
    return {**dataclasses.asdict(s), "unit": unit}


def serve_metrics(
    rows: Sequence[Mapping[str, Any]],
    p: Mapping[str, Any],
    weight_bytes: int,
    kv: int,
    gpu: Mapping[str, Any],
) -> dict[str, Any]:
    """Return per-(arm, batch) summaries, matched overheads and roofline.

    Args:
        rows: `throughput_rows` output.
        p: Cell params.
        weight_bytes: Model weight bytes.
        kv: KV-cache bytes per token.
        gpu: nvidia-smi fields of the first GPU.

    Returns:
        The cell's metrics.
    """
    n_boot, seed = p["n_boot"], p["seed"]
    hbm = p["hbm_gb_per_s"].get(gpu["name"])
    if hbm is None:
        logger.warning("no HBM bandwidth for {}; no roofline", gpu["name"])
    ctx = mean_decode_context(p["input_len"], p["output_len"])
    groups: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["arm"], r["batch"]), []).append(r)
    arms: dict[str, dict[str, Any]] = {}
    roof: dict[str, float] = {}
    for (arm, b), group in sorted(groups.items()):
        sessions = [r["session"] for r in group for _ in r["tok_per_s"]]
        tps = [v for r in group for v in r["tok_per_s"]]
        lat = [v for r in group for v in r["ms_per_token"]]
        tps_sum = _summary(tps, sessions, n_boot, seed)
        frac = None
        if hbm is not None:
            roof[str(b)] = decode_roofline_tok_s(
                weight_bytes,
                hbm * 1e9,
                batch=b,
                context_tokens=ctx,
                kv_bytes=kv,
                tp=p["tp"],
            )
            frac = fraction_of_roofline(
                tps_sum["median"]["value"], roof[str(b)]
            )
        arms.setdefault(arm, {})[str(b)] = {
            "tok_per_s": tps_sum,
            "ms_per_token": _summary(lat, sessions, n_boot, seed),
            "repeat_median_tok_per_s": {
                str(r["repeat"]): r["tok_per_s_median"] for r in group
            },
            "roofline_fraction": frac,
            "n_contended_sessions": sum(r["contended"] for r in group),
        }
    comps = []
    for treat, control in p["comparisons"]:
        for b in p["batches"]:
            t, c = (
                arms.get(a, {}).get(str(b), {}).get("repeat_median_tok_per_s")
                or {}
                for a in (treat, control)
            )
            reps = sorted(set(t) & set(c), key=int)
            row = {"treat": treat, "control": control, "batch": b}
            row["n_pairs"] = len(reps)
            if len(reps) >= 2:
                o = matched_overhead(
                    [t[r] for r in reps],
                    [c[r] for r in reps],
                    n_boot=n_boot,
                    seed=seed,
                )
                row.update(dataclasses.asdict(o))
            comps.append(row)
    return {
        "kind": "serve",
        "arms": arms,
        "comparisons": comps,
        "roofline_tok_s": roof,
        "weight_bytes": weight_bytes,
        "kv_bytes_per_token": kv,
        "hbm_gb_per_s": hbm,
        "gpu_name": gpu["name"],
        "n_sessions": len({r["session"] for r in rows}),
        "contended": any(r["contended"] for r in rows),
    }


def _check_verify_params(p: Mapping[str, Any]) -> None:
    _int_list(p["threads"], "threads")
    if not isinstance(p["grid"], list) or not p["grid"]:
        raise ConfigError("grid must be a non-empty list")
    for g in p["grid"]:
        if not isinstance(g, Mapping) or set(g) != _GRID_KEYS:
            raise ConfigError(f"grid entry {g} needs keys {sorted(_GRID_KEYS)}")
        if g["mode"] not in {s.value for s in Statistic}:
            raise ConfigError(f"grid mode {g['mode']!r} is not a Statistic")
        _int_list(g["N"], "grid N")
        _int_list(g["L"], "grid L")
        _int_list([g["n_messages"]], "grid n_messages")
    try:
        Role(p["ppw"].get("role"))
    except ValueError as err:
        raise ConfigError(str(err)) from err


def _verify(cfg: CellConfig) -> None:
    p, nfs = cfg.params, cfg.paths.cell_nfs
    _require(p, VERIFY_PARAMS, "verify")
    _check_verify_params(p)
    bank_dir = Path(p["bank_dir"])
    got = sha256_file(bank_dir / BANK_META)
    if got != p["bank_meta_sha256"]:
        raise ConfigError(f"{bank_dir}: bank meta sha256 {got} != configured")
    ident = {"kind": "verify", "params": _params_identity(p)}
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    sdir = nfs / "sessions" / _env_key(ident, [])
    sdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pos, n in enumerate(p["threads"]):
        spec = {
            **_params_identity(p),
            "kind": "verify",
            "session": f"{pos:03d}_threads{n}",
            "threads": n,
        }
        env = dict.fromkeys(THREAD_ENVS, str(n))
        rec = _session(sdir, spec, env, p["session_timeout_s"], gpu=False)
        info = rec["child"]["info"]
        rows += [
            {**r, "threads": n, "info": info} for r in rec["child"]["rows"]
        ]
    inputs = {"bank_dir": str(bank_dir), "bank_meta_sha256": got}
    metrics = verify_metrics(rows, p)
    _finish(cfg, ident, rows, metrics, "bench_verify.jsonl", inputs)


def verify_metrics(
    rows: Sequence[Mapping[str, Any]], p: Mapping[str, Any]
) -> dict[str, Any]:
    """Return per-cell latency summaries, per message and per scored slot."""
    keep = ("threads", "mode", "N", "L", "kind", "status_counts")
    keep += ("n_correct", "n_wrong", "index_build_s", "index_rss_bytes")
    cells = []
    for i, r in enumerate(rows):
        ms = np.asarray(r["msg_ms"], dtype=np.float64)
        slots = np.asarray(r["n_slots"], dtype=np.float64).sum(axis=1)
        s = summarize_timings(ms, n_boot=p["n_boot"], seed=p["seed"] + i)
        cells.append(
            {k: r[k] for k in keep}
            | {
                "msg_ms": dataclasses.asdict(s),
                "slot_ms_median": float(np.median(ms / np.maximum(slots, 1))),
                "stage_ms_median": {
                    k: float(np.median(v)) for k, v in r["stage_ms"].items()
                },
            }
        )
    return {
        "kind": "verify",
        "cells": cells,
        "n_wrong_total": int(sum(c["n_wrong"] for c in cells)),
    }


def _wandb_summary(metrics: Mapping[str, Any]) -> dict[str, float]:
    out = {}
    if metrics["kind"] == "serve":
        for c in metrics["comparisons"]:
            if "overhead_pct" in c:
                pair = f"{c['treat']}_vs_{c['control']}"
                out[f"overhead_pct/{pair}/B{c['batch']}"] = c["overhead_pct"][
                    "value"
                ]
        for arm, by_b in metrics["arms"].items():
            for b, s in by_b.items():
                out[f"tok_per_s/{arm}/B{b}"] = s["tok_per_s"]["median"]["value"]
        return out
    for c in metrics["cells"]:
        parts = (c["mode"], f"N{c['N']}", f"L{c['L']}", c["kind"])
        key = "/".join(("msg_ms_p95", *parts, f"t{c['threads']}"))
        out[key] = c["msg_ms"]["p95"]["value"]
    return out


def _finish(
    cfg: CellConfig,
    ident: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    rows_name: str,
    inputs: Mapping[str, Any],
) -> None:
    nfs = cfg.paths.cell_nfs
    rows_path, tmp = nfs / rows_name, nfs / f".{rows_name}.tmp"
    with tmp.open("w") as fh:
        fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, rows_path)
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    with wandb_run(cfg, TRACK) as run:
        if run is not None:
            run.summary.update(_wandb_summary(metrics))
    write_manifest(nfs, cfg, ident, [rows_path, metrics_path], inputs=inputs)
    logger.info("cell {} done ({} rows)", cfg.cell_id, len(rows))


def run(cfg: CellConfig) -> None:
    """Run one `serve` or `verify` benchmark cell (see the module doc)."""
    if cfg.paths is None:
        raise ConfigError("cell has no output paths")
    kind = cfg.params.get("kind")
    if kind == "serve":
        _serve(cfg)
    elif kind == "verify":
        _verify(cfg)
    else:
        raise ConfigError(f"params.kind must be one of {KINDS}, got {kind!r}")


# ---------------------------------------------------------------------------
# Session subprocess
# ---------------------------------------------------------------------------


def session_main(spec_path: str) -> None:
    """Run one session from its spec file and write its result JSON."""
    setup_logging()
    spec = json.loads(Path(spec_path).read_text())
    if spec["kind"] == "serve":
        arm = build_arm(spec["arm"], spec["arm_spec"])
        session = _vllm_session if arm.engine == "vllm" else _hf_session
        result = session(spec, arm)
    else:
        result = _verify_session(spec)
    me = psutil.Process()
    result["pids"] = [[me.pid, me.create_time()], *result["pids"]]
    result["info"].update(
        node=os.environ.get("LAB_NODE") or socket.gethostname().split(".")[0],
        cpu_model=_cpu_model(),
        loadavg_end=list(os.getloadavg()),
    )
    atomic_write_json(Path(spec["out"]), result)


def _cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return ""


def _timed(fn: Callable[[], Any]) -> tuple[float, Any]:
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def _iterations(
    once: Callable[[int], float], iters: Mapping[str, int]
) -> tuple[list[float], list[float]]:
    warm = [once(i) for i in range(iters["warmup"])]
    timed = [once(iters["warmup"] + i) for i in range(iters["timed"])]
    return warm, timed


def _vllm_session(spec: Mapping[str, Any], arm: ArmSpec) -> dict[str, Any]:
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from senior_design_ai_safety.ppw_vllm import PPWRequest

    entry = model_entry(ROOT / spec["models_file"], spec["model_key"])
    batches, out_len = spec["batches"], spec["output_len"]
    kwargs: dict[str, Any] = {
        "model": entry.hub_id,
        "revision": entry.revision,
        "tokenizer_revision": entry.revision,
        "dtype": entry.dtype,
        "tensor_parallel_size": spec["tp"],
        "disable_custom_all_reduce": spec["tp"] > 1,
        "seed": spec["seed"],
        "gpu_memory_utilization": spec["gpu_memory_utilization"],
        "max_model_len": spec["input_len"] + out_len,
        "max_num_seqs": max(batches),
        "enable_prefix_caching": False,
        "generation_config": "vllm",
    }
    if arm.logits_processors:
        kwargs["logits_processors"] = list(arm.logits_processors)
    if arm.watermark is not None:
        kwargs["watermark_config"] = dict(arm.watermark)
    startup_s, llm = _timed(lambda: LLM(**kwargs))
    vcfg = llm.llm_engine.vllm_config
    runner = "v2" if vcfg.use_v2_model_runner else "v1"
    if runner != arm.runner:
        raise RuntimeError(
            f"arm {arm.name}: expected {arm.runner}, ran {runner}"
        )
    pids = [
        [c.pid, c.create_time()]
        for c in psutil.Process().children(recursive=True)
    ]
    xargs: list[dict[str, Any] | None] = [None] * max(batches)
    if arm.ppw_mode is not None:
        rng = np.random.default_rng([spec["seed"], spec["key_idx"]])
        xargs = [
            PPWRequest(
                mode=arm.ppw_mode,
                keyset=spec["key_idx"],
                record=i % spec["ppw"]["n_records"],
                nonce_seed=int(rng.integers(0, 2**63)),
            ).to_xargs()
            for i in range(max(batches))
        ]
    results = []
    for b in batches:
        prompts = [
            TokensPrompt(prompt_token_ids=x) for x in spec["prompts"][:b]
        ]
        sps = [
            SamplingParams(
                n=1,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                repetition_penalty=1.0,
                ignore_eos=True,
                max_tokens=out_len,
                detokenize=False,
                extra_args=xargs[i],
            )
            for i in range(b)
        ]

        def once(_: int, prompts: list = prompts, sps: list = sps) -> float:
            dt, outs = _timed(
                lambda: llm.generate(prompts, sps, use_tqdm=False)
            )
            lens = {len(o.outputs[0].token_ids) for o in outs}
            if len(outs) != len(prompts) or lens != {out_len}:
                raise RuntimeError(f"B={len(prompts)}: output lengths {lens}")
            return dt

        warm, timed = _iterations(once, spec["iters"])
        mib = process_tree_gpu_mib(os.getpid())
        results.append(
            {
                "batch": b,
                "warmup_s": warm,
                "elapsed_s": timed,
                "proc_gpu_mib": mib,
            }
        )
        logger.info("{} B={}: median {:.3f} s", arm.name, b, np.median(timed))
    sched = vcfg.scheduler_config
    info = {
        "runner": runner,
        "async_scheduling": sched.async_scheduling,
        "max_num_seqs": sched.max_num_seqs,
        "max_num_batched_tokens": sched.max_num_batched_tokens,
        "startup_s": startup_s,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
    }
    llm.llm_engine.engine_core.shutdown()
    return {"batches": results, "info": info, "pids": pids}


@dataclass
class PPWChooser:
    """HF chooser that samples every row with the PPW sampler.

    Runs `ppw_torch.ppw_step` on `log(probs)` at T = 1 (probs are already
    the T-scaled softmax over real ids).

    Attributes:
        states: One message state per batch row; every row stays active.
    """

    states: list[sampler.SamplerState]

    def __call__(self, probs: torch.Tensor, state: DecodeState) -> torch.Tensor:
        """Return the PPW token of every row (`[B]` long)."""
        if len(self.states) != probs.shape[0] or not bool(state.active.all()):
            raise RuntimeError("PPWChooser needs one active row per state")
        picked = ppw_torch.ppw_step(torch.log(probs), self.states)
        return torch.tensor(picked, dtype=torch.long, device=probs.device)


def ppw_states(
    seed: int, key_idx: int, role: str, n_records: int, n: int, it: int
) -> list[sampler.SamplerState]:
    """Return n fresh PPW message states of bench key set `key_idx`.

    Row i uses record `i mod n_records` (address pi(record)); nonces and
    plain-sampling seeds come from `(seed, key_idx, n, it)`.
    """
    params = PPWParams()
    keys = keyset_keyring(_master_seed(seed), key_idx, Role(role))
    tabs = feistel_tables(keys.K_R)
    rng = np.random.default_rng([seed, key_idx, n, it])
    return [
        sampler.start_message(
            keys,
            params,
            int(permute(tabs, i % n_records)),
            np.random.default_rng(int(rng.integers(0, 2**63))),
            nu_P=int(rng.integers(0, 2**params.k_P)),
            nu_O=int(rng.integers(0, 2**params.k_O)),
        )
        for i in range(n)
    ]


def _hf_session(spec: Mapping[str, Any], arm: ArmSpec) -> dict[str, Any]:
    entry = model_entry(ROOT / spec["models_file"], spec["model_key"])
    torch.cuda.set_per_process_memory_fraction(spec["hf_memory_fraction"])
    startup_s, (model, _) = _timed(lambda: load_model(entry, "cuda"))
    out_len, ppw = spec["output_len"], spec["ppw"]
    results = []
    for b in spec["batches"]:
        prompts = spec["prompts"][:b]
        torch.cuda.reset_peak_memory_stats()

        def once(it: int, b: int = b, prompts: list = prompts) -> float:
            chooser = multinomial_chooser
            if arm.chooser == "ppw":
                states = ppw_states(
                    spec["seed"],
                    spec["key_idx"],
                    ppw["role"],
                    ppw["n_records"],
                    b,
                    it,
                )
                chooser = PPWChooser(states)

            def gen() -> Any:
                torch.cuda.synchronize()
                out = decode_batch(
                    model,
                    prompts,
                    out_len,
                    chooser,
                    [spec["seed"] + i for i in range(b)],
                    NO_EOS,
                    real_vocab_size=entry.real_vocab_size,
                    temperature=1.0,
                )
                torch.cuda.synchronize()
                return out

            dt, out = _timed(gen)
            if {len(x) for x in out.ids} != {out_len} or any(out.hit_eos):
                raise RuntimeError(f"B={b}: rows stopped early")
            return dt

        warm, timed = _iterations(once, spec["iters"])
        results.append(
            {
                "batch": b,
                "warmup_s": warm,
                "elapsed_s": timed,
                "peak_mem_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        )
        logger.info("{} B={}: median {:.3f} s", arm.name, b, np.median(timed))
    info = {
        "runner": "hf",
        "startup_s": startup_s,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu_names": [
            torch.cuda.get_device_name(i)
            for i in range(torch.cuda.device_count())
        ],
    }
    return {"batches": results, "info": info, "pids": []}


def replay_bank(bank_dir: Path, classes: Sequence[str] | None) -> ReplayBank:
    """Open a `ppw_hf_io.record_bank` directory as a replay bank.

    Args:
        bank_dir: Bank directory (memory-mapped arrays + meta).
        classes: Content classes to keep; None or empty keeps every row.

    Returns:
        The replay bank (top-k probabilities, tail mass, entropy, sum p^2).
    """
    bank = open_bank(bank_dir)
    a = bank.arrays
    cls_of = np.array([pr["class"] for pr in bank.meta["prompts"]])
    pidx = np.asarray(a["prompt_index"], dtype=np.int64)
    rb = ReplayBank(
        probs=a["topk_probs"],
        tail=a["tail_mass"],
        entropy=a["entropy"],
        sum_p2=a["sum_p2"],
        content_class=cls_of[pidx],
        prompt_index=pidx,
        step=a["step"],
    )
    return rb.select_classes(classes) if classes else rb


def replay_messages(
    bank: ReplayBank,
    keys: KeyRing,
    params: PPWParams,
    length: int,
    kind: str,
    n: int,
    n_true: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Draw n replay messages with `length` scored positions.

    Replay relabels every position with fresh ids, so every token after
    the first h of the `length + h` drawn is scored.

    Args:
        bank: Replay bank.
        keys: Writer (owner) key ring for watermarked messages.
        params: PPW parameters.
        length: Scored positions L.
        kind: 'watermarked' (owner writer, record < n_true) or 'null'
            (plain draws from the same bank).
        n: Messages.
        n_true: Records true writers are drawn from.
        rng: Message generator.

    Returns:
        Per message: tokens, scoring inputs (p_hat = recorded p), true
        address and private nonce (None for nulls).
    """
    if kind not in INPUT_KINDS:
        raise ValueError(f"kind must be one of {INPUT_KINDS}")
    tabs = feistel_tables(keys.K_R)
    out = []
    for _ in range(n):
        addr, writer = None, Writer("null")
        if kind == "watermarked":
            addr = int(permute(tabs, int(rng.integers(0, n_true))))
            writer = Writer("owner", keys=keys, address=addr)
        text = replay_message(bank, length + params.h, writer, params, rng)
        blocks = [text.block(t) for t in range(text.n)]
        scoring = scoring_from_probs(
            text.tokens,
            [p for _, p in blocks],
            [i for i, _ in blocks],
            k=params.match_top,
        )
        out.append(
            {
                "tokens": text.tokens.tolist(),
                "scoring": scoring,
                "address": addr,
                "nu_P": text.segments[0].nu_P,
            }
        )
    return out


def time_verify(
    msgs: Sequence[Mapping[str, Any]],
    stat: Statistic,
    n_warm: int,
    verify: Callable[..., Any],
) -> dict[str, Any]:
    """Time `verify(messages, stat, scoring)` on each message.

    TEXT gets no scoring inputs, LR only `p_obs`, MATCH and DUAL the top-k
    too, so each statistic pays only for its own inputs.

    Args:
        msgs: `replay_messages` output.
        stat: Verifier statistic.
        n_warm: Leading messages run untimed.
        verify: Verifies one artifact; returns a `VerificationResult`.

    Returns:
        Per-message wall ms and stage ms, scored slots (A, O, P), private
        status counts, correct decodes and wrong-record acceptances.
    """
    ms: list[float] = []
    stages: dict[str, list[float]] = {}
    slots, status = [], []
    correct = wrong = 0
    for j, m in enumerate(msgs):
        scoring = None
        if stat is Statistic.LR:
            scoring = [ScoringInputs(m["scoring"].p_obs)]
        elif stat is not Statistic.TEXT:
            scoring = [m["scoring"]]
        dt, res = _timed(lambda m=m, s=scoring: verify([m["tokens"]], stat, s))
        if j < n_warm:
            continue
        ms.append(1e3 * dt)
        for stage, sec in res.timings:
            stages.setdefault(stage, []).append(1e3 * sec)
        slots.append(list(res.n_slots))
        status.append(res.private.status.value)
        dec = res.private.decision
        if res.private.status is Status.AUTHENTICATED:
            right = dec.address == m["address"]
            correct += right and dec.nonces == (m["nu_P"],)
            wrong += not right
    return {
        "msg_ms": ms,
        "stage_ms": stages,
        "n_slots": slots,
        "status_counts": {s: status.count(s) for s in sorted(set(status))},
        "n_correct": int(correct),
        "n_wrong": int(wrong),
    }


def _verify_session(spec: Mapping[str, Any]) -> dict[str, Any]:
    load0 = list(os.getloadavg())
    params = PPWParams()
    role = Role(spec["ppw"]["role"])
    master = _master_seed(spec["seed"])
    keys = keyset_keyring(master, 0, role)
    org = None
    if spec["org"]:
        org = org_verifier(
            OrgMode.SHARED,
            keyset_org_root(master, 0, ROLE_ORG[role]),
            list(range(params.epochs_searched)),
        )
    bank = replay_bank(Path(spec["bank_dir"]), spec["classes"])
    n_warm = spec["n_warmup"]
    need: dict[int, int] = {}
    for g in spec["grid"]:
        for length in g["L"]:
            need[length] = max(need.get(length, 0), n_warm + g["n_messages"])
    msgs = {
        (length, kind): replay_messages(
            bank,
            keys,
            params,
            length,
            kind,
            n,
            spec["n_true_records"],
            np.random.default_rng([spec["seed"], length, k]),
        )
        for length, n in sorted(need.items())
        for k, kind in enumerate(INPUT_KINDS)
    }
    proc = psutil.Process()
    rows = []
    for n_rec in sorted({n for g in spec["grid"] for n in g["N"]}):
        rss0 = proc.memory_info().rss
        t0 = time.perf_counter()
        dix = decode_index(
            build_synthetic_index(keys, params, n_rec)[0], params
        )
        build_s = time.perf_counter() - t0
        rss = proc.memory_info().rss - rss0

        def verify(
            messages: list, stat: Statistic, scoring: list | None, dix=dix
        ) -> Any:
            return verify_artifact(
                messages,
                keys,
                params,
                stat,
                scoring=scoring,
                index=dix,
                org=org,
                scan=spec["scan"],
            )

        for g in (g for g in spec["grid"] if n_rec in g["N"]):
            stat = Statistic(g["mode"])
            for length in g["L"]:
                for kind in INPUT_KINDS:
                    m = msgs[length, kind][: n_warm + g["n_messages"]]
                    res = time_verify(m, stat, n_warm, verify)
                    rows.append(
                        {
                            "mode": stat.value,
                            "N": n_rec,
                            "L": length,
                            "kind": kind,
                            **res,
                            "index_build_s": build_s,
                            "index_rss_bytes": int(rss),
                        }
                    )
                    logger.info(
                        "{} N={} L={} {}: median {:.1f} ms, wrong {}",
                        stat.value,
                        n_rec,
                        length,
                        kind,
                        np.median(res["msg_ms"]),
                        res["n_wrong"],
                    )
    info = {
        "threads_env": {k: os.environ.get(k) for k in THREAD_ENVS},
        "loadavg_start": load0,
        "numpy": np.__version__,
    }
    return {"rows": rows, "info": info, "pids": []}
