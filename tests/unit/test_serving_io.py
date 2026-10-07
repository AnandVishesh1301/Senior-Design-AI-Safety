from __future__ import annotations

import os
import sys
from pathlib import Path

import psutil
import pytest

from senior_design_ai_safety import serving_io
from senior_design_ai_safety.serving_io import (
    GpuContendedError,
    ServerStartupError,
    post_json,
    vllm_server,
)

FAKE_SERVER = r"""
import http.server, json, os, sys
mode, port = sys.argv[1], int(sys.argv[2])
if mode != "ok":
    print(mode, flush=True)
    sys.exit(1)
key = os.environ["VLLM_API_KEY"]
assert os.environ["FLASHINFER_DISABLE_JIT"] == "1"
env = os.environ
print("ENV", env.get("PPW_KEYRING_PATH"), env.get("CUDA_VISIBLE_DEVICES"))
sys.stdout.flush()
assert key not in " ".join(sys.argv)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
    def do_POST(self):
        ok = self.headers["Authorization"] == f"Bearer {key}"
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200 if ok else 401)
        self.end_headers()
        self.wfile.write(json.dumps({"echo": json.loads(body)}).encode())
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch):
    """Replace `vllm serve` with FAKE_SERVER in the given mode."""

    real_argv = serving_io._serve_argv

    def use(mode: str) -> list[list[str]]:
        calls: list[list[str]] = []

        def argv(model, revision, port, utilization, extra_args):
            calls.append(
                real_argv(model, revision, port, utilization, extra_args)
            )
            return [sys.executable, "-c", FAKE_SERVER, mode, str(port)]

        monkeypatch.setattr(serving_io, "_serve_argv", argv)
        monkeypatch.setattr(
            serving_io, "visible_gpu_total_mib", lambda env=None: 81920
        )
        monkeypatch.setattr(serving_io, "POLL_S", 0.05)
        monkeypatch.setenv("LAB_GPU_MEM_GB", "12")
        return calls

    return use


def test_vllm_server_healthy_serves_with_key_then_stops(
    fake, tmp_path: Path
) -> None:
    calls = fake("ok")
    with vllm_server("org/m", "abc123", tmp_path / "s.log") as ep:
        assert ep.base_url.startswith("http://127.0.0.1:")
        assert ep.gpu_mem_gb == 12.0 and ep.gpu_memory_utilization == 0.1375
        assert post_json(ep, "/completions", {"x": 1}) == {"echo": {"x": 1}}
        pid = ep.pid
    assert not psutil.pid_exists(pid)
    argv = calls[0]
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("--revision") + 1] == "abc123"
    assert argv[argv.index("--tokenizer-revision") + 1] == "abc123"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.1375"
    assert "--api-key" not in argv


def test_vllm_server_memory_race_raises_gpu_contended(
    fake, tmp_path: Path
) -> None:
    fake("Error in memory profiling. Initial free memory 3 GiB")
    with pytest.raises(GpuContendedError):
        with vllm_server("org/m", "abc123", tmp_path / "s.log"):
            pass


def test_vllm_server_config_error_raises_startup_error(
    fake, tmp_path: Path
) -> None:
    fake("ValueError: No available memory for the cache blocks.")
    with pytest.raises(ServerStartupError) as exc:
        with vllm_server("org/m", "abc123", tmp_path / "s.log"):
            pass
    assert not isinstance(exc.value, GpuContendedError)


@pytest.mark.parametrize(
    ("kwargs", "env_budget"),
    [
        ({"extra_args": ["--gpu-memory-utilization=0.9"]}, "12"),
        ({"extra_args": ["--port", "8000"]}, "12"),
        ({}, ""),  # no budget anywhere
    ],
)
def test_vllm_server_bad_arguments_raise(
    fake, tmp_path: Path, monkeypatch, kwargs: dict, env_budget: str
) -> None:
    fake("ok")
    monkeypatch.setenv("LAB_GPU_MEM_GB", env_budget)
    with pytest.raises(ValueError):
        with vllm_server("org/m", "abc123", tmp_path / "s.log", **kwargs):
            pass


def test_vllm_server_unpinned_revision_raises(fake, tmp_path: Path) -> None:
    fake("ok")
    with pytest.raises(ValueError):
        with vllm_server("org/m", "", tmp_path / "s.log"):
            pass


def test_vllm_server_env_reaches_server_only_and_sizes_budget(
    fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake("ok")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("PPW_KEYRING_PATH", raising=False)
    seen: list[str] = []

    def total(env=None):
        seen.append(env["CUDA_VISIBLE_DEVICES"])
        return 49152

    monkeypatch.setattr(serving_io, "visible_gpu_total_mib", total)
    env = {"CUDA_VISIBLE_DEVICES": "5", "PPW_KEYRING_PATH": "/k/ring.json"}
    log = tmp_path / "s.log"
    with vllm_server("org/m", "abc123", log, env=env) as ep:
        assert ep.gpu_memory_utilization == 0.2291  # (12 - 1) / 48 GiB
    assert seen == ["5"]
    assert "ENV /k/ring.json 5" in log.read_text()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert "PPW_KEYRING_PATH" not in os.environ


@pytest.mark.parametrize("key", ["VLLM_API_KEY", "FLASHINFER_DISABLE_JIT"])
def test_vllm_server_env_rejects_managed_keys(
    fake, tmp_path: Path, key: str
) -> None:
    fake("ok")
    with pytest.raises(ValueError, match="env may not set"):
        with vllm_server("org/m", "abc123", tmp_path / "s.log", env={key: "x"}):
            pass


def test_visible_gpu_total_mib_reads_given_env() -> None:
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        serving_io.visible_gpu_total_mib({"CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    with pytest.raises(RuntimeError, match="PCI_BUS_ID"):
        serving_io.visible_gpu_total_mib({"CUDA_VISIBLE_DEVICES": "1"})
