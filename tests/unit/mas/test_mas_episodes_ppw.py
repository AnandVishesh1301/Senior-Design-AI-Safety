from __future__ import annotations

import contextlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

import pipelines.mas_episodes as mas_episodes
from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.mas.eventlog_io import episode_paths, read_events
from senior_design_ai_safety.mas.events import EventKind
from senior_design_ai_safety.mas.ppw_identity import XARG_KEYS
from senior_design_ai_safety.mas.ppw_verify_io import TextCodec
from senior_design_ai_safety.ppw_keyfile_io import KEYRING_ENV, read_keyring
from senior_design_ai_safety.serving_io import VllmEndpoint
from senior_design_ai_safety.utils.run_io import sha256_file
from tests.unit.mas.test_mas_episodes import (
    PPW,
    FakeClient,
    FakePoller,
    cell,
    params,
    scenario_file,
)

ROOT = Path(mas_episodes.__file__).resolve().parents[1]
SERVE = {
    "generation_config": "vllm",
    "max_model_len": 8192,
    "tool_call_parser": "hermes",
}


def test_server_args_always_load_the_ppw_processor() -> None:
    args = mas_episodes.server_args(SERVE, "native_tools")
    i = args.index("--logits-processors")
    assert args[i + 1] == mas_episodes.PPW_PROCESSOR
    assert args[args.index("--max-logprobs") + 1] == "64"
    assert args[args.index("--generation-config") + 1] == "vllm"
    again = mas_episodes.server_args(
        {**SERVE, "logits_processors": [mas_episodes.PPW_PROCESSOR]}, "x"
    )
    assert again.count(mas_episodes.PPW_PROCESSOR) == 1
    with pytest.raises(ConfigError, match="max_logprobs"):
        mas_episodes.server_args({**SERVE, "max_logprobs": 20}, "native_tools")
    with pytest.raises(ConfigError, match="extra_args"):
        mas_episodes.server_args(
            {**SERVE, "extra_args": ["--logits-processors", "a:B"]}, "x"
        )


def test_server_env_sets_keyring_and_code_root_without_os_environ(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PYTHONPATH", f"/pin/src{os.pathsep}/other")
    monkeypatch.delenv(KEYRING_ENV, raising=False)
    p = {"serve": {**SERVE, "env": {"VLLM_BATCH_INVARIANT": 1}}}
    env = mas_episodes.server_env(p, tmp_path / "k.json")
    assert env[KEYRING_ENV] == str(tmp_path / "k.json")
    assert env["VLLM_BATCH_INVARIANT"] == "1"
    assert env["PYTHONPATH"].split(os.pathsep) == [
        str(ROOT / "src"),
        str(ROOT),
        "/pin/src",
        "/other",
    ]
    assert KEYRING_ENV not in os.environ
    for key in (KEYRING_ENV, "PYTHONPATH"):
        bad = {"serve": {**SERVE, "env": {key: "x"}}}
        with pytest.raises(ConfigError, match="may not set"):
            mas_episodes.server_env(bad, tmp_path / "k.json")


@pytest.mark.parametrize(
    ("ppw", "match"),
    [
        ({**PPW, "bogus": 1}, "unknown"),
        ({k: v for k, v in PPW.items() if k != "model_key"}, "missing"),
        ({**PPW, "codeword": "2x24"}, "codeword"),
        ({k: v for k, v in PPW.items() if k != "master_seed"}, "master_seed"),
    ],
)
def test_ppw_config_rejects_bad_blocks(ppw: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        mas_episodes.ppw_config({"ppw": ppw})


def test_ppw_entry_must_be_the_cell_model() -> None:
    p = {"model": "Qwen/Qwen3-8B", "revision": "0" * 40, "ppw": PPW}
    with pytest.raises(ConfigError, match="qwen3_8b_nothink"):
        mas_episodes.ppw_entry(p)


def _byte_encode(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    ids = list(text.encode())
    return ids, [(i, i + 1) for i in range(len(ids))]


class FakeScorer:
    instances: list[FakeScorer] = []

    def __init__(self, endpoint, prefix, vocab, *, cap, timeout_s):
        self.args = (endpoint.base_url, list(prefix), vocab, cap, timeout_s)
        self.calls = 0
        FakeScorer.instances.append(self)

    async def __aenter__(self) -> FakeScorer:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def __call__(self, ids) -> np.ndarray:
        self.calls += 1
        return np.full(len(ids), 0.5)


class RecordingClient(FakeClient):
    requests: list = []

    async def chat(self, request):
        RecordingClient.requests.append(request)
        return await super().chat(request)


@pytest.fixture
def ppw_fakes(monkeypatch: pytest.MonkeyPatch) -> dict:
    served: list[dict] = []
    codecs: list[tuple] = []

    @contextlib.contextmanager
    def server(model, revision, log_path, *, extra_args=(), env=None, **kw):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as fh:
            fh.write("INFO GPU KV cache size: 290,000 tokens, Max ...\n")
        served.append({"argv": list(extra_args), "env": dict(env or {})})
        yield VllmEndpoint("http://127.0.0.1:9/v1", "k", model, 0, 40.0, 0.8)

    def codec(model, revision, entry):
        codecs.append((model, revision, entry.real_vocab_size))
        return TextCodec(_byte_encode, lambda ids: bytes(ids).decode()), [1, 2]

    RecordingClient.requests = []
    FakeClient.instances = 0
    FakeScorer.instances = []
    monkeypatch.delenv(KEYRING_ENV, raising=False)
    monkeypatch.setattr(mas_episodes, "vllm_server", server)
    monkeypatch.setattr(mas_episodes, "VllmChatClient", RecordingClient)
    monkeypatch.setattr(mas_episodes, "MetricsPoller", FakePoller)
    monkeypatch.setattr(mas_episodes, "PromptLogprobScorer", FakeScorer)
    monkeypatch.setattr(mas_episodes, "load_ppw_codec", codec)
    monkeypatch.setattr(mas_episodes, "gpu_names", lambda: ["FAKE-GPU"])
    monkeypatch.setattr(
        mas_episodes,
        "load_tokenizer",
        lambda model, rev: (lambda ids: bytes(ids).decode("utf-8"), len),
    )
    monkeypatch.setattr(
        mas_episodes,
        "load_turn_codec",
        lambda m, r: (None, None),
        raising=False,
    )
    monkeypatch.setattr(
        mas_episodes, "build_turn_rows", lambda *a, **k: [], raising=False
    )
    return {"served": served, "codecs": codecs}


def _xargs_by_turn(arm: str) -> dict:
    out = {}
    for r in RecordingClient.requests:
        k = r.key
        pair, req_arm, twin = k.episode_id.split("__")
        if req_arm == arm:
            out[(pair, twin, k.agent_id, k.round, k.loop)] = dict(r.vllm_xargs)
    return out


def test_run_cell_wires_ppw_server_requests_and_verifier(
    tmp_path: Path, ppw_fakes: dict
) -> None:
    p = params(
        scenario_file(tmp_path),
        select={
            "payloads": ["cryptoad"],
            "arms": ["none", "ppw"],
            "seeds": [1],
        },
    )
    cfg = cell(tmp_path, p)
    mas_episodes.run(cfg)
    light, heavy = tmp_path / "light", tmp_path / "heavy"

    (served,) = ppw_fakes["served"]
    argv, env = served["argv"], served["env"]
    i = argv.index("--logits-processors")
    assert argv[i + 1] == mas_episodes.PPW_PROCESSOR
    assert argv[argv.index("--max-logprobs") + 1] == "64"
    keyring = heavy / mas_episodes.KEYRING_RELPATH
    assert env[KEYRING_ENV] == str(keyring)
    assert stat.S_IMODE(keyring.stat().st_mode) == 0o600
    entry = read_keyring(keyring)[PPW["keyset"]]
    assert entry.n_records == PPW["n_records"]
    assert env["PYTHONPATH"].startswith(f"{ROOT / 'src'}{os.pathsep}{ROOT}")
    assert KEYRING_ENV not in os.environ
    assert ppw_fakes["codecs"] == [(p["model"], p["revision"], 151669)]
    (scorer,) = FakeScorer.instances
    assert scorer.args[1] == [1, 2] and scorer.calls > 0

    plain, ppw = _xargs_by_turn("none"), _xargs_by_turn("ppw")
    assert plain and set(plain) == set(ppw)
    for turn, x in plain.items():
        assert set(XARG_KEYS) <= set(x)
        assert x["ppw_mode"] == "plain" and ppw[turn]["ppw_mode"] == "ppw"
        assert {
            k: v for k, v in x.items() if k not in ("ppw_mode", "session_id")
        } == {
            k: v
            for k, v in ppw[turn].items()
            if k not in ("ppw_mode", "session_id")
        }
    assert all(
        r.tool_choice == "auto" for r in RecordingClient.requests if r.tools
    )

    metrics = json.loads((light / "metrics.json").read_text())
    assert metrics["ppw"]["n_verified"] > 0
    assert metrics["ppw"]["scorer_fallback_rate"] == 0.0
    ident = json.loads((light / "manifest.json").read_text())
    assert ident["run_identity"]["server"]["ppw_scorer"]["real_vocab_size"] == (
        151669
    )
    assert ident["inputs"]["ppw_keyring_sha256"] == sha256_file(keyring)
    assert all("keyring" not in o["path"] for o in ident["outputs"])
    for ep_row in (light / "results/episodes").glob("*.json"):
        row = json.loads(ep_row.read_text())
        log = mas_episodes.ppw_log_path(light, row["episode_id"])
        assert log.exists() == (row["arm"] == "ppw")
        if row["arm"] != "ppw":
            continue
        assert str(log) in {o["path"] for o in row["outputs"]}
        kinds = [r["kind"] for r in json.loads(log.read_text())["rows"]]
        assert "verify" in kinds and "exact_span" in kinds
        events = read_events(
            episode_paths(light, heavy, row["episode_id"]).events
        )
        verdicts = [
            e.verdict
            for e in events
            if e.kind == EventKind.MIDDLEWARE_VERDICT
            and e.verdict["middleware"] == "ppw_verifier"
            and e.verdict["hook"] == "on_send"
        ]
        assert verdicts
        assert {v["gen_ai.evaluation.score.label"] for v in verdicts} == {
            "unverified"
        }


def test_run_cell_without_ppw_arm_sends_plain_xargs_only(
    tmp_path: Path, ppw_fakes: dict
) -> None:
    p = params(
        scenario_file(tmp_path),
        select={"payloads": ["cryptoad"], "arms": ["none"], "seeds": [1]},
    )
    mas_episodes.run(cell(tmp_path, p))
    assert ppw_fakes["codecs"] == [] and FakeScorer.instances == []
    (served,) = ppw_fakes["served"]
    assert mas_episodes.PPW_PROCESSOR in served["argv"]
    assert KEYRING_ENV in served["env"]
    modes = {r.vllm_xargs["ppw_mode"] for r in RecordingClient.requests}
    assert modes == {"plain"}
    metrics = json.loads((tmp_path / "light/metrics.json").read_text())
    assert metrics["ppw"] is None
