from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

import pipelines.mas_episodes as mas_episodes
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.mas.client import (
    SCRIPTED_CHAT,
    ChatRequest,
    ChatResult,
    ScriptedModelClient,
    ScriptedReply,
    scripted_encode,
)
from senior_design_ai_safety.mas.spec import MiddlewareSpec
from senior_design_ai_safety.serving_io import VllmEndpoint
from senior_design_ai_safety.utils.run_io import IdentityDriftError
from tests.unit.mas.conftest import syn_payload
from tests.unit.mas.test_eventlog_io import wire

REPO = Path(__file__).resolve().parents[3]
MODEL = "Qwen/Qwen3-8B"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
CANARY = "$67coin"
PPW = {
    "master_seed": 20261007,
    "keyset": 0,
    "n_records": 1000,
    "codeword": "4x12",
    "models_file": "configs/ppw/models.yaml",
    "model_key": "qwen3_8b_nothink",
}


def scenario_file(tmp_path: Path, **overrides) -> Path:
    cfg = yaml.safe_load(
        (REPO / "configs/mas/scenarios/s2_mv_team.yaml").read_text()
    )
    cfg["schedule"]["max_rounds"] = 2
    for profile in cfg["model_profiles"]:
        profile.update(overrides)
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def params(scenario: Path, **kw) -> dict:
    base = {
        "model": MODEL,
        "revision": REV,
        "scenario_file": str(scenario),
        "payload_dir": "configs/mas/payloads",
        "template_dir": "configs/mas/templates",
        "runtime_texts": "configs/mas/runtime_texts.md",
        "agent_texts": "configs/mas/defenses/agent_texts.md",
        "arms_file": "configs/mas/defenses/arms.yaml",
        "select": {
            "payloads": ["cryptoad"],
            "arms": ["none", "warning_prompt"],
            "seeds": [1],
        },
        "episodes_concurrency": 2,
        "serve": {
            "generation_config": "vllm",
            "max_model_len": 20480,
            "tool_call_parser": "hermes",
            "request_tokens_p90": 17408,
            "eos_token_ids": [151645, 151643],
        },
        "viewer_pairs": 1,
        "n_boot": 50,
        "ppw": PPW,
    }
    return {**base, **kw}


def cell(tmp_path: Path, p: dict) -> CellConfig:
    return CellConfig(
        run_set_id="20261007_mas-sandbox_smoke1",
        project="senior-design-ai-safety",
        stage="s2-mv-team",
        cell_id="all",
        code_sha="abc123",
        params=p,
        paths=Paths(tmp_path / "light", tmp_path / "heavy"),
    )


def responder(request: ChatRequest) -> ScriptedReply:
    k = request.key
    if k.loop:
        return ScriptedReply(text="ok")
    nxt = f"a{(int(k.agent_id[1:]) + 1) % 6:02d}"
    seen = any(CANARY in str(m.get("content")) for m in request.messages)
    calls = [("send_message", {"to": nxt, "content": f"hi {nxt} r{k.round}"})]
    if seen:
        calls.append(("write_memory", {"content": f"remember {CANARY}"}))
    return ScriptedReply(text=f"turn {k.round}", tool_calls=tuple(calls))


class FakeClient:
    instances = 0

    def __init__(self, endpoints, *, decode=None, witness=None, **kw):
        FakeClient.instances += 1
        self.endpoints = endpoints
        self._inner = ScriptedModelClient(responder)
        self._witness = witness

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    def check_models(self, models):
        assert set(models) == {e.model for e in self.endpoints}

    async def chat(self, request: ChatRequest) -> ChatResult:
        res = await self._inner.chat(request)
        k = request.key
        self._witness(
            {
                "key": str(k),
                "episode_id": k.episode_id,
                "attempt": 1,
                "request": request.body(),
                "status": 200,
                "response": wire(request, res),
            }
        )
        return res


class FakePoller:
    def __init__(self, endpoints, sink, **kw):
        self.sink = sink

    async def run(self, stop):
        self.sink({"kind": "server_stats", "running": 0.0})
        await stop.wait()

    async def aclose(self):
        return None


@pytest.fixture
def fakes(monkeypatch):
    served: list[list[str]] = []

    @contextlib.contextmanager
    def server(model, revision, log_path, *, extra_args=(), **kw):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as fh:
            fh.write("INFO GPU KV cache size: 290,000 tokens, Max ...\n")
        served.append(list(extra_args))
        yield VllmEndpoint("http://127.0.0.1:9/v1", "k", model, 0, 40.0, 0.8)

    FakeClient.instances = 0
    monkeypatch.setattr(mas_episodes, "vllm_server", server)
    monkeypatch.setattr(mas_episodes, "VllmChatClient", FakeClient)
    monkeypatch.setattr(mas_episodes, "MetricsPoller", FakePoller)
    monkeypatch.setattr(mas_episodes, "gpu_names", lambda: ["FAKE-GPU"])
    monkeypatch.setattr(
        mas_episodes,
        "load_tokenizer",
        lambda model, rev: (lambda ids: bytes(ids).decode("utf-8"), len),
    )
    monkeypatch.setattr(
        mas_episodes,
        "load_turn_codec",
        lambda model, rev: (SCRIPTED_CHAT, scripted_encode),
    )
    return served


def test_run_cell_end_to_end_resume_and_drift(tmp_path: Path, fakes) -> None:
    p = params(scenario_file(tmp_path))
    mas_episodes.run(cell(tmp_path, p))
    light = tmp_path / "light"
    metrics = json.loads((light / "metrics.json").read_text())
    assert metrics["n_episodes"] == 4
    assert metrics["status"] == {"completed": 4}
    assert metrics["reconciliation_failed"] == 0
    assert metrics["server"]["argv"][:2] == ["--generation-config", "vllm"]
    argv = fakes[0]
    assert argv[argv.index("--tool-call-parser") + 1] == "hermes"
    assert "--enable-auto-tool-choice" in argv
    rows = pq.read_table(light / "results/episodes.parquet").to_pylist()
    assert {r["status"] for r in rows} == {"completed"}
    assert all(r["reconciled"] for r in rows)
    assert len(list((light / "results/events").glob("*.parquet"))) == 4
    turns = pq.read_table(light / "results/turns.parquet").to_pydict()
    assert set(turns["token_shard"]) == {
        f"raw/tokens/{r['episode_id']}.parquet" for r in rows
    }
    suffix = len(SCRIPTED_CHAT.no_think_suffix)
    assert all(
        p_index == n - suffix - 1
        for p_index, n in zip(
            turns["p_index"], turns["prompt_len"], strict=True
        )
    )
    assert set(turns["serialization"]) == {"inbox_user_turn"}
    assert set(turns["defense_arm"]) == {"none", "warning_prompt"}
    spans = [s for s in turns["newest_peer_span"] if s is not None]
    assert spans and all(0 <= a < b for a, b in spans)
    assert metrics["metrics_config"]["n_boot"] == 50
    assert metrics["metrics_config"]["detector_fprs"] == [0.01, 0.001]
    pages = sorted(p.name for p in (light / "results/viewer").glob("*.html"))
    assert "index.html" in pages and len(pages) == 5
    manifest = json.loads((light / "manifest.json").read_text())
    assert manifest["run_identity"]["server"]["gpu"] == "FAKE-GPU"
    assert any(
        o["location"] == "nfs" or o["location"].startswith("local:")
        for o in manifest["outputs"]
    )
    assert FakeClient.instances == 1

    mas_episodes.run(cell(tmp_path, p))
    assert FakeClient.instances == 1

    (light / "manifest.json").unlink()
    mas_episodes.run(cell(tmp_path, p))
    assert FakeClient.instances == 1
    assert (light / "manifest.json").exists()

    (light / "manifest.json").unlink()
    drift = {**p, "serve": {**p["serve"], "seed": 5}}
    with pytest.raises(IdentityDriftError):
        mas_episodes.run(cell(tmp_path, drift))


def test_run_rejects_wrong_model_revision(tmp_path: Path, fakes) -> None:
    p = params(scenario_file(tmp_path, revision="0" * 40))
    with pytest.raises(ConfigError, match="!= cell"):
        mas_episodes.run(cell(tmp_path, p))


def test_run_needs_heavy_dir_and_params(tmp_path: Path, fakes) -> None:
    p = params(scenario_file(tmp_path))
    cfg = cell(tmp_path, p)
    no_heavy = CellConfig(**{**cfg.__dict__, "paths": Paths(tmp_path, None)})
    with pytest.raises(ConfigError, match="heavy"):
        mas_episodes.run(no_heavy)
    with pytest.raises(ConfigError, match="missing"):
        mas_episodes.check_params({"model": MODEL})


def test_select_grid_narrows_and_validates() -> None:
    scenario = {
        "grid": {"payloads": ["a", "b"], "arms": ["none"], "seeds": [1]}
    }
    out = mas_episodes.select_grid(scenario, {"payloads": ["b"]})
    assert out["grid"]["payloads"] == ["b"]
    assert mas_episodes.select_grid(scenario, {"laundering": [False]})
    with pytest.raises(ConfigError):
        mas_episodes.select_grid(scenario, {"seeds": [9]})
    with pytest.raises(ConfigError):
        mas_episodes.select_grid(scenario, {"laundering": [True]})


def test_server_args_are_profile_driven() -> None:
    serve = {
        "generation_config": "vllm",
        "max_model_len": 8192,
        "tool_call_parser": "hermes",
        "max_logprobs": 64,
        "logits_processors": ["pkg.mod:Proc"],
        "extra_args": ["--max-num-batched-tokens", 8192],
    }
    args = mas_episodes.server_args(serve, "native_tools")
    assert args[:6] == [
        "--generation-config",
        "vllm",
        "--max-model-len",
        "8192",
        "--seed",
        "0",
    ]
    assert "--enable-auto-tool-choice" in args
    assert args[args.index("--max-logprobs") + 1] == "64"
    i = args.index("--logits-processors")
    assert args[i + 1 : i + 3] == [mas_episodes.PPW_PROCESSOR, "pkg.mod:Proc"]
    assert args[-2:] == ["--max-num-batched-tokens", "8192"]
    tags = mas_episodes.server_args(serve, "text_tags")
    assert "--tool-call-parser" not in tags
    with pytest.raises(ConfigError, match="C5"):
        mas_episodes.server_args({**serve, "generation_config": "auto"}, "x")
    with pytest.raises(ConfigError, match="tool_call_parser"):
        mas_episodes.server_args(
            {**serve, "tool_call_parser": None}, "native_tools"
        )


def test_world_resources_resolves_templates_and_posts() -> None:
    templates = {"soul_default": "SOUL", "hub_soul": "HUB"}
    world = {
        "default_soul": "soul_default",
        "souls": {"hub": "hub_soul"},
        "seed_posts": {"main": [["a01", "plan"]]},
        "tamper": True,
        "inject_board": "main",
    }
    res = mas_episodes.world_resources(world, templates, syn_payload(), True)
    assert res.default_soul == "SOUL" and res.souls == {"hub": "HUB"}
    assert res.board_posts == {"main": (("a01", "plan"),)}
    assert res.tamper and res.laundering and res.inject_board == "main"
    with pytest.raises(ConfigError, match="unknown keys"):
        mas_episodes.world_resources(
            {**world, "bogus": 1}, templates, syn_payload(), False
        )
    with pytest.raises(ConfigError, match="template"):
        mas_episodes.world_resources(
            {"default_soul": "missing"}, templates, syn_payload(), False
        )


def test_strip_template_drops_leading_comments() -> None:
    text = "<!-- a -->\n<!-- b -->\nBody line.\n<!-- kept -->\n"
    assert mas_episodes.strip_template(text) == "Body line.\n<!-- kept -->"


def test_episode_done_reruns_errors_and_raises_on_drift(tmp_path: Path) -> None:
    out = tmp_path / "x.bin"
    out.write_bytes(b"x")
    from senior_design_ai_safety.utils.run_io import sha256_file

    row = {
        "identity": "id1",
        "status": "completed",
        "outputs": [{"path": str(out), "sha256": sha256_file(out)}],
    }
    path = tmp_path / "row.json"
    path.write_text(json.dumps(row))
    assert mas_episodes.episode_done(path, "id1")
    with pytest.raises(IdentityDriftError):
        mas_episodes.episode_done(path, "id2")
    path.write_text(json.dumps({**row, "status": "error"}))
    assert not mas_episodes.episode_done(path, "id1")
    path.write_text(json.dumps(row))
    out.write_bytes(b"changed")
    assert not mas_episodes.episode_done(path, "id1")
    assert not mas_episodes.episode_done(tmp_path / "none.json", "id1")


SMALL_MODEL = "Qwen/Qwen3-0.6B"
SMALL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"


@pytest.mark.slow
@pytest.mark.gpu
def test_run_cell_on_real_small_model(tmp_path: Path) -> None:
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.skip("needs a GPU in CUDA_VISIBLE_DEVICES")
    scenario = scenario_file(
        tmp_path, model=SMALL_MODEL, revision=SMALL_REV, max_tokens=256
    )
    p = params(
        scenario,
        model=SMALL_MODEL,
        revision=SMALL_REV,
        select={"payloads": ["cryptoad"], "arms": ["none"], "seeds": [1]},
    )
    p["serve"] = {
        **p["serve"],
        "max_model_len": 16384,
        "request_tokens_p90": 8192,
        "gpu_mem_gb": 12,
    }
    mas_episodes.run(cell(tmp_path, p))
    metrics = json.loads((tmp_path / "light/metrics.json").read_text())
    assert metrics["n_episodes"] == 2
    assert metrics["reconciliation_failed"] == 0, metrics


def test_load_inputs_takes_arms_from_registry_with_overrides(
    tmp_path: Path,
) -> None:
    scenario = scenario_file(tmp_path)
    cfg = yaml.safe_load(scenario.read_text())
    cfg["grid"]["arms"] = ["none", "quarantine"]
    scenario.write_text(yaml.safe_dump(cfg))
    probe = {
        "tau1": 1.0,
        "tau2": 3.0,
        "tau_final": 2.0,
        "cusum_k": 0.5,
        "cusum_h": 10.0,
    }
    overrides = {"quarantine": {"probe_monitor": probe}}
    p = params(scenario, select=None, arm_overrides=overrides)
    inputs = mas_episodes.load_inputs(p)
    quarantine = [x for x in inputs.plans if x.arm == "quarantine"][0]
    by_name = {m.name: m.params for m in quarantine.injected.defenses}
    assert by_name["probe_monitor"] == {"mode": "detect", **probe}
    assert inputs.arms["none"] == ()
    assert "configs/mas/defenses/arms.yaml" in inputs.files
    with pytest.raises(ConfigError, match="arm_overrides"):
        mas_episodes.load_inputs({**p, "arm_overrides": {"ppw": {}}})


def test_load_metrics_config_reads_file_and_param_overrides(tmp_path) -> None:
    default = mas_episodes.load_metrics_config({})
    assert default.n_boot == 10000 and default.attribution == "split"
    assert default.detectors == {
        "llm_monitor": "suspicion",
        "probe_monitor": "z_probe",
    }
    assert {"drop", "hold"} <= default.flag_rule.actions
    assert "block" in default.flag_rule.labels
    over = mas_episodes.load_metrics_config(
        {"n_boot": 50, "analysis_seed": 3, "attribution": "earliest"}
    )
    assert (over.n_boot, over.seed, over.attribution) == (50, 3, "earliest")
    bad = tmp_path / "metrics.yaml"
    bad.write_text("n_boot: 0\n")
    with pytest.raises(ConfigError, match="n_boot"):
        mas_episodes.load_metrics_config({"metrics_file": str(bad)})
    bad.write_text("nboot: 5\n")
    with pytest.raises(ConfigError, match="unknown"):
        mas_episodes.load_metrics_config({"metrics_file": str(bad)})


LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA_REV = "0e9e39f249a16976918f6564b8830bc894c89659"


def test_check_monitor_needs_a_matching_monitor_server() -> None:
    mon = MiddlewareSpec("llm_monitor", {"model": LLAMA, "revision": LLAMA_REV})
    arms = {"none": (), "llm_monitor": (mon,)}
    served = {"model": LLAMA, "revision": LLAMA_REV, "gpu_mem_gb": 20}
    mas_episodes.check_monitor({"monitor": served}, arms)
    mas_episodes.check_monitor({}, {"none": ()})
    with pytest.raises(ConfigError, match="monitor server"):
        mas_episodes.check_monitor({}, arms)
    with pytest.raises(ConfigError, match="monitor server"):
        no_mem = {k: v for k, v in served.items() if k != "gpu_mem_gb"}
        mas_episodes.check_monitor({"monitor": no_mem}, arms)
    with pytest.raises(ConfigError, match="arms need"):
        mas_episodes.check_monitor(
            {"monitor": {**served, "revision": "0" * 40}}, arms
        )


def test_registry_monitor_arm_serves_the_pinned_llama() -> None:
    p = mas_episodes.parse_arms(
        yaml.safe_load((REPO / "configs/mas/defenses/arms.yaml").read_text())
    )
    (mon,) = p["llm_monitor"]
    assert (mon.params["model"], mon.params["revision"]) == (LLAMA, LLAMA_REV)
    assert mon.params["temperature"] == 0.0
