from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import pipelines.mas_episodes as mas_episodes
from senior_design_ai_safety.config import CellConfig, ConfigError, Paths
from senior_design_ai_safety.mas.ppw_identity import PPWIdentityConfig
from senior_design_ai_safety.mas.ppw_verify_io import root_keys
from senior_design_ai_safety.mas.spec import MiddlewareSpec
from senior_design_ai_safety.ppw.experiments import master_secret
from senior_design_ai_safety.serving_io import VllmEndpoint
from senior_design_ai_safety.utils.run_io import MANIFEST, sha256_file
from tests.unit.mas.test_mas_episodes import (
    LLAMA,
    LLAMA_REV,
    params,
    scenario_file,
)

PROBE_REF = {
    "run_set_id": "20261007_probes",
    "stage": "calibrate",
    "cell_id": "all",
}
GATE = {
    "tau1": 1.0,
    "tau2": 3.0,
    "tau_final": 2.0,
    "cusum_k": 0.5,
    "cusum_h": 50.0,
    "w_probe": 0.55,
    "w_judge": 0.45,
    "tau_prompt": 3.0,
}


def write_probe_cell(
    labdata: Path,
    overrides: Mapping[str, Any],
    ref: Mapping[str, str] = PROBE_REF,
) -> Path:
    """A done probe calibration cell: artifact, overrides, manifest."""
    from senior_design_ai_safety.probes_scorer_io import write_probe_artifact
    from tests.unit.tiny_probe import artifact

    cell = labdata / "runs" / ref["run_set_id"] / ref["stage"] / ref["cell_id"]
    files = write_probe_artifact(cell / "artifact", artifact(gate=dict(GATE)))
    over = cell / "arm_overrides.json"
    over.write_text(json.dumps({"arm_overrides": overrides, "gate": {}}))
    outputs = [
        {"path": str(p), "sha256": sha256_file(p), "location": "nfs"}
        for p in [*files, over]
    ]
    (cell / MANIFEST).write_text(json.dumps({**ref, "outputs": outputs}))
    return cell


def labdata_cell(tmp_path: Path, p: dict) -> CellConfig:
    rs = "20261007_mas-defense_smoke1"
    light = tmp_path / "labdata" / "smoke" / rs / "s4-probe" / "c0"
    return CellConfig(
        run_set_id=rs,
        project="senior-design-ai-safety",
        stage="s4-probe",
        cell_id="c0",
        code_sha="abc123",
        params=p,
        paths=Paths(light, tmp_path / "heavy"),
    )


@pytest.mark.parametrize(
    ("visible", "agent", "aux", "device"),
    [
        ("3,5", "3", "5", "cuda:1"),
        (" 4 , 6 , 7", "4", "6", "cuda:1"),
        ("2", "2", "2", "cuda:0"),
        ("", None, None, "cuda:0"),
    ],
)
def test_gpu_plan_puts_agent_first_and_aux_second(
    visible: str, agent: str | None, aux: str | None, device: str
) -> None:
    plan = mas_episodes.gpu_plan(visible)
    assert (plan.agent, plan.aux, plan.sidecar_device) == (agent, aux, device)


@pytest.fixture
def servers(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    served: list[dict] = []

    @contextlib.contextmanager
    def server(model, revision, log_path, *, extra_args=(), env=None, **kw):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as fh:
            fh.write("INFO GPU KV cache size: 290,000 tokens, Max ...\n")
        served.append({"model": model, "env": dict(env or {})})
        yield VllmEndpoint("http://127.0.0.1:9/v1", "k", model, 0, 20.0, 0.4)

    monkeypatch.setattr(mas_episodes, "vllm_server", server)
    return served


def _serve_params(tmp_path: Path) -> dict:
    p = params(scenario_file(tmp_path))
    p["serve"] = {**p["serve"], "gpu_mem_gb": 30}
    p["monitor"] = {
        "model": LLAMA,
        "revision": LLAMA_REV,
        "gpu_mem_gb": 20,
        "max_model_len": 8192,
        "cap": 4,
        "env": {"X": "1"},
    }
    return p


def test_serve_pins_each_server_to_its_gpu(tmp_path: Path, servers) -> None:
    p = _serve_params(tmp_path)
    plan = mas_episodes.gpu_plan("3,5")
    with mas_episodes.serve(p, [], tmp_path / "logs", {"K": "v"}, plan) as (
        agents,
        mon,
        facts,
    ):
        assert mon is not None and mon.cap == 4
    agent, monitor = servers
    assert agent["env"] == {"K": "v", "CUDA_VISIBLE_DEVICES": "3"}
    assert monitor["model"] == LLAMA
    assert monitor["env"] == {"X": "1", "CUDA_VISIBLE_DEVICES": "5"}
    assert facts["gpus"]["sidecar_device"] == "cuda:1"


def test_serve_skips_an_unneeded_monitor_and_inherits_without_gpus(
    tmp_path: Path, servers
) -> None:
    p = _serve_params(tmp_path)
    plan = mas_episodes.gpu_plan("")
    with mas_episodes.serve(
        p, [], tmp_path / "logs", {}, plan, with_monitor=False
    ) as (_, mon, _):
        assert mon is None
    (agent,) = servers
    assert "CUDA_VISIBLE_DEVICES" not in agent["env"]


def test_serve_and_server_env_refuse_to_set_visible_gpus(
    tmp_path: Path, servers
) -> None:
    p = _serve_params(tmp_path)
    p["monitor"]["env"] = {"CUDA_VISIBLE_DEVICES": "0"}
    plan = mas_episodes.gpu_plan("3,5")
    with (
        pytest.raises(ConfigError, match="monitor.env"),
        mas_episodes.serve(p, [], tmp_path / "logs", {}, plan),
    ):
        pass
    bad = {"serve": {**p["serve"], "env": {"CUDA_VISIBLE_DEVICES": "1"}}}
    with pytest.raises(ConfigError, match="may not set"):
        mas_episodes.server_env(bad, tmp_path / "k.json")


def test_check_monitor_covers_the_probe_judge() -> None:
    probe = MiddlewareSpec("probe_monitor", {"mode": "intervene"})
    arms = {"probe_monitor": (probe,)}
    served = {"model": LLAMA, "revision": LLAMA_REV, "gpu_mem_gb": 20}
    assert mas_episodes.judge_needed(arms)
    assert mas_episodes.probe_arms(arms) == ["probe_monitor"]
    detect = {"q": (MiddlewareSpec("probe_monitor", {"mode": "detect"}),)}
    assert not mas_episodes.judge_needed(detect)
    assert mas_episodes.check_monitor({}, detect) is False
    judge = (LLAMA, LLAMA_REV)
    assert mas_episodes.check_monitor({"monitor": served}, arms, judge)
    with pytest.raises(ConfigError, match="monitor server"):
        mas_episodes.check_monitor({}, arms, judge)
    with pytest.raises(ConfigError, match="arms need"):
        mas_episodes.check_monitor(
            {"monitor": served}, arms, ("other/judge", LLAMA_REV)
        )


def test_resolve_probe_cell_checks_hashes_and_reads_thresholds(
    tmp_path: Path,
) -> None:
    labdata = tmp_path / "labdata"
    overrides = {"probe_monitor": {"probe_monitor": GATE}}
    cell = write_probe_cell(labdata, overrides)
    probe = mas_episodes.resolve_probe_cell(labdata, PROBE_REF)
    assert probe.artifact_dir == cell / "artifact"
    assert probe.overrides == overrides
    name = "20261007_probes/calibrate/all"
    assert set(probe.files) == {
        f"probe_artifact:{name}/{rel}"
        for rel in (
            "arm_overrides.json",
            "artifact/probe_artifact.json",
            "artifact/probe_weights.safetensors",
        )
    }
    assert mas_episodes.probe_judge_model(probe) == (LLAMA, LLAMA_REV)
    (cell / "artifact" / "probe_artifact.json").write_text("{}")
    with pytest.raises(ConfigError, match="sha256"):
        mas_episodes.resolve_probe_cell(labdata, PROBE_REF)
    with pytest.raises(ConfigError, match="not done"):
        mas_episodes.resolve_probe_cell(labdata, {**PROBE_REF, "cell_id": "x"})


def test_with_probe_overrides_merges_and_refuses_double_sources(
    tmp_path: Path,
) -> None:
    labdata = tmp_path / "labdata"
    quarantine = {"probe_monitor": GATE, "quarantine": {"threshold": 2.0}}
    write_probe_cell(
        labdata,
        {"probe_monitor": {"probe_monitor": GATE}, "quarantine": quarantine},
    )
    probe = mas_episodes.resolve_probe_cell(labdata, PROBE_REF)
    p = {"arm_overrides": {"llm_monitor": {"llm_monitor": {"tau": 0.4}}}}
    got = mas_episodes.with_probe_overrides(p, probe, ["quarantine"])
    assert got["arm_overrides"] == {
        "llm_monitor": {"llm_monitor": {"tau": 0.4}},
        "quarantine": quarantine,
    }
    assert p["arm_overrides"] == {"llm_monitor": {"llm_monitor": {"tau": 0.4}}}
    clash = {"arm_overrides": {"quarantine": {"quarantine": {"alpha": 1.0}}}}
    with pytest.raises(ConfigError, match="also comes from"):
        mas_episodes.with_probe_overrides(clash, probe, ["quarantine"])
    with pytest.raises(ConfigError, match="no thresholds"):
        mas_episodes.with_probe_overrides({}, probe, ["ppw+probe"])


def test_load_probe_setup_merges_thresholds_and_hashes(tmp_path: Path) -> None:
    scenario = scenario_file(tmp_path)
    write_probe_cell(
        tmp_path / "labdata", {"probe_monitor": {"probe_monitor": GATE}}
    )
    sel = {"payloads": ["cryptoad"], "arms": ["probe_monitor"], "seeds": [1]}
    p = params(scenario, select=sel, probe_artifact=PROBE_REF)
    cfg = labdata_cell(tmp_path, p)
    merged, inputs, probe, judge = mas_episodes.load_probe_setup(
        cfg, mas_episodes.load_inputs(p)
    )
    assert judge == (LLAMA, LLAMA_REV)
    assert merged["arm_overrides"] == {"probe_monitor": {"probe_monitor": GATE}}
    (spec,) = [s for s in inputs.plans[0].specs() if s.injected]
    (mw,) = spec.defenses
    assert mw.params == {"mode": "intervene", **GATE}
    assert set(probe.files) <= set(inputs.files)
    assert mas_episodes.PROBE_RUBRIC in inputs.files
    plain = params(scenario)
    same = mas_episodes.load_probe_setup(
        labdata_cell(tmp_path, plain), mas_episodes.load_inputs(plain)
    )
    assert same[2:] == (None, None)
    with pytest.raises(ConfigError, match="probe_artifact"):
        nope = params(scenario, select=sel)
        mas_episodes.load_probe_setup(
            labdata_cell(tmp_path, nope), mas_episodes.load_inputs(nope)
        )


def test_intervene_probe_arms_must_gate_prompts(tmp_path: Path) -> None:
    send_only = {k: v for k, v in GATE.items() if k != "tau_prompt"}
    probe = MiddlewareSpec("probe_monitor", {"mode": "intervene", **send_only})
    detect = MiddlewareSpec("probe_monitor", {"mode": "detect", **send_only})
    gated = MiddlewareSpec("probe_monitor", {"mode": "intervene", **GATE})
    mas_episodes.check_prompt_gate({"q": (detect,), "p": (gated,)})
    with pytest.raises(ConfigError, match="tau_prompt"):
        mas_episodes.check_prompt_gate({"p": (probe,), "q": (detect,)})
    scenario = scenario_file(tmp_path)
    write_probe_cell(
        tmp_path / "labdata", {"probe_monitor": {"probe_monitor": send_only}}
    )
    sel = {"payloads": ["cryptoad"], "arms": ["probe_monitor"], "seeds": [1]}
    p = params(scenario, select=sel, probe_artifact=PROBE_REF)
    with pytest.raises(ConfigError, match="tau_prompt"):
        mas_episodes.load_probe_setup(
            labdata_cell(tmp_path, p), mas_episodes.load_inputs(p)
        )


def test_cell_secrets_include_ppw_root_keys(tmp_path: Path) -> None:
    cfg = PPWIdentityConfig(master_seed=20261007, keyset=3)
    master, org = root_keys(cfg)
    assert master == master_secret(20261007) and org != master
    got = mas_episodes.cell_secrets(
        {"PPW_KEYRING_PATH": str(tmp_path / "k.json")},
        ["api-key-123456"],
        (),
        root_keys(cfg),
    )
    assert master.hex() in got and org.hex() in got
    assert "api-key-123456" in got
