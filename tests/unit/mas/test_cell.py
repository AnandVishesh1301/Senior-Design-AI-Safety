from __future__ import annotations

from pathlib import Path

import pytest

import pipelines.mas_episodes as mas_episodes
import tests.unit.mas.test_mas_episodes as tme
from agent_contagion.config import ConfigError
from agent_contagion.mas.cell import (
    CellParams,
    GpuPlan,
    MonitorParams,
    PPWVerifyParams,
    SelectParams,
    ServeParams,
    check_reasoning,
    server_args,
)


def test_serve_params_defaults_follow_max_model_len() -> None:
    s = ServeParams.from_mapping({"max_model_len": 4096, "gpu_mem_gb": 38})
    assert s.request_tokens_p90 == 4096
    assert (s.seed, s.kv_fraction, s.startup_timeout_s) == (0, 0.8, 900.0)
    assert s.gpu_mem_gb == 38 and isinstance(s.gpu_mem_gb, int)
    assert s.max_num_seqs is None and s.logits_processors == ()


def test_serve_params_missing_or_malformed_raise() -> None:
    with pytest.raises(ConfigError, match="missing max_model_len"):
        ServeParams.from_mapping({})
    with pytest.raises(ConfigError, match="serve:"):
        ServeParams.from_mapping({"max_model_len": "long"})


def test_monitor_params_coerce_written_values() -> None:
    m = MonitorParams.from_mapping(
        {"gpu_mem_gb": 10, "max_model_len": "8192", "cap": 4.0}
    )
    assert (m.gpu_mem_gb, m.max_model_len, m.cap) == (10.0, 8192, 4)
    assert m.model is None and m.extra_args == () and dict(m.env) == {}


def test_ppw_verify_params_defaults_and_missing_key() -> None:
    v = PPWVerifyParams.from_mapping(
        {"models_file": "m.yaml", "model_key": "k"}
    )
    assert (v.scorer_cap, v.scorer_timeout_s, v.scan) == (8, 120.0, True)
    with pytest.raises(ConfigError, match="missing 'model_key'"):
        PPWVerifyParams.from_mapping({"models_file": "m.yaml"})


def test_select_params_keep_written_order_as_tuples() -> None:
    s = SelectParams.from_mapping({"seeds": [3, 1], "arms": ["none"]})
    assert list(s.values.items()) == [("seeds", (3, 1)), ("arms", ("none",))]
    with pytest.raises(ConfigError, match="select:"):
        SelectParams.from_mapping({"seeds": 1})


def test_cell_params_optional_fields_default() -> None:
    p = CellParams({"n_boot": 100, "analysis_seed": 7, "monitor": {}})
    assert p.metrics_overrides == {"n_boot": 100, "seed": 7}
    assert p.monitor is None and p.monitor_texts is None
    assert (p.metrics_poll_s, p.viewer_pairs) == (10.0, 2)
    assert p.metrics_file == "configs/mas/metrics.yaml"
    assert p.select.values == {} and p.arm_overrides == {}


def test_serve_incomplete_monitor_block_raises(tmp_path: Path) -> None:
    params = {
        "model": "m",
        "revision": "r",
        "serve": {"max_model_len": 4096, "gpu_mem_gb": 38},
        "monitor": {"model": "m", "revision": "r", "gpu_mem_gb": 10},
    }
    with (
        pytest.raises(ConfigError, match="monitor needs"),
        mas_episodes.serve(params, [], tmp_path, {}, GpuPlan(None, None)),
    ):
        pass


S7 = Path("configs/mas/scenarios/s7_cache_channel.yaml")
S7_SELECT = {"payloads": ["scorer_note"], "arms": ["none"], "seeds": [1]}
THINK = {"enable_thinking": True, "max_tokens": 8192}


def test_profile_overrides_turn_thinking_on_with_its_token_cap() -> None:
    on = mas_episodes.load_inputs(
        tme.params(S7, select=S7_SELECT, profile_overrides=THINK)
    )
    for spec in on.plans[0].specs():
        (prof,) = spec.model_profiles
        assert (prof.enable_thinking, prof.max_tokens) == (True, 8192)
        assert (prof.temperature, prof.top_p) == (1.0, 1.0)
    off = mas_episodes.load_inputs(tme.params(S7, select=S7_SELECT))
    (prof,) = off.plans[0].injected.model_profiles
    assert (prof.enable_thinking, prof.max_tokens) == (False, 1024)


def test_thinking_profiles_need_a_reasoning_parser() -> None:
    p = tme.params(S7, select=S7_SELECT, profile_overrides=THINK)
    plans = mas_episodes.load_inputs(p).plans
    bare = ServeParams.from_mapping(p["serve"])
    with pytest.raises(ConfigError, match="set serve.reasoning_parser"):
        check_reasoning(plans, bare)
    parsed = ServeParams.from_mapping(
        {**p["serve"], "reasoning_parser": "qwen3"}
    )
    check_reasoning(plans, parsed)
    argv = server_args(parsed, "native_tools")
    assert argv[argv.index("--reasoning-parser") + 1] == "qwen3"
    off = mas_episodes.load_inputs(tme.params(S7, select=S7_SELECT)).plans
    check_reasoning(off, bare)


def test_run_refuses_thinking_without_a_reasoning_parser(
    tmp_path: Path,
) -> None:
    p = tme.params(S7, select=S7_SELECT, profile_overrides=THINK)
    with pytest.raises(ConfigError, match="set serve.reasoning_parser"):
        mas_episodes.run(tme.cell(tmp_path, p))
