from __future__ import annotations

from pathlib import Path

import pytest

import pipelines.mas_episodes as mas_episodes
from agent_contagion.config import ConfigError
from agent_contagion.mas.cell import (
    CellParams,
    GpuPlan,
    MonitorParams,
    PPWVerifyParams,
    SelectParams,
    ServeParams,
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
