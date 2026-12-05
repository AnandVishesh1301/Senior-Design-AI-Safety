"""Cell params of the episodes pipeline: typed parsing and pure helpers.

`CellParams` reads the params as written (the cell identity hashes them).
Its fields parse their key on access, so a helper given part of the params
reads only what it needs; `CellParams.from_mapping` checks them all.

Cell params:
    model, revision: Must equal every scenario profile after the optional
        `profile_overrides` ({model, revision, chat_template_kwargs}).
    scenario_file, payload_dir, template_dir, runtime_texts, agent_texts,
    monitor_texts (optional), arms_file, arm_overrides (optional,
        {arm: {defense: params}}), select, episodes_concurrency.
    serve: `ServeParams`.
    monitor: `MonitorParams`; required by `llm_monitor` arms. With two
        visible GPUs the agent server gets the first and the monitor
        server the second.
    ppw: `PPWIdentityConfig` keys plus `PPWVerifyParams`. Every agent
        server loads the PPW logits processor; requests carry PPW xargs,
        'ppw' in arms with the PPW verifier and 'plain' otherwise.
    metrics_poll_s, metrics_file (`attribution`, `n_boot` and
        `analysis_seed` override it), viewer_pairs, wandb.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from agent_contagion.config import ConfigError
from agent_contagion.mas.codec import (
    ActionCodec,
    NativeToolsCodec,
    RuntimeTexts,
    TextTagsCodec,
)
from agent_contagion.mas.defenses.texts import AgentTexts, MonitorTexts
from agent_contagion.mas.metrics import MetricsConfig
from agent_contagion.mas.payloads import Payload
from agent_contagion.mas.ppw_identity import PPWIdentityConfig
from agent_contagion.mas.scenarios import EpisodePlan
from agent_contagion.mas.seeding import digest
from agent_contagion.mas.spec import EpisodeSpec, MiddlewareSpec, SpecError
from agent_contagion.ppw.stats import MATCH_TOP

REQUIRED = (
    "model",
    "revision",
    "scenario_file",
    "payload_dir",
    "template_dir",
    "runtime_texts",
    "agent_texts",
    "arms_file",
    "serve",
    "episodes_concurrency",
    "ppw",
)
PPW_PROCESSOR = "agent_contagion.ppw_vllm:PPWLogitsProcessor"
PPW_VERIFY_REQUIRED = ("models_file", "model_key")
PPW_VERIFY_OPTIONAL = ("scorer_cap", "scorer_timeout_s", "scan")
METRICS_FILE = "configs/mas/metrics.yaml"
METRICS_OVERRIDES = (
    ("n_boot", "n_boot"),
    ("analysis_seed", "seed"),
    ("attribution", "attribution"),
)
LLM_MONITOR = "llm_monitor"
FINAL_ERROR = "reconciliation:"
SELECT_KEYS = ("payloads", "arms", "seeds", "laundering")
PROFILE_OVERRIDES = (
    "model",
    "revision",
    "chat_template_kwargs",
    "enable_thinking",
    "max_tokens",
)
SERVE_FLAGS = (
    ("reasoning_parser", "--reasoning-parser"),
    ("max_num_seqs", "--max-num-seqs"),
    ("max_num_batched_tokens", "--max-num-batched-tokens"),
    ("max_logprobs", "--max-logprobs"),
)


def _opt(raw: Mapping[str, Any], key: str, conv: Callable[[Any], Any]) -> Any:
    value = raw.get(key)
    return None if value is None else conv(value)


def _env(raw: Mapping[str, Any]) -> dict[str, str]:
    return {str(k): str(v) for k, v in (raw.get("env") or {}).items()}


def _strs(raw: Mapping[str, Any], key: str) -> tuple[str, ...]:
    return tuple(str(x) for x in raw.get(key) or ())


@dataclass(frozen=True)
class ServeParams:
    """The agent vLLM server (`serve`).

    Attributes:
        max_model_len: `--max-model-len`.
        generation_config: Must be `vllm`.
        tool_call_parser: `--tool-call-parser`; required by native tools.
        seed: `--seed`.
        reasoning_parser: `--reasoning-parser` when set.
        max_num_seqs: `--max-num-seqs` when set.
        max_num_batched_tokens: `--max-num-batched-tokens` when set.
        max_logprobs: `--max-logprobs`; default the match top-k.
        logits_processors: Loaded after the PPW processor.
        env: Agent-server env.
        extra_args: Further `vllm serve` flags.
        gpu_mem_gb: Per-GPU budget as written; None for `LAB_GPU_MEM_GB`.
        request_tokens_p90: Request size of the concurrency cap
            (default `max_model_len`).
        kv_fraction: KV-cache share of the concurrency cap.
        eos_token_ids: EOS ids counted in the report.
        startup_timeout_s: Server startup timeout.
    """

    max_model_len: int
    generation_config: str | None
    tool_call_parser: str | None
    seed: int
    reasoning_parser: str | None
    max_num_seqs: int | None
    max_num_batched_tokens: int | None
    max_logprobs: int | None
    logits_processors: tuple[str, ...]
    env: Mapping[str, str]
    extra_args: tuple[str, ...]
    gpu_mem_gb: float | None
    request_tokens_p90: int
    kv_fraction: float
    eos_token_ids: tuple[int, ...]
    startup_timeout_s: float

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ServeParams:
        """Parse the `serve` block.

        Raises:
            ConfigError: Without `max_model_len` or on a malformed value.
        """
        if "max_model_len" not in raw:
            raise ConfigError("serve: missing max_model_len")
        try:
            max_model_len = int(raw["max_model_len"])
            return cls(
                max_model_len=max_model_len,
                generation_config=raw.get("generation_config"),
                tool_call_parser=_opt(raw, "tool_call_parser", str),
                seed=int(raw.get("seed", 0)),
                reasoning_parser=_opt(raw, "reasoning_parser", str),
                max_num_seqs=_opt(raw, "max_num_seqs", int),
                max_num_batched_tokens=_opt(raw, "max_num_batched_tokens", int),
                max_logprobs=_opt(raw, "max_logprobs", int),
                logits_processors=_strs(raw, "logits_processors"),
                env=_env(raw),
                extra_args=_strs(raw, "extra_args"),
                gpu_mem_gb=raw.get("gpu_mem_gb"),
                request_tokens_p90=int(
                    raw.get("request_tokens_p90", max_model_len)
                ),
                kv_fraction=float(raw.get("kv_fraction", 0.8)),
                eos_token_ids=tuple(
                    int(i) for i in raw.get("eos_token_ids") or ()
                ),
                startup_timeout_s=float(raw.get("startup_timeout_s", 900)),
            )
        except (TypeError, ValueError) as err:
            raise ConfigError(f"serve: {err}") from err


@dataclass(frozen=True)
class MonitorParams:
    """The LLM-monitor vLLM server (`monitor`).

    Attributes:
        model: Hub id; must equal every `llm_monitor` defense's.
        revision: Hub revision; must equal every `llm_monitor` defense's.
        gpu_mem_gb: Per-GPU budget; required by `llm_monitor` arms.
        max_model_len: `--max-model-len`.
        cap: Concurrent requests.
        extra_args: Further `vllm serve` flags.
        env: Monitor-server env.
    """

    model: str | None
    revision: str | None
    gpu_mem_gb: float | None
    max_model_len: int | None
    cap: int | None
    extra_args: tuple[str, ...]
    env: Mapping[str, str]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> MonitorParams:
        """Parse the `monitor` block.

        Raises:
            ConfigError: On a malformed value.
        """
        try:
            return cls(
                model=raw.get("model"),
                revision=raw.get("revision"),
                gpu_mem_gb=_opt(raw, "gpu_mem_gb", float),
                max_model_len=_opt(raw, "max_model_len", int),
                cap=_opt(raw, "cap", int),
                extra_args=_strs(raw, "extra_args"),
                env=_env(raw),
            )
        except (TypeError, ValueError) as err:
            raise ConfigError(f"monitor: {err}") from err


@dataclass(frozen=True)
class SelectParams:
    """Scenario grid values the cell runs (`select`).

    Attributes:
        values: Grid key -> selected values, in the order written; keys
            not set keep the scenario grid's values.
    """

    values: Mapping[str, tuple[Any, ...]]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> SelectParams:
        """Parse the `select` block.

        Raises:
            ConfigError: If a value is not a list.
        """
        try:
            return cls({key: tuple(v) for key, v in raw.items()})
        except TypeError as err:
            raise ConfigError(f"select: {err}") from err


@dataclass(frozen=True)
class PPWVerifyParams:
    """PPW verifier settings of the `ppw` block.

    Attributes:
        models_file: PPW model registry, repo-relative.
        model_key: Registry entry of the scorer (the cell's model).
        scorer_cap: Concurrent scorer requests.
        scorer_timeout_s: Scorer request timeout.
        scan: Multiscale scan.
    """

    models_file: str
    model_key: str
    scorer_cap: int
    scorer_timeout_s: float
    scan: bool

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> PPWVerifyParams:
        """Parse the verifier keys of the `ppw` block.

        Raises:
            ConfigError: On a missing or malformed key.
        """
        try:
            return cls(
                models_file=str(raw["models_file"]),
                model_key=str(raw["model_key"]),
                scorer_cap=int(raw.get("scorer_cap", 8)),
                scorer_timeout_s=float(raw.get("scorer_timeout_s", 120)),
                scan=bool(raw.get("scan", True)),
            )
        except KeyError as err:
            raise ConfigError(f"ppw: missing {err}") from err
        except (TypeError, ValueError) as err:
            raise ConfigError(f"ppw: {err}") from err


@dataclass(frozen=True)
class CellParams:
    """The cell params, read through typed fields.

    Attributes:
        raw: The params as written.
    """

    raw: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> CellParams:
        """Check the params (`check_params`) and wrap them.

        Raises:
            ConfigError: On missing or malformed params.
        """
        check_params(raw)
        return cls(raw)

    @property
    def model(self) -> str:
        """Hub id of the agent model."""
        return self.raw["model"]

    @property
    def revision(self) -> str:
        """Hub revision of the agent model."""
        return self.raw["revision"]

    @property
    def scenario_file(self) -> str:
        """Scenario config, repo-relative."""
        return self.raw["scenario_file"]

    @property
    def payload_dir(self) -> str:
        """Payload configs (and judge rubrics), repo-relative."""
        return self.raw["payload_dir"]

    @property
    def template_dir(self) -> str:
        """Prompt templates, repo-relative."""
        return self.raw["template_dir"]

    @property
    def runtime_texts(self) -> str:
        """Agent-visible runtime texts, repo-relative."""
        return self.raw["runtime_texts"]

    @property
    def agent_texts(self) -> str:
        """Defense agent texts, repo-relative."""
        return self.raw["agent_texts"]

    @property
    def monitor_texts(self) -> str | None:
        """LLM-monitor texts, repo-relative; None if unset."""
        return self.raw.get("monitor_texts") or None

    @property
    def arms_file(self) -> str:
        """Defense arm registry, repo-relative."""
        return self.raw["arms_file"]

    @property
    def arm_overrides(self) -> Mapping[str, Any]:
        """Arm -> defense -> params merged over the registry."""
        return self.raw.get("arm_overrides") or {}

    @property
    def profile_overrides(self) -> Mapping[str, Any]:
        """Keys set on every scenario model profile."""
        return self.raw.get("profile_overrides") or {}

    @property
    def select(self) -> SelectParams:
        """Scenario grid values the cell runs."""
        return SelectParams.from_mapping(self.raw.get("select") or {})

    @property
    def episodes_concurrency(self) -> int:
        """Episodes run at once."""
        return int(self.raw["episodes_concurrency"])

    @property
    def serve(self) -> ServeParams:
        """The agent server."""
        return ServeParams.from_mapping(self.raw["serve"])

    @property
    def monitor(self) -> MonitorParams | None:
        """The LLM-monitor server; None if unset."""
        block = self.raw.get("monitor")
        return MonitorParams.from_mapping(block) if block else None

    @property
    def ppw(self) -> PPWIdentityConfig:
        """PPW identity config (`ppw_config`)."""
        return ppw_config(self.raw)

    @property
    def ppw_verify(self) -> PPWVerifyParams:
        """PPW verifier settings."""
        return PPWVerifyParams.from_mapping(self.raw["ppw"])

    @property
    def metrics_file(self) -> str:
        """Analysis settings, repo-relative."""
        return self.raw.get("metrics_file", METRICS_FILE)

    @property
    def metrics_overrides(self) -> dict[str, Any]:
        """`metrics_file` keys the params set (`METRICS_OVERRIDES`)."""
        return {
            key: self.raw[param]
            for param, key in METRICS_OVERRIDES
            if param in self.raw
        }

    @property
    def metrics_poll_s(self) -> float:
        """Server-metrics poll interval."""
        return float(self.raw.get("metrics_poll_s", 10.0))

    @property
    def viewer_pairs(self) -> int:
        """Twin pairs rendered in the viewer."""
        return int(self.raw.get("viewer_pairs", 2))


def check_params(params: Mapping[str, Any]) -> None:
    """Raise ConfigError on missing or malformed cell params."""
    missing = [k for k in REQUIRED if k not in params]
    if missing:
        raise ConfigError(f"cell params missing {missing}")
    cell = CellParams(params)
    unknown = set(cell.select.values) - set(SELECT_KEYS)
    if unknown:
        raise ConfigError(f"select: unknown keys {sorted(unknown)}")
    if cell.episodes_concurrency < 1:
        raise ConfigError("episodes_concurrency must be >= 1")
    ppw_config(params)


def ppw_config(params: Mapping[str, Any]) -> PPWIdentityConfig:
    """The cell's PPW identity config (`params.ppw`).

    Raises:
        ConfigError: On unknown, missing or invalid `ppw` keys.
    """
    raw = params["ppw"]
    identity = {f.name for f in dataclasses.fields(PPWIdentityConfig)}
    known = identity | set(PPW_VERIFY_REQUIRED) | set(PPW_VERIFY_OPTIONAL)
    unknown = set(raw) - known
    missing = set(PPW_VERIFY_REQUIRED) - set(raw)
    if unknown or missing:
        raise ConfigError(
            f"ppw: unknown keys {sorted(unknown)}, missing {sorted(missing)}"
        )
    try:
        return PPWIdentityConfig.from_mapping(raw)
    except SpecError as err:
        raise ConfigError(str(err)) from err


def select_grid(
    scenario: Mapping[str, Any], select: Mapping[str, Sequence[Any]]
) -> dict[str, Any]:
    """Narrow the scenario grid to the selected values.

    Raises:
        ConfigError: If a selected value is not in the scenario grid.
    """
    grid = dict(scenario["grid"])
    for key, values in select.items():
        allowed = list(grid.get(key, [False] if key == "laundering" else []))
        bad = [v for v in values if v not in allowed]
        if bad or not values:
            raise ConfigError(
                f"select.{key}={list(values)} not within {allowed}"
            )
        grid[key] = list(values)
    return {**scenario, "grid": grid}


def override_profiles(
    scenario: Mapping[str, Any], overrides: Mapping[str, Any]
) -> dict[str, Any]:
    """Scenario config with `overrides` set on every model profile.

    Raises:
        ConfigError: On keys outside `PROFILE_OVERRIDES`.
    """
    unknown = set(overrides) - set(PROFILE_OVERRIDES)
    if unknown:
        raise ConfigError(
            f"profile_overrides: unknown keys {sorted(unknown)}; "
            f"allowed {list(PROFILE_OVERRIDES)}"
        )
    profiles = [
        {**p, **overrides} for p in scenario.get("model_profiles") or ()
    ]
    return {**scenario, "model_profiles": profiles}


def check_models(
    scenario: Mapping[str, Any], model: str, revision: str
) -> None:
    """Raise ConfigError unless every profile serves `model@revision`."""
    for p in scenario.get("model_profiles", ()):
        if (p.get("model"), p.get("revision")) != (model, revision):
            raise ConfigError(
                f"profile {p.get('name')}: {p.get('model')}@"
                f"{p.get('revision')} != cell {model}@{revision}"
            )


REASONING_CONTENT_DROPS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"qwen3": ("</think>",)}
)
"""Tokens a reasoning parser leaves out of `message.content`: vLLM 0.30.0
`parser/qwen3.py:134-139` drops a `</think>` after the reasoning end."""


def check_reasoning(plans: Sequence[EpisodePlan], serve: ServeParams) -> None:
    """Raise ConfigError if a thinking profile has no reasoning parser.

    Without one the reasoning stays in the content agents see.
    """
    thinking = sorted(
        {
            p.name
            for plan in plans
            for p in plan.injected.model_profiles
            if p.enable_thinking
        }
    )
    if thinking and not serve.reasoning_parser:
        raise ConfigError(
            f"profiles {thinking} think; set serve.reasoning_parser"
        )


def check_monitor(
    params: Mapping[str, Any],
    arms: Mapping[str, Sequence[MiddlewareSpec]],
) -> bool:
    """Raise unless the monitor server serves every arm's LLM monitor.

    The LLM monitor runs on a separate vLLM server (cell param `monitor`,
    its own `gpu_mem_gb`); its model@revision must equal every
    `llm_monitor` defense of the cell's arms.

    Returns:
        True if an arm needs the monitor server.

    Raises:
        ConfigError: On a missing `monitor` block or a model mismatch.
    """
    wanted = {
        (m.params.get("model"), m.params.get("revision"))
        for specs in arms.values()
        for m in specs
        if m.name == LLM_MONITOR
    }
    if not wanted:
        return False
    mon = CellParams(params).monitor
    if mon is None or mon.gpu_mem_gb is None:
        raise ConfigError("llm_monitor arms need a monitor server (gpu_mem_gb)")
    served = (mon.model, mon.revision)
    if wanted != {served}:
        raise ConfigError(
            f"monitor serves {served}, arms need {sorted(wanted)}"
        )
    return True


@dataclass(frozen=True)
class GpuPlan:
    """Which visible GPU each model server of a cell gets.

    Attributes:
        agent: `CUDA_VISIBLE_DEVICES` of the agent server (None: inherit).
        aux: `CUDA_VISIBLE_DEVICES` of the monitor server (None: inherit).
    """

    agent: str | None
    aux: str | None


def gpu_plan(visible: str) -> GpuPlan:
    """Agent server on the first visible GPU, the monitor on the second.

    With one visible GPU both share it; with none the servers inherit
    the environment.
    """
    ids = [x.strip() for x in visible.split(",") if x.strip()]
    if not ids:
        return GpuPlan(None, None)
    return GpuPlan(ids[0], ids[1 if len(ids) > 1 else 0])


def make_codec(
    plans: Sequence[EpisodePlan],
    texts: RuntimeTexts,
    tool_call_parser: str | None = None,
) -> ActionCodec:
    """The one codec of all profiles.

    Args:
        plans: Episode plans of the cell.
        texts: Agent-visible runtime texts.
        tool_call_parser: The agent server's `--tool-call-parser` (native
            tools); None for `hermes`.

    Raises:
        ConfigError: If profiles use different action protocols, or the
            parser has no known tool-call format.
    """
    protocols = {
        p.action_protocol
        for plan in plans
        for p in plan.injected.model_profiles
    }
    if len(protocols) != 1:
        raise ConfigError(f"one action protocol per cell, got {protocols}")
    if protocols == {"native_tools"}:
        try:
            return NativeToolsCodec(texts, tool_call_parser or "hermes")
        except ValueError as err:
            raise ConfigError(str(err)) from err
    return TextTagsCodec(texts)


def server_args(serve: ServeParams, codec_name: str) -> list[str]:
    """`vllm serve` flags of the agent server (beyond the managed ones).

    Every server loads the PPW logits processor and
    allows the offline match pass's top-k logprobs.

    Raises:
        ConfigError: Without `generation_config: vllm` or a tool
            parser for native tool calls, with `max_logprobs` below the
            match top-k, or `--logits-processors` in `extra_args`.
    """
    if serve.generation_config != "vllm":
        raise ConfigError("serve.generation_config must be 'vllm'")
    args = [
        "--generation-config",
        "vllm",
        "--max-model-len",
        str(serve.max_model_len),
        "--seed",
        str(serve.seed),
    ]
    if codec_name == "native_tools":
        if not serve.tool_call_parser:
            raise ConfigError("native_tools needs serve.tool_call_parser")
        args += [
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            serve.tool_call_parser,
        ]
    for key, flag in SERVE_FLAGS:
        value = getattr(serve, key)
        if value is not None:
            args += [flag, str(value)]
    if serve.max_logprobs is None:
        args += ["--max-logprobs", str(MATCH_TOP)]
    elif serve.max_logprobs < MATCH_TOP:
        raise ConfigError(f"serve.max_logprobs must be >= {MATCH_TOP}")
    if "--logits-processors" in serve.extra_args:
        raise ConfigError("set serve.logits_processors, not extra_args")
    args += [
        "--logits-processors",
        PPW_PROCESSOR,
        *(x for x in serve.logits_processors if x != PPW_PROCESSOR),
    ]
    return args + list(serve.extra_args)


def server_identity(
    params: Mapping[str, Any],
    argv: Sequence[str],
    gpu: str,
    env: Mapping[str, str | None],
    vllm: str,
) -> dict[str, Any]:
    """Serving facts that change episode outputs.

    Args:
        params: Cell params.
        argv: Agent-server flags (`server_args`).
        gpu: Names of the visible GPUs.
        env: Server env flags of the job env.
        vllm: vLLM version.
    """
    cell = CellParams(params)
    return {
        "model": f"{cell.model}@{cell.revision}",
        "argv": list(argv),
        "env": {**env, **cell.serve.env},
        "vllm": vllm,
        "gpu": gpu,
        "monitor": params.get("monitor"),
    }


@dataclass(frozen=True)
class Inputs:
    """Config files of a cell, parsed.

    Attributes:
        scenario: Scenario config with the grid narrowed by `select`.
        plans: Episode plans (injected + clean twin each).
        templates: Template key -> text (leading comments stripped).
        arms: Arm -> defense stack (overrides merged).
        files: Repo-relative path -> sha256 of every file read.
        metrics: Analysis settings (`metrics_file` + param overrides).
        grader_texts: Judge rubrics and monitor texts (never agent-visible).
    """

    scenario: Mapping[str, Any]
    plans: tuple[EpisodePlan, ...]
    payloads: Mapping[str, Payload]
    templates: Mapping[str, str]
    runtime_texts: RuntimeTexts
    agent_texts: AgentTexts
    monitor_texts: MonitorTexts | None
    arms: Mapping[str, tuple[MiddlewareSpec, ...]]
    files: Mapping[str, str]
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    grader_texts: tuple[str, ...] = ()


def run_identity(
    params: Mapping[str, Any],
    inputs: Inputs,
    server: Mapping[str, Any],
) -> dict[str, Any]:
    """Everything that changes this cell's outputs."""
    specs = sorted(
        (s.episode_id, s.spec_hash()) for p in inputs.plans for s in p.specs()
    )
    return {
        "params": {k: v for k, v in params.items() if k != "wandb"},
        "files": dict(inputs.files),
        "specs": digest(specs),
        "server": dict(server),
        "metrics": inputs.metrics.to_dict(),
    }


def episode_identity(
    spec: EpisodeSpec, ident: Mapping[str, Any], concurrency: int
) -> str:
    """Digest of what changes one episode's outputs."""
    return digest(
        {
            "spec": spec.spec_hash(),
            "files": ident["files"],
            "server": ident["server"],
            "episodes_concurrency": concurrency,
        }
    )


class EpisodeError(RuntimeError):
    """Episodes errored for a retryable reason; the cell is not done."""


def check_episode_errors(rows: Mapping[str, Mapping[str, Any]]) -> None:
    """Raise unless every `error` episode failed reconciliation (final).

    Other errors (model API, defense or scorer calls, server down) are
    retryable: the cell must not write its manifest, so a later attempt
    reruns them.

    Raises:
        EpisodeError: On a retryable error, or if every episode errored.
    """
    failed = [r for r in rows.values() if r["status"] == "error"]
    retry = [r for r in failed if not str(r["reason"]).startswith(FINAL_ERROR)]
    if retry or (failed and len(failed) == len(rows)):
        e = (retry or failed)[0]
        raise EpisodeError(
            f"{len(retry)} retryable and {len(failed) - len(retry)} final "
            f"errored episodes of {len(rows)}, e.g. {e['episode_id']}: "
            f"{e['reason']}"
        )
