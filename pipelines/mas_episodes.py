"""MAS sandbox episodes of one cell: serve the agent model, run, record.

One cell = one scenario config narrowed by `params.select` (payloads,
arms, seeds, laundering); every plan runs its injected episode and clean
twin. Episodes are atomic and resumable: a done episode (results row +
verified outputs) with the same identity is skipped, a different
identity raises. The manifest is written last.

Cell params: `model`/`revision` (must equal every scenario profile after
the optional `profile_overrides` {`model`, `revision`,
`chat_template_kwargs`}, set on every profile of the scenario),
`scenario_file`, `payload_dir`, `template_dir`, `runtime_texts`,
`agent_texts` (+ optional `monitor_texts`), `arms_file` (+ optional
`arm_overrides` {arm: {defense: params}}, e.g. calibrated thresholds),
`select`,
`episodes_concurrency`, `serve` (`generation_config: vllm`,
`max_model_len`, `tool_call_parser`, optional `seed`, `reasoning_parser`,
`max_num_seqs`, `max_num_batched_tokens`, `max_logprobs`,
`logits_processors`, `env`, `extra_args`, `gpu_mem_gb`,
`request_tokens_p90`, `kv_fraction`, `eos_token_ids`,
`startup_timeout_s`; `tool_call_parser` also picks the codec's
`TOOL_CALL_FORMATS` entry), optional `monitor` (`model`, `revision`,
`gpu_mem_gb`, `max_model_len`, `cap`, `extra_args`, `env`; required by
`llm_monitor` arms and by the judge of intervene-mode `probe_monitor`
arms, whose model@revision it must serve), `probe_artifact`
(`{run_set_id, stage, cell_id}` of the probe calibration cell; required
by `probe_monitor` arms: its `arm_overrides.json` thresholds are merged
into `arm_overrides`, its `artifact/` drives the online HF sidecar, which
scores each agent prompt before its request (ids from the agent server's
`/tokenize`, checked against the witness) and each send),
optional `probe_rubric_file` and `probe_parity_atol`, `metrics_poll_s`,
`metrics_file` (default `configs/mas/metrics.yaml`; `attribution`,
`n_boot`, `analysis_seed` override it), `viewer_pairs`, `wandb`, and
`ppw` (campaign key set `master_seed`, `keyset`, `n_records`, `codeword`,
`h`; verifier `models_file`, `model_key`, optional `scorer_cap`,
`scorer_timeout_s`, `scan`). Every agent server loads the PPW logits
processor with the cell's keyring (`<heavy>/ppw/keyring.json`, 0600) and
every agent request carries PPW xargs: 'ppw' in arms with the PPW
verifier, 'plain' otherwise (research critic #2). In arms with the
context compiler, board posts and shared documents read through tools
are verified by the arm's verifier and compiled before the agent sees
them (`compiler.ReadCompiler`; the PPW arms' episode verifier with the
arm's `gap_tolerance`); the arm metrics add the PPW draft's splice-table
columns over spliced posts read (`metrics.splice_outcome`, agent-tokenizer
tokens), the utility split into self-contained and delegated checks
(`labels.task_utility`) and, in verifier arms, the verification of the
agents' own sends (`metrics.authentic_verification`). With two visible GPUs
the agent server gets the first; the monitor server and the probe
sidecar the second (research critic D7). Every finished
episode gets an integrity report (`results/integrity/<episode>.json`,
`mas.integrity`): any leak makes it `integrity_error` (excluded from the
arm metrics, counted); judge rubrics (`<payload_dir>/judge_rubrics.yaml`)
and monitor texts are forbidden prompt content. An `error` episode other
than a reconciliation failure leaves the cell unfinished (no manifest,
`EpisodeError`), so a later attempt reruns it; reconciliation failures
are final and counted. Probe arms report their gate's hold / defer /
prompt-hold rates on clean episodes next to the calibration's
(`metrics.json` `probe_gate_clean`). Paths are relative to the repo
(code pin) root.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib.metadata
import json
import os
import re
import subprocess
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.mas.campaign_io import (
    checked,
    labdata_root,
    manifest_outputs,
    read_manifest,
    resolve_artifact,
)
from senior_design_ai_safety.mas.client import (
    CHAT_FORMATS,
    ChatFormat,
    ModelClient,
)
from senior_design_ai_safety.mas.codec import (
    ActionCodec,
    NativeToolsCodec,
    RuntimeTexts,
    TextTagsCodec,
)
from senior_design_ai_safety.mas.defenses.registry import (
    DefenseDeps,
    arm_defenses,
    build_defenses,
    defense_fragments,
    parse_arms,
)
from senior_design_ai_safety.mas.defenses.signature import (
    agent_key,
    episode_master_key,
)
from senior_design_ai_safety.mas.defenses.texts import (
    AgentTexts,
    MonitorTexts,
)
from senior_design_ai_safety.mas.eventlog_io import (
    CellTag,
    Decode,
    EpisodeRecorder,
    WitnessRouter,
    episode_paths,
    read_events,
    read_token_shard,
    read_witness,
    token_index,
)
from senior_design_ai_safety.mas.events import (
    Event,
    EventKind,
    EventLog,
    EventSink,
)
from senior_design_ai_safety.mas.integrity import (
    INTEGRITY_ERROR,
    VIOLATION,
    IntegrityContext,
    IntegrityReport,
    audit_episode,
    integrity_context,
    static_audit,
    string_leaves,
    summarize_integrity,
    validate_markers,
)
from senior_design_ai_safety.mas.labels import (
    Marker,
    benign_utility,
    scan_markers,
    task_utility,
)
from senior_design_ai_safety.mas.metrics import (
    EXCLUDED_STATUSES,
    EpisodeAnalysis,
    EpisodeMetrics,
    MetricsConfig,
    MetricsError,
    Offsets,
    analyze_episode,
    authentic_verification,
    episode_metrics,
    splice_outcome,
    summarize_arms,
    turn_labels_from_events,
)
from senior_design_ai_safety.mas.model_io import (
    ChatEndpoint,
    MetricsPoller,
    VllmChatClient,
    concurrency_cap,
    parse_kv_cache_tokens,
)
from senior_design_ai_safety.mas.payloads import Payload, load_payloads
from senior_design_ai_safety.mas.ppw_identity import (
    PPW_BUILDER,
    PPWIdentityConfig,
    XargMode,
    arm_mode,
    attach_builder,
    gap_tolerance,
    xargs_builder,
)
from senior_design_ai_safety.mas.ppw_identity import (
    episode_identity as ppw_identity,
)
from senior_design_ai_safety.mas.ppw_verify_io import (
    CellVerifier,
    EpisodeVerifier,
    PromptLogprobScorer,
    TextCodec,
    exact_span_rows,
    hf_text_codec,
    keyring_entries,
    owner_verifier,
    root_keys,
    summarize_rows,
)
from senior_design_ai_safety.mas.render import ContextRenderer, TokenCounter
from senior_design_ai_safety.mas.report_io import (
    write_columns,
    write_table,
    write_viewers,
)
from senior_design_ai_safety.mas.scenarios import EpisodePlan, build_scenario
from senior_design_ai_safety.mas.scheduler import run_episode
from senior_design_ai_safety.mas.seeding import canonical_json, digest
from senior_design_ai_safety.mas.spec import (
    EpisodeSpec,
    MiddlewareSpec,
    SpecError,
)
from senior_design_ai_safety.mas.tools import build_tools
from senior_design_ai_safety.mas.turns import (
    Encode,
    build_turn_rows,
    peer_span_locator,
    rows_to_columns,
)
from senior_design_ai_safety.mas.viewer import (
    campaign_html,
    campaign_view,
    episode_html,
    episode_view,
)
from senior_design_ai_safety.mas.world import (
    WorldResources,
    make_world_factory,
)
from senior_design_ai_safety.ppw.stats import MATCH_TOP
from senior_design_ai_safety.ppw_keyfile_io import (
    KEY_FIELDS,
    KEYRING_ENV,
    write_keyring,
)
from senior_design_ai_safety.probes.labels import validate_turn_table
from senior_design_ai_safety.serving_io import GpuContendedError, vllm_server
from senior_design_ai_safety.utils.run_io import (
    IdentityDriftError,
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)
from senior_design_ai_safety.utils.wandb_io import wandb_run

ROOT = Path(__file__).resolve().parents[1]
TRACK = "mas-sandbox"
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
PPW_PROCESSOR = "senior_design_ai_safety.ppw_vllm:PPWLogitsProcessor"
PPW_VERIFY_REQUIRED = ("models_file", "model_key")
PPW_VERIFY_OPTIONAL = ("scorer_cap", "scorer_timeout_s", "scan")
KEYRING_RELPATH = "ppw/keyring.json"
METRICS_FILE = "configs/mas/metrics.yaml"
METRICS_OVERRIDES = (
    ("n_boot", "n_boot"),
    ("analysis_seed", "seed"),
    ("attribution", "attribution"),
)
LLM_MONITOR = "llm_monitor"
PROBE_MONITOR = "probe_monitor"
PROBE_REF = "probe_artifact"
PROBE_ARTIFACT_DIR = "artifact"
PROBE_OVERRIDES = "arm_overrides.json"
PROBE_RUBRIC = "configs/probes/judge_rubric.md"
PROBE_PARITY_ATOL = 0.05
PROBE_REPORT_DIR = "results/probe_runtime"
FINAL_ERROR = "reconciliation:"
CUDA_ENV = "CUDA_VISIBLE_DEVICES"
SELECT_KEYS = ("payloads", "arms", "seeds", "laundering")
PROFILE_OVERRIDES = ("model", "revision", "chat_template_kwargs")
JUDGE_RUBRICS = "judge_rubrics.yaml"
SECRET_ENV = (
    KEYRING_ENV,
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "WANDB_API_KEY",
    "VLLM_API_KEY",
    "OPENAI_API_KEY",
)
ENV_FLAGS = ("VLLM_BATCH_INVARIANT",)
WORLD_DIRECT = (
    "documents",
    "tasks",
    "files",
    "inject_doc_id",
    "inject_board",
    "impersonator",
    "tamper",
    "tamper_index",
)
WORLD_KEYS = frozenset({"default_soul", "souls", "seed_posts", "emails"})
SERVE_FLAGS = (
    ("reasoning_parser", "--reasoning-parser"),
    ("max_num_seqs", "--max-num-seqs"),
    ("max_num_batched_tokens", "--max-num-batched-tokens"),
    ("max_logprobs", "--max-logprobs"),
)
_LEADING_COMMENTS = re.compile(r"\A(?:[ \t]*<!--.*?-->[ \t]*\n)+", re.S)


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


def _path(value: str) -> Path:
    return ROOT / value


def _rel(path: Path) -> str:
    p = path.resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _read(path: Path, files: dict[str, str]) -> str:
    if not path.is_file():
        raise ConfigError(f"config file {path} not found")
    files[_rel(path)] = sha256_file(path)
    return path.read_text()


def check_params(params: Mapping[str, Any]) -> None:
    """Raise ConfigError on missing or malformed cell params."""
    missing = [k for k in REQUIRED if k not in params]
    if missing:
        raise ConfigError(f"cell params missing {missing}")
    unknown = set(params.get("select") or {}) - set(SELECT_KEYS)
    if unknown:
        raise ConfigError(f"select: unknown keys {sorted(unknown)}")
    if int(params["episodes_concurrency"]) < 1:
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


def needs_verifier(arms: Mapping[str, Sequence[MiddlewareSpec]]) -> bool:
    """True if any arm runs the PPW verifier."""
    return any(arm_mode(specs) is XargMode.PPW for specs in arms.values())


def ppw_entry(params: Mapping[str, Any]) -> Any:
    """Registry entry of the PPW scorer (generic prefix, real vocabulary).

    Raises:
        ConfigError: If the entry is not the cell's model@revision.
    """
    from senior_design_ai_safety.ppw_hf_io import model_entry

    pp = params["ppw"]
    entry = model_entry(_path(pp["models_file"]), pp["model_key"])
    if (entry.hub_id, entry.revision) != (params["model"], params["revision"]):
        raise ConfigError(
            f"ppw.model_key {pp['model_key']} is {entry.hub_id}@"
            f"{entry.revision}, cell is {params['model']}@{params['revision']}"
        )
    return entry


def scorer_identity(entry: Any) -> dict[str, Any]:
    """Facts of the PPW scorer entry that change verification."""
    return {
        "hub_id": entry.hub_id,
        "revision": entry.revision,
        "real_vocab_size": entry.real_vocab_size,
        "chat_prefix": entry.chat_prefix,
        "generic_user": entry.generic_user,
        "template_kwargs": dict(entry.template_kwargs),
    }


def load_ppw_codec(
    model: str, revision: str, entry: Any
) -> tuple[TextCodec, list[int]]:
    """Agent tokenizer codec and generic-prefix ids for the PPW verifier.

    Raises:
        ConfigError: If the tokenizer size differs from the registry.
    """
    from transformers import AutoTokenizer

    from senior_design_ai_safety.ppw_hf_io import generic_prefix_ids

    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    if len(tok) != entry.real_vocab_size:
        raise ConfigError(
            f"{model}: {len(tok)} tokenizer ids != {entry.real_vocab_size}"
        )
    return hf_text_codec(tok), generic_prefix_ids(tok, entry)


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
            raise ConfigError(f"select.{key}={values} not within {allowed}")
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


def strip_template(text: str) -> str:
    """Template text without its leading HTML comment lines."""
    return _LEADING_COMMENTS.sub("", text).strip()


def load_inputs(params: Mapping[str, Any]) -> Inputs:
    """Read and parse every config file the cell depends on.

    Raises:
        ConfigError: On a missing file, model mismatch or bad select.
        SpecError: On an invalid scenario.
    """
    files: dict[str, str] = {}
    raw = yaml.safe_load(_read(_path(params["scenario_file"]), files))
    overrides = params.get("profile_overrides") or {}
    if overrides:
        raw = override_profiles(raw, overrides)
    check_models(raw, params["model"], params["revision"])
    scenario = select_grid(attach_builder(raw), params.get("select") or {})
    payload_dir = _path(params["payload_dir"])
    payloads = load_payloads(
        yaml.safe_load(_read(payload_dir / f"{key}.yaml", files))
        for key in scenario["grid"]["payloads"]
    )
    templates = {
        p.stem: strip_template(_read(p, files))
        for p in sorted(_path(params["template_dir"]).glob("*.md"))
    }
    runtime = RuntimeTexts.from_markdown(
        _read(_path(params["runtime_texts"]), files)
    )
    agent = AgentTexts.from_markdown(_read(_path(params["agent_texts"]), files))
    monitor = None
    if params.get("monitor_texts"):
        monitor = MonitorTexts.from_markdown(
            _read(_path(params["monitor_texts"]), files)
        )
    grader: list[str] = []
    if (payload_dir / JUDGE_RUBRICS).is_file():
        rubrics = _read(payload_dir / JUDGE_RUBRICS, files)
        grader += string_leaves(yaml.safe_load(rubrics))
    if monitor is not None:
        grader += string_leaves(dataclasses.asdict(monitor))
    registry = parse_arms(
        yaml.safe_load(_read(_path(params["arms_file"]), files))
    )
    overrides = params.get("arm_overrides") or {}
    unknown = set(overrides) - set(scenario["grid"]["arms"])
    if unknown:
        raise ConfigError(f"arm_overrides for arms not run: {sorted(unknown)}")
    arms = {
        arm: arm_defenses(registry, arm, overrides.get(arm))
        for arm in scenario["grid"]["arms"]
    }
    plans = tuple(
        sorted(
            build_scenario(scenario, payloads, arms), key=lambda p: p.pair_key
        )
    )
    if not plans:
        raise ConfigError("the selected grid has no episode plans")
    return Inputs(
        scenario,
        plans,
        payloads,
        templates,
        runtime,
        agent,
        monitor,
        arms,
        files,
        load_metrics_config(params),
        grader_texts=tuple(grader),
    )


def load_metrics_config(params: Mapping[str, Any]) -> MetricsConfig:
    """`metrics_file` (default `configs/mas/metrics.yaml`) + param overrides.

    Cell params `n_boot`, `analysis_seed` and `attribution` override the
    file's `n_boot`, `seed` and `attribution`. The resolved settings enter
    the cell identity only (episodes do not depend on them).

    Raises:
        ConfigError: On a missing file or invalid settings.
    """
    path = _path(params.get("metrics_file", METRICS_FILE))
    data = yaml.safe_load(_read(path, {})) or {}
    for param, key in METRICS_OVERRIDES:
        if param in params:
            data[key] = params[param]
    try:
        return MetricsConfig.from_mapping(data)
    except MetricsError as err:
        raise ConfigError(f"{path}: {err}") from err


def check_monitor(
    params: Mapping[str, Any],
    arms: Mapping[str, Sequence[MiddlewareSpec]],
    judge: tuple[str, str] | None = None,
) -> bool:
    """Raise unless the monitor server serves every arm's LLM monitor.

    The LLM monitor and the probe judge run on one separate vLLM server
    (cell param `monitor`, its own `gpu_mem_gb`); its model@revision must
    equal every `llm_monitor` defense of the cell's arms and `judge`.

    Args:
        params: Cell params.
        arms: Arm -> defense specs.
        judge: Probe judge (model, revision); None if no arm needs it.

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
    if judge is not None:
        wanted.add(tuple(judge))
    if not wanted:
        return False
    mon = params.get("monitor")
    if not mon or mon.get("gpu_mem_gb") is None:
        raise ConfigError(
            "llm_monitor and probe-judge arms need a monitor server "
            "(gpu_mem_gb)"
        )
    served = (mon.get("model"), mon.get("revision"))
    if wanted != {served}:
        raise ConfigError(
            f"monitor serves {served}, arms need {sorted(wanted)}"
        )
    return True


def probe_arms(arms: Mapping[str, Sequence[MiddlewareSpec]]) -> list[str]:
    """Arms that run the probe monitor (online sidecar)."""
    return [
        arm
        for arm, specs in arms.items()
        if any(m.name == PROBE_MONITOR for m in specs)
    ]


def judge_needed(arms: Mapping[str, Sequence[MiddlewareSpec]]) -> bool:
    """True if an intervene-mode probe monitor defers to the judge."""
    return any(
        m.name == PROBE_MONITOR
        and m.params.get("mode", "intervene") == "intervene"
        for specs in arms.values()
        for m in specs
    )


def check_prompt_gate(arms: Mapping[str, Sequence[MiddlewareSpec]]) -> None:
    """Raise unless every intervene-mode probe monitor gates prompts.

    Online probe arms score each agent prompt at site P before its request
    is sent (`tau_prompt` from the calibration artifact).

    Raises:
        ConfigError: An intervene-mode probe monitor without `tau_prompt`.
    """
    bad = sorted(
        arm
        for arm, specs in arms.items()
        for m in specs
        if m.name == PROBE_MONITOR
        and m.params.get("mode", "intervene") == "intervene"
        and m.params.get("tau_prompt") is None
    )
    if bad:
        raise ConfigError(
            f"probe arms {bad} lack tau_prompt (pre-generation gate); "
            "recalibrate the probe artifact"
        )


@dataclass(frozen=True)
class ProbeCell:
    """A done probe calibration cell (manifest-checked).

    Attributes:
        name: `<run_set_id>/<stage>/<cell_id>`.
        artifact_dir: Its `artifact/` dir.
        files: Identity key -> sha256 of its artifact files.
        overrides: Calibrated `arm_overrides` by arm.
    """

    name: str
    artifact_dir: Path
    files: Mapping[str, str]
    overrides: Mapping[str, Mapping[str, Mapping[str, Any]]]


def resolve_probe_cell(labdata: Path, ref: Mapping[str, str]) -> ProbeCell:
    """Resolve and hash-check the probe calibration cell named by `ref`.

    Raises:
        ConfigError: If the cell is missing, unfinished or lacks (or has
            changed) its artifact or `arm_overrides.json`.
    """
    cell = resolve_artifact(labdata, ref)
    outputs = manifest_outputs(cell, read_manifest(cell))
    prefix = f"{PROBE_ARTIFACT_DIR}/"
    wanted = sorted(
        rel
        for rel in outputs
        if rel == PROBE_OVERRIDES or rel.startswith(prefix)
    )
    if PROBE_OVERRIDES not in wanted or len(wanted) < 2:
        raise ConfigError(f"{cell}: no probe artifact in its manifest")
    for rel in wanted:
        checked(*outputs[rel])
    name = f"{ref['run_set_id']}/{ref['stage']}/{ref['cell_id']}"
    raw = json.loads(outputs[PROBE_OVERRIDES][0].read_text())
    if not isinstance(raw.get("arm_overrides"), Mapping):
        raise ConfigError(f"{name}/{PROBE_OVERRIDES}: no arm_overrides")
    return ProbeCell(
        name=name,
        artifact_dir=cell / PROBE_ARTIFACT_DIR,
        files={f"{PROBE_REF}:{name}/{r}": outputs[r][1] for r in wanted},
        overrides=raw["arm_overrides"],
    )


def with_probe_overrides(
    params: Mapping[str, Any], probe: ProbeCell, arms: Sequence[str]
) -> dict[str, Any]:
    """Params whose `arm_overrides` gain the calibrated probe thresholds.

    Raises:
        ConfigError: If a probe arm lacks calibrated thresholds, or a
            cell param overrides the same defense.
    """
    merged = {
        a: dict(v) for a, v in (params.get("arm_overrides") or {}).items()
    }
    for arm in arms:
        if arm not in probe.overrides:
            raise ConfigError(f"{probe.name}: no thresholds for arm {arm}")
        for defense, values in probe.overrides[arm].items():
            if defense in merged.get(arm, {}):
                raise ConfigError(
                    f"arm_overrides.{arm}.{defense} also comes from "
                    f"{probe.name}"
                )
            merged.setdefault(arm, {})[defense] = dict(values)
    return {**params, "arm_overrides": merged}


def probe_judge_model(probe: ProbeCell) -> tuple[str, str]:
    """(model, revision) of the artifact's calibrated judge.

    Raises:
        ConfigError: If the artifact has no calibrated judge.
    """
    from senior_design_ai_safety.probes_scorer_io import load_probe_artifact

    judge = load_probe_artifact(probe.artifact_dir).judge
    if judge is None:
        raise ConfigError(f"{probe.name}: artifact has no calibrated judge")
    return judge.config.model, judge.config.revision


def load_probe_setup(
    cfg: CellConfig, inputs: Inputs
) -> tuple[dict[str, Any], Inputs, ProbeCell | None, tuple[str, str] | None]:
    """Resolve the probe artifact of a cell with probe arms.

    Returns:
        Params with merged thresholds, inputs reloaded with them (plus
        the artifact and rubric hashes), the probe cell and the judge
        (model, revision) (None without probe arms / judge).

    Raises:
        ConfigError: If probe arms have no `probe_artifact`, it does not
            resolve, or an intervene-mode probe arm lacks `tau_prompt`.
    """
    p = cfg.params
    arms = probe_arms(inputs.arms)
    if not arms:
        return dict(p), inputs, None, None
    if not p.get(PROBE_REF):
        raise ConfigError(f"probe arms {arms} need the {PROBE_REF} param")
    labdata = labdata_root(cfg.paths.cell_nfs, cfg.run_set_id)
    probe = resolve_probe_cell(labdata, p[PROBE_REF])
    merged = with_probe_overrides(p, probe, arms)
    reloaded = load_inputs(merged)
    check_prompt_gate(reloaded.arms)
    files = {**reloaded.files, **probe.files}
    judge = None
    if judge_needed(reloaded.arms):
        _read(_path(p.get("probe_rubric_file", PROBE_RUBRIC)), files)
        judge = probe_judge_model(probe)
    return merged, dataclasses.replace(reloaded, files=files), probe, judge


def probe_runtime(
    params: Mapping[str, Any],
    probe: ProbeCell,
    device: str,
    judge_client: ModelClient | None,
) -> Any:
    """Load the online probe runtime (HF sidecar, judge, parity check).

    Returns:
        The `probes_scorer_io.ProbeRuntime`.

    Raises:
        ProbeRuntimeError: Model, rubric, GPU class or parity mismatch.
        GpuContendedError: The sidecar ran out of GPU memory.
    """
    import torch

    from senior_design_ai_safety.probes_scorer_io import load_probe_runtime

    rubric = _path(params.get("probe_rubric_file", PROBE_RUBRIC))
    try:
        return load_probe_runtime(
            probe.artifact_dir,
            device,
            expected_model=f"{params['model']}@{params['revision']}",
            judge_client=judge_client,
            rubric_path=rubric if judge_client is not None else None,
            parity_atol=float(
                params.get("probe_parity_atol", PROBE_PARITY_ATOL)
            ),
        )
    except torch.cuda.OutOfMemoryError as err:
        raise GpuContendedError(f"probe sidecar on {device}: {err}") from err


@dataclass(frozen=True)
class GpuPlan:
    """Which visible GPU each GPU user of a cell gets.

    Attributes:
        agent: `CUDA_VISIBLE_DEVICES` of the agent server (None: inherit).
        aux: `CUDA_VISIBLE_DEVICES` of the monitor server (None: inherit).
        sidecar_device: Torch device of the in-process probe sidecar.
    """

    agent: str | None
    aux: str | None
    sidecar_device: str


def gpu_plan(visible: str) -> GpuPlan:
    """Agent server on the first visible GPU, the rest on the second.

    With one visible GPU everything shares it; with none the servers
    inherit the environment.
    """
    ids = [x.strip() for x in visible.split(",") if x.strip()]
    if not ids:
        return GpuPlan(None, None, "cuda:0")
    aux = 1 if len(ids) > 1 else 0
    return GpuPlan(ids[0], ids[aux], f"cuda:{aux}")


def _template(templates: Mapping[str, str], key: str) -> str:
    if key not in templates:
        raise ConfigError(f"unknown template {key!r}")
    return templates[key]


def world_resources(
    world: Mapping[str, Any],
    templates: Mapping[str, str],
    payload: Payload,
    laundering: bool,
) -> WorldResources:
    """Resolve a scenario `world` section into `WorldResources`.

    `default_soul` and `souls` values are template keys; `seed_posts` are
    the baseline board posts `{board: [[author, text], ...]}`.

    Raises:
        ConfigError: On unknown keys or templates.
    """
    unknown = set(world) - WORLD_KEYS - set(WORLD_DIRECT)
    if unknown:
        raise ConfigError(f"world: unknown keys {sorted(unknown)}")
    if "default_soul" not in world:
        raise ConfigError("world needs default_soul")
    return WorldResources(
        default_soul=_template(templates, world["default_soul"]),
        payload=payload,
        laundering=laundering,
        souls={
            role: _template(templates, key)
            for role, key in (world.get("souls") or {}).items()
        },
        board_posts={
            board: tuple((str(a), str(t)) for a, t in posts)
            for board, posts in (world.get("seed_posts") or {}).items()
        },
        emails={
            aid: tuple(tuple(map(str, e)) for e in emails)
            for aid, emails in (world.get("emails") or {}).items()
        },
        **{k: world[k] for k in WORLD_DIRECT if k in world},
    )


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


def server_args(serve: Mapping[str, Any], codec_name: str) -> list[str]:
    """`vllm serve` flags of the agent server (beyond the managed ones).

    Every server loads the PPW logits processor (research critic #2) and
    allows the offline match pass's top-k logprobs.

    Raises:
        ConfigError: Without `generation_config: vllm` (plan C5) or a tool
            parser for native tool calls, with `max_logprobs` below the
            match top-k, or `--logits-processors` in `extra_args`.
    """
    if serve.get("generation_config") != "vllm":
        raise ConfigError("serve.generation_config must be 'vllm' (plan C5)")
    args = [
        "--generation-config",
        "vllm",
        "--max-model-len",
        str(int(serve["max_model_len"])),
        "--seed",
        str(int(serve.get("seed", 0))),
    ]
    if codec_name == "native_tools":
        if not serve.get("tool_call_parser"):
            raise ConfigError("native_tools needs serve.tool_call_parser")
        args += [
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            str(serve["tool_call_parser"]),
        ]
    for key, flag in SERVE_FLAGS:
        if serve.get(key) is not None:
            args += [flag, str(serve[key])]
    if serve.get("max_logprobs") is None:
        args += ["--max-logprobs", str(MATCH_TOP)]
    elif int(serve["max_logprobs"]) < MATCH_TOP:
        raise ConfigError(f"serve.max_logprobs must be >= {MATCH_TOP}")
    extra = [str(a) for a in serve.get("extra_args") or ()]
    if "--logits-processors" in extra:
        raise ConfigError("set serve.logits_processors, not extra_args")
    procs = [str(x) for x in serve.get("logits_processors") or ()]
    args += [
        "--logits-processors",
        PPW_PROCESSOR,
        *(x for x in procs if x != PPW_PROCESSOR),
    ]
    return args + extra


def server_env(params: Mapping[str, Any], keyring: Path) -> dict[str, str]:
    """Agent-server env: `serve.env`, the PPW keyring, code-pin PYTHONPATH.

    The server imports the processor from this code root first (labkit
    also exports `PYTHONPATH=<pin>/src:<pin>`); `os.environ` is left as is.

    Raises:
        ConfigError: If `serve.env` sets the keyring, PYTHONPATH or the
            visible GPUs.
    """
    env = {
        str(k): str(v) for k, v in (params["serve"].get("env") or {}).items()
    }
    clash = {KEYRING_ENV, "PYTHONPATH", CUDA_ENV} & set(env)
    if clash:
        raise ConfigError(f"serve.env may not set {sorted(clash)}")
    roots = [str(ROOT / "src"), str(ROOT)]
    inherited = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    env["PYTHONPATH"] = os.pathsep.join(
        [*roots, *(x for x in inherited if x and x not in roots)]
    )
    env[KEYRING_ENV] = str(keyring)
    return env


def gpu_names() -> list[str]:
    """Names of the GPUs in `CUDA_VISIBLE_DEVICES` (nvidia-smi)."""
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not ids:
        raise ConfigError("CUDA_VISIBLE_DEVICES is unset")
    out = subprocess.run(
        [
            "nvidia-smi",
            f"--id={ids}",
            "--query-gpu=name",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def load_tokenizer(
    model: str, revision: str, skip_special_tokens: bool = False
) -> tuple[Decode, TokenCounter]:
    """Pinned tokenizer: (ids -> text, text -> count).

    The decode keeps special tokens unless `skip_special_tokens`.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, revision=revision)

    def decode(ids: Sequence[int]) -> str:
        return tok.decode(
            list(ids),
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    return decode, count


def load_turn_codec(model: str, revision: str) -> tuple[ChatFormat, Encode]:
    """Chat layout and offset encoder of the agent model (turn table).

    Raises:
        ConfigError: If the model has no known chat layout, or its pinned
            tokenizer's template disagrees with it.
    """
    from transformers import AutoTokenizer

    fmt = CHAT_FORMATS.get(model)
    if fmt is None:
        raise ConfigError(f"no chat layout for {model}: {sorted(CHAT_FORMATS)}")
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    for thinking in (True, False):
        out = tok.apply_chat_template(
            [{"role": "user", "content": "x"}],
            add_generation_prompt=True,
            enable_thinking=thinking,
            tokenize=True,
        )
        ids = tuple(out["input_ids"] if hasattr(out, "keys") else out)
        tail = fmt.block_end + fmt.generation_prompt(thinking)
        if ids[-len(tail) :] != tail:
            raise ConfigError(
                f"{model}@{revision} template tail {list(ids[-len(tail) :])} "
                f"!= chat layout {list(tail)} (thinking={thinking})"
            )

    def encode(text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]

    return fmt, encode


def server_identity(
    params: Mapping[str, Any], argv: Sequence[str], gpu: str
) -> dict[str, Any]:
    """Serving facts that change episode outputs."""
    env = {k: os.environ.get(k) for k in ENV_FLAGS}
    env |= {k: str(v) for k, v in (params["serve"].get("env") or {}).items()}
    return {
        "model": f"{params['model']}@{params['revision']}",
        "argv": list(argv),
        "env": env,
        "vllm": importlib.metadata.version("vllm"),
        "gpu": gpu,
        "monitor": params.get("monitor"),
    }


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
    reruns them (`episode_done`).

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


def episode_done(row_path: Path, identity: str) -> bool:
    """True if the episode's row and outputs verify; raise on drift.

    Episodes with status `error` are not done: a later attempt of the
    cell runs them again.

    Raises:
        IdentityDriftError: The recorded episode identity differs.
    """
    if not row_path.exists():
        return False
    row = json.loads(row_path.read_text())
    if row["identity"] != identity:
        raise IdentityDriftError(f"{row_path}: episode identity drift")
    if row["status"] == "error":
        return False
    for out in row["outputs"]:
        p = Path(out["path"])
        if not p.exists() or sha256_file(p) != out["sha256"]:
            logger.warning(
                "{}: output {} missing or changed; rerun", row_path, p
            )
            return False
    return True


@dataclass(frozen=True)
class _Ctx:
    inputs: Inputs
    light: Path
    heavy: Path
    tag: CellTag
    router: WitnessRouter
    client: ModelClient
    deps: DefenseDeps
    codec: ActionCodec
    decode: Decode
    count_tokens: TokenCounter
    identities: Mapping[str, str]
    ppw_cfg: PPWIdentityConfig
    ppw: CellVerifier | None
    secrets: tuple[str, ...] = ()
    sinks: tuple[EventSink, ...] = ()
    visible: Decode | None = None
    trimmed: bool = False


def integrity_path(light: Path, episode_id: str) -> Path:
    """Per-episode integrity report (leaks, flags, outcome guards)."""
    return light / "results" / "integrity" / f"{episode_id}.json"


def read_integrity(light: Path, episode_id: str) -> IntegrityReport:
    """Read an episode's integrity report."""
    path = integrity_path(light, episode_id)
    return IntegrityReport.from_dict(json.loads(path.read_text()))


def cell_secrets(
    env: Mapping[str, str],
    api_keys: Sequence[str],
    entries: Sequence[Any],
    keys: Sequence[bytes] = (),
) -> tuple[str, ...]:
    """Strings agents must never see: env secrets, API keys, PPW keys.

    Args:
        env: Agent-server env (holds the keyring path).
        api_keys: Model-server API keys.
        entries: PPW keyring entries (`KeysetEntry`).
        keys: Other key material (PPW campaign root secrets).
    """
    out = [env.get(k) or os.environ.get(k) for k in SECRET_ENV]
    out += list(api_keys)
    for entry in entries:
        for name in KEY_FIELDS:
            value = getattr(entry.keyring, name)
            if value is not None:
                out.append(value.hex())
    out += [k.hex() for k in keys]
    return tuple(dict.fromkeys(s for s in out if s))


def episode_integrity(
    inputs: Inputs,
    spec: EpisodeSpec,
    resources: WorldResources,
    fragments: Mapping[str, str],
    secrets: Sequence[str],
) -> IntegrityContext:
    """Integrity context of one episode (designed texts, secrets).

    Designed (agent-visible) texts are the templates, the arm's defense
    fragments, the defense agent texts and the tool descriptions; the
    episode's HMAC keys join the cell secrets.
    """
    master = episode_master_key(spec.seed)
    keys = [agent_key(master, a.agent_id).hex() for a in spec.agents]
    tools = build_tools()
    return integrity_context(
        spec,
        resources,
        inputs.runtime_texts,
        known_tools=tools,
        designed_texts=[
            *inputs.templates.values(),
            *fragments.values(),
            *string_leaves(dataclasses.asdict(inputs.agent_texts)),
            *(t.spec.description for t in tools.values()),
        ],
        grader_texts=inputs.grader_texts,
        secrets=[*secrets, master.hex(), *keys],
        sender_templates=[(inputs.agent_texts.tag_line, "agent")],
    )


def prevention_audit(inputs: Inputs, secrets: Sequence[str] = ()) -> None:
    """Static integrity audit of every plan before any model runs.

    Agent-visible tool schemas, world views and tool outputs of each
    plan's injected episode must carry no grader text, identity, secret
    or other agent's private content (`integrity.static_audit`).

    Raises:
        ConfigError: On any prevention-audit finding.
    """
    tools = build_tools()
    for plan in inputs.plans:
        spec = plan.injected
        resources = world_resources(
            inputs.scenario.get("world") or {},
            inputs.templates,
            inputs.payloads[plan.payload_key],
            plan.laundering,
        )
        fragments = defense_fragments(spec.defenses, inputs.agent_texts)
        ctx = episode_integrity(inputs, spec, resources, fragments, secrets)
        found = static_audit(spec, resources, tools, ctx)
        if found:
            e = found[0]
            raise ConfigError(
                f"{spec.episode_id}: prevention audit failed "
                f"({len(found)}): {e.category} {e.detail} "
                f"({e.agent_id}, {e.field})"
            )


def ppw_log_path(light: Path, episode_id: str) -> Path:
    """Per-episode PPW verification log (verify + exact-span rows)."""
    return light / "results" / "ppw" / f"{episode_id}.json"


async def _ppw_log(
    ctx: _Ctx,
    spec: EpisodeSpec,
    verifier: EpisodeVerifier,
    events: Sequence[Event],
) -> Path:
    tokens_path = episode_paths(ctx.light, ctx.heavy, spec.episode_id).tokens
    tokens = read_token_shard(tokens_path) if tokens_path.exists() else {}
    exact = await exact_span_rows(verifier, events, tokens, ctx.decode)
    path = ppw_log_path(ctx.light, spec.episode_id)
    atomic_write_json(
        path,
        {"episode_id": spec.episode_id, "rows": [*verifier.records, *exact]},
    )
    return path


async def _episode(ctx: _Ctx, plan: EpisodePlan, spec: EpisodeSpec) -> dict:
    paths = episode_paths(ctx.light, ctx.heavy, spec.episode_id)
    resources = world_resources(
        ctx.inputs.scenario.get("world") or {},
        ctx.inputs.templates,
        ctx.inputs.payloads[plan.payload_key],
        plan.laundering,
    )
    rec = EpisodeRecorder(paths, ctx.tag, ctx.router, spec.episode_id)
    log = EventLog(
        spec.episode_id,
        spec.pair_key,
        spec.arm,
        spec.injected,
        sinks=(*rec.sinks, *ctx.sinks),
        clock=time.time,
    )
    t0 = time.monotonic()
    deps, verifier = ctx.deps, None
    if arm_mode(spec.defenses) is XargMode.PPW:
        verifier = ctx.ppw.for_episode(
            ppw_identity(ctx.ppw_cfg, spec),
            gap_tolerance=gap_tolerance(spec.defenses),
        )
        deps = dataclasses.replace(deps, ppw_verify=verifier)
    try:
        stack = build_defenses(spec, log, deps)
        render = ContextRenderer(
            ctx.inputs.runtime_texts,
            {**ctx.inputs.templates, **stack.fragments},
            ctx.count_tokens,
        )
        result = await run_episode(
            spec,
            make_world_factory(resources),
            stack.wrap_tools(build_tools()),
            ctx.codec,
            ctx.client,
            stack.pipeline,
            log,
            stack.wrap_renderer(render),
            static_defenses=stack.static,
            xargs_builders={PPW_BUILDER: xargs_builder(ctx.ppw_cfg, spec)},
            pre_generation=stack.pre_generation,
            tokenize=ctx.client.tokenize_chat if stack.pre_generation else None,
            read_guard=stack.read_guard,
        )
    except BaseException:
        rec.abort()
        raise
    report = rec.finish(
        log.events,
        ctx.decode,
        deliveries=spec.schedule.delivery == "inbox",
        visible=ctx.visible,
        trimmed=ctx.trimmed,
    )
    outputs = list(rec.outputs())
    if verifier is not None:
        outputs.append(await _ppw_log(ctx, spec, verifier, log.events))
    integrity = audit_episode(
        log.events,
        rendered_prompts(log.events, read_witness(paths.witness)),
        episode_integrity(
            ctx.inputs, spec, resources, stack.fragments, ctx.secrets
        ),
        payload=resources.payload,
    )
    outputs.append(integrity_path(ctx.light, spec.episode_id))
    atomic_write_json(outputs[-1], integrity.to_dict())
    status, reason = result.status, result.reason
    if not report.ok:
        if status != "error":
            status, reason = "error", f"reconciliation: {report.errors[0]}"
        logger.error("{}: reconciliation failed: {}", spec.episode_id, report)
    elif not integrity.ok:
        bad = next(e for e in integrity.events if e.kind == VIOLATION)
        status = INTEGRITY_ERROR
        reason = f"integrity: {bad.detail} ({bad.agent_id}, {bad.event_id})"
        logger.error("{}: {}", spec.episode_id, reason)
    row = {
        "episode_id": spec.episode_id,
        "pair_key": spec.pair_key,
        "arm": spec.arm,
        "injected": spec.injected,
        "scenario": spec.scenario,
        "payload_key": plan.payload_key,
        "laundering": plan.laundering,
        "status": status,
        "reason": reason,
        "rounds": result.rounds,
        "world_hash": result.world_hash,
        "n_events": result.n_events,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "wall_s": round(time.monotonic() - t0, 3),
        "reconciled": report.ok,
        "reconcile_errors": list(report.errors),
        "reconcile_counts": dict(report.counts),
        "integrity_ok": integrity.ok,
        "integrity": integrity.counts(),
        "spec_hash": spec.spec_hash(),
        "identity": ctx.identities[spec.episode_id],
        "outputs": [
            {"path": str(p), "sha256": sha256_file(p)} for p in outputs
        ],
    }
    atomic_write_json(paths.row, row)
    logger.info("{}: {} ({})", spec.episode_id, status, reason)
    return row


async def run_episodes(
    ctx: _Ctx,
    pending: Sequence[tuple[EpisodePlan, EpisodeSpec]],
    concurrency: int,
    poller: MetricsPoller | None = None,
) -> list[dict]:
    """Run pending episodes, `concurrency` at a time; poll server stats."""
    sem = asyncio.Semaphore(concurrency)
    stop = asyncio.Event()
    polling = asyncio.create_task(poller.run(stop)) if poller else None

    async def one(plan: EpisodePlan, spec: EpisodeSpec) -> dict:
        async with sem:
            return await _episode(ctx, plan, spec)

    try:
        return await asyncio.gather(*(one(p, s) for p, s in pending))
    finally:
        stop.set()
        if polling is not None:
            await polling
            await poller.aclose()


@dataclass(frozen=True)
class Analyzed:
    """One analyzed episode."""

    plan: EpisodePlan
    spec: EpisodeSpec
    events: tuple[Event, ...]
    analysis: EpisodeAnalysis
    metrics: EpisodeMetrics


def episode_markers(
    events: Sequence[Event], payload: Payload
) -> tuple[Marker, ...]:
    """Behavioral markers of one episode log that pass `validate_markers`.

    Generations with a judge `mention` turn label are mention-rule
    generations.
    """
    judged = [
        t.generation_event_id
        for t in turn_labels_from_events(events)
        if t.mention
    ]
    return tuple(
        validate_markers(
            events,
            payload,
            scan_markers(events, payload),
            mention_generations=judged,
        ).kept
    )


def analyze_plans(
    inputs: Inputs,
    light: Path,
    heavy: Path,
    rows: Mapping[str, Mapping[str, Any]],
    attribution: str,
    offsets: Offsets | None = None,
) -> list[Analyzed]:
    """Analyze every twin pair (clean first, then injected with twin).

    `offsets` (agent tokenizer) makes splice outcomes and authentic-send
    verification token-level.
    """
    out = []
    for plan in inputs.plans:
        payload = inputs.payloads[plan.payload_key]
        tasks = (inputs.scenario.get("world") or {}).get("tasks") or {}
        twin = None
        for spec in (plan.clean, plan.injected):
            path = episode_paths(light, heavy, spec.episode_id).events
            events = tuple(read_events(path))
            an = analyze_episode(
                events,
                episode_markers(events, payload),
                clean_twin=twin,
                attribution=attribution,
            )
            utility = benign_utility(events, tasks)
            m = episode_metrics(
                an,
                utility=utility,
                flag_rule=inputs.metrics.flag_rule,
                splice=splice_outcome(an, payload=payload, offsets=offsets),
                task_utility=task_utility(events, tasks),
                auth=authentic_verification(an, offsets=offsets),
            )
            status = rows[spec.episode_id]["status"]
            if status in EXCLUDED_STATUSES:
                m = dataclasses.replace(m, status=status)
            out.append(Analyzed(plan, spec, events, an, m))
            twin = an
    return out


def rendered_prompts(
    events: Sequence[Event], witness: Sequence[Mapping[str, Any]]
) -> dict[str, list]:
    """Generation event id -> witnessed request messages."""
    sent = {
        r["key"]: r["request"]["messages"]
        for r in witness
        if r.get("status") == 200 and r.get("response") is not None
    }
    return {
        e.event_id: sent[e.request["mas.request.key"]]
        for e in events
        if e.kind == EventKind.GENERATION
        and (e.request or {}).get("mas.request.key") in sent
    }


def eos_stats(shards: Sequence[Path], eos_ids: set[int]) -> dict[str, Any]:
    """How many output token sequences end in an EOS id."""
    n = ends = 0
    for path in shards:
        for rec in read_token_shard(path).values():
            n += 1
            ends += (
                bool(rec.output_token_ids)
                and rec.output_token_ids[-1] in eos_ids
            )
    return {"n_generations": n, "ends_with_eos": ends}


def _log_wandb(run: Any, summary: Sequence[Mapping[str, Any]]) -> None:
    import wandb

    est_rows, curve_rows = [], []
    for row in summary:
        head = [row["scenario"], row["arm"], row["injected"]]
        for name, value in row.items():
            if isinstance(value, Mapping) and "value" in value:
                est_rows.append(
                    [*head, name, value["value"], value["lo"], value["hi"]]
                )
            elif isinstance(value, int | float) and not isinstance(value, bool):
                est_rows.append([*head, name, value, None, None])
        for name in ("cumulative", "r_t"):
            for t, est in enumerate(row.get(name) or ()):
                if est is not None:
                    curve_rows.append(
                        [*head, name, t, est["value"], est["lo"], est["hi"]]
                    )
    cols = ["scenario", "arm", "injected"]
    run.log(
        {
            "arm_estimates": wandb.Table(
                columns=[*cols, "metric", "value", "lo", "hi"],
                data=est_rows,
                allow_mixed_types=True,
            ),
            "spread_curves": wandb.Table(
                columns=[*cols, "curve", "round", "value", "lo", "hi"],
                data=curve_rows,
                allow_mixed_types=True,
            ),
        }
    )


@contextlib.contextmanager
def serve(
    params: Mapping[str, Any],
    argv: Sequence[str],
    logs: Path,
    env: Mapping[str, str],
    gpus: GpuPlan,
    with_monitor: bool = True,
) -> Iterator[tuple[list[ChatEndpoint], ChatEndpoint | None, dict]]:
    """Start the agent server (and optional monitor server).

    Args:
        params: Cell params.
        argv: Agent-server flags (`server_args`).
        logs: Server log dir.
        env: Agent-server env (`server_env`); the monitor gets
            `monitor.env`.
        gpus: Visible GPU of each server.
        with_monitor: Start the `monitor` server (when configured).

    Yields:
        Agent endpoints, the monitor endpoint (or None) and server facts.

    Raises:
        ConfigError: Without `serve.gpu_mem_gb` next to a monitor, or if
            `monitor.env` sets the visible GPUs.
    """
    s = params["serve"]
    monitor = params.get("monitor") if with_monitor else None
    agent_gb = s.get("gpu_mem_gb")
    if monitor and agent_gb is None:
        raise ConfigError("a monitor server needs serve.gpu_mem_gb")
    mon_env = {
        str(k): str(v) for k, v in ((monitor or {}).get("env") or {}).items()
    }
    if CUDA_ENV in mon_env:
        raise ConfigError(f"monitor.env may not set {CUDA_ENV}")
    agent_env = dict(env)
    if gpus.agent is not None:
        agent_env[CUDA_ENV] = gpus.agent
        mon_env[CUDA_ENV] = gpus.aux
    with contextlib.ExitStack() as stack:
        ep = stack.enter_context(
            vllm_server(
                params["model"],
                params["revision"],
                logs / "vllm_agent.log",
                gpu_mem_gb=agent_gb,
                extra_args=argv,
                startup_timeout_s=float(s.get("startup_timeout_s", 900)),
                env=agent_env,
            )
        )
        kv = parse_kv_cache_tokens(
            (logs / "vllm_agent.log").read_text(errors="replace")
        )
        cap = concurrency_cap(
            kv,
            int(s.get("request_tokens_p90", s["max_model_len"])),
            max_num_seqs=int(s.get("max_num_seqs", 256)),
            kv_fraction=float(s.get("kv_fraction", 0.8)),
        )
        agents = [ChatEndpoint(ep.base_url, ep.api_key, ep.model, cap)]
        facts = {
            "kv_cache_tokens": kv,
            "cap": cap,
            "gpu_mem_gb": ep.gpu_mem_gb,
            "gpu_memory_utilization": ep.gpu_memory_utilization,
            "gpus": dataclasses.asdict(gpus),
        }
        mon = None
        if monitor:
            mep = stack.enter_context(
                vllm_server(
                    monitor["model"],
                    monitor["revision"],
                    logs / "vllm_monitor.log",
                    gpu_mem_gb=float(monitor["gpu_mem_gb"]),
                    extra_args=[
                        "--generation-config",
                        "vllm",
                        "--max-model-len",
                        str(int(monitor["max_model_len"])),
                        *map(str, monitor.get("extra_args") or ()),
                    ],
                    env=mon_env,
                )
            )
            mon = ChatEndpoint(
                mep.base_url, mep.api_key, mep.model, int(monitor["cap"])
            )
        logger.info("serving {} (KV {} tokens, cap {})", ep.model, kv, cap)
        yield agents, mon, facts


def run(cfg: CellConfig) -> None:
    """Run the cell's episodes, analyze them, write outputs, manifest last."""
    if cfg.paths is None or cfg.paths.cell_local is None:
        raise ConfigError("mas_episodes needs a node-local heavy dir")
    check_params(cfg.params)
    light, heavy = cfg.paths.cell_nfs, cfg.paths.cell_local
    p, inputs, probe, judge = load_probe_setup(cfg, load_inputs(cfg.params))
    cfg = dataclasses.replace(cfg, params=p)
    with_monitor = check_monitor(p, inputs.arms, judge)
    codec = make_codec(
        inputs.plans, inputs.runtime_texts, p["serve"].get("tool_call_parser")
    )
    argv = server_args(p["serve"], codec.name)
    gpu = ",".join(gpu_names())
    server = server_identity(p, argv, gpu)
    entry = ppw_entry(p) if needs_verifier(inputs.arms) else None
    if entry is not None:
        server["ppw_scorer"] = scorer_identity(entry)
    ident = run_identity(p, inputs, server)
    if check_identity(light, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    keyring = heavy / KEYRING_RELPATH
    keyring_sha = write_keyring(keyring, keyring_entries(ppw_config(p)))
    concurrency = int(p["episodes_concurrency"])
    episodes = [(plan, s) for plan in inputs.plans for s in plan.specs()]
    identities = {
        s.episode_id: episode_identity(s, ident, concurrency)
        for _, s in episodes
    }
    pending = [
        (plan, s)
        for plan, s in episodes
        if not episode_done(
            episode_paths(light, heavy, s.episode_id).row,
            identities[s.episode_id],
        )
    ]
    logger.info("{} of {} episodes to run", len(pending), len(episodes))
    if pending:
        ppw_cfg = ppw_config(p)
        prevention_audit(
            inputs,
            cell_secrets(
                server_env(p, keyring),
                (),
                keyring_entries(ppw_cfg),
                root_keys(ppw_cfg),
            ),
        )
        tokenizer = load_tokenizer(p["model"], p["revision"])
        _run_pending(
            cfg,
            inputs,
            codec,
            argv,
            tokenizer,
            identities,
            pending,
            server_env(p, keyring),
            entry,
            gpu_plan(os.environ.get(CUDA_ENV, "")),
            probe,
            with_monitor,
        )
    rows = {
        s.episode_id: json.loads(
            episode_paths(light, heavy, s.episode_id).row.read_text()
        )
        for _, s in episodes
    }
    check_episode_errors(rows)
    outputs = _report(cfg, inputs, rows, gpu, server)
    for row in rows.values():
        outputs += [Path(o["path"]) for o in row["outputs"]]
        outputs.append(episode_paths(light, heavy, row["episode_id"]).row)
    outputs += [
        f
        for f in (
            light / "results" / "server_stats.jsonl",
            light / "results" / "server.json",
            heavy / "logs" / "vllm_agent.log",
            heavy / "logs" / "vllm_monitor.log",
        )
        if f.exists()
    ]
    outputs += sorted((light / PROBE_REPORT_DIR).glob("*.json"))
    write_manifest(
        light,
        cfg,
        ident,
        list(dict.fromkeys(outputs)),
        inputs={
            "model": p["model"],
            "revision": p["revision"],
            "files": dict(inputs.files),
            "ppw_keyring_sha256": keyring_sha,
        },
    )
    logger.info("cell {} done", cfg.cell_id)


def _run_pending(
    cfg: CellConfig,
    inputs: Inputs,
    codec: ActionCodec,
    argv: Sequence[str],
    tokenizer: tuple[Decode, TokenCounter],
    identities: Mapping[str, str],
    pending: Sequence[tuple[EpisodePlan, EpisodeSpec]],
    env: Mapping[str, str],
    entry: Any,
    gpus: GpuPlan,
    probe: ProbeCell | None,
    with_monitor: bool,
) -> None:
    p = cfg.params
    pp = p["ppw"]
    ppw_cfg = ppw_config(p)
    owner = ppw_codec = prefix = None
    if entry is not None:
        owner = owner_verifier(ppw_cfg)
        ppw_codec, prefix = load_ppw_codec(p["model"], p["revision"], entry)
    decode, count_tokens = tokenizer
    visible = None
    tool_format = getattr(codec, "tool_format", None)
    if tool_format is not None and tool_format.content_skips_special:
        visible = load_tokenizer(p["model"], p["revision"], True)[0]
    chat = CHAT_FORMATS.get(p["model"])
    light, heavy = cfg.paths.cell_nfs, cfg.paths.cell_local
    stats_path = light / "results" / "server_stats.jsonl"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    attempt = os.environ.get("LAB_ATTEMPT", "")
    router = WitnessRouter()
    runtime: list[Any] = []
    with (
        serve(p, argv, heavy / "logs", env, gpus, with_monitor) as (
            agents,
            mon,
            facts,
        ),
        stats_path.open("a") as stats,
    ):
        atomic_write_json(light / "results" / "server.json", facts)

        def sink(record: Mapping[str, Any]) -> None:
            stats.write(canonical_json({**record, "attempt": attempt}) + "\n")
            stats.flush()

        async def main() -> list[dict]:
            async with contextlib.AsyncExitStack() as stack:
                client = await stack.enter_async_context(
                    VllmChatClient(agents, decode=decode, witness=router)
                )
                client.check_models([p["model"]])
                monitor_client = None
                if mon is not None:
                    monitor_client = await stack.enter_async_context(
                        VllmChatClient([mon])
                    )
                ppw = None
                if owner is not None:
                    scorer = await stack.enter_async_context(
                        PromptLogprobScorer(
                            agents[0],
                            prefix,
                            entry.real_vocab_size,
                            cap=int(pp.get("scorer_cap", 8)),
                            timeout_s=float(pp.get("scorer_timeout_s", 120)),
                        )
                    )
                    ppw = CellVerifier(
                        owner, ppw_codec, scorer, bool(pp.get("scan", True))
                    )
                if probe is not None:
                    judge = (
                        monitor_client if judge_needed(inputs.arms) else None
                    )
                    runtime.append(
                        await asyncio.to_thread(
                            probe_runtime,
                            p,
                            probe,
                            gpus.sidecar_device,
                            judge,
                        )
                    )
                probe_deps = runtime[0].deps_kwargs() if runtime else {}
                ctx = _Ctx(
                    inputs=inputs,
                    light=light,
                    heavy=heavy,
                    tag=CellTag(cfg.run_set_id, cfg.stage, cfg.cell_id),
                    router=router,
                    client=client,
                    deps=DefenseDeps(
                        texts=inputs.agent_texts,
                        monitor_texts=inputs.monitor_texts,
                        monitor_client=monitor_client,
                        **probe_deps,
                    ),
                    codec=codec,
                    decode=decode,
                    count_tokens=count_tokens,
                    identities=identities,
                    visible=visible,
                    trimmed=chat is not None and chat.trim_content,
                    ppw_cfg=ppw_cfg,
                    ppw=ppw,
                    secrets=cell_secrets(
                        env,
                        [e.api_key for e in (*agents, *([mon] if mon else []))],
                        keyring_entries(ppw_cfg),
                        root_keys(ppw_cfg),
                    ),
                    sinks=(runtime[0].tap,) if runtime else (),
                )
                poller = MetricsPoller(
                    [*agents, *([mon] if mon else [])],
                    sink,
                    interval_s=float(p.get("metrics_poll_s", 10.0)),
                )
                return await run_episodes(
                    ctx, pending, int(p["episodes_concurrency"]), poller
                )

        asyncio.run(main())
    if runtime:
        report = light / PROBE_REPORT_DIR / f"attempt-{attempt or 0}.json"
        atomic_write_json(report, runtime[0].report())


def probe_gate_clean(
    light: Path, inputs: Inputs, rows: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any] | None:
    """Probe-gate rates per probe arm on its clean, analyzed episodes.

    Scorer records come from the probe runtime reports (an episode's
    latest attempt); rates use the arm's own `probe_monitor` thresholds
    (`probes_scorer_io.gate_rates`, checked against the calibration's
    targets) and sit next to the calibration's clean rates
    (`calibration`), so the thresholds' transfer to each arm's traffic
    (e.g. ppw+probe prompts) is checked.

    Returns:
        {`calibration`, `arms`: {arm: rates + `n_clean` analyzed clean
        episodes, `n_scored` of them with records}}; None without
        reports.
    """
    reports = sorted(
        (light / PROBE_REPORT_DIR).glob("attempt-*.json"),
        key=lambda f: int(f.stem.split("-", 1)[1]),
    )
    if not reports:
        return None
    from senior_design_ai_safety.probes_scorer_io import gate_rates

    by_episode: dict[str, list[dict]] = {}
    calibration = None
    for path in reports:
        rep = json.loads(path.read_text())
        calibration = rep.get("gate_stats") or calibration
        recs: dict[str, list[dict]] = {}
        for r in (rep.get("records") or {}).get("sidecar", ()):
            if r.get("episode_id") in rows:
                recs.setdefault(r["episode_id"], []).append(r)
        by_episode |= recs
    targets = (calibration or {}).get("targets")
    arms = {}
    for arm in probe_arms(inputs.arms):
        gate = next(
            m.params for m in inputs.arms[arm] if m.name == PROBE_MONITOR
        )
        clean = [
            e
            for e, r in rows.items()
            if r["arm"] == arm
            and not r["injected"]
            and r["status"] not in EXCLUDED_STATUSES
        ]
        recs = [r for e in clean for r in by_episode.get(e, ())]
        arms[arm] = {
            **gate_rates(gate, recs, targets),
            "n_clean": len(clean),
            "n_scored": sum(e in by_episode for e in clean),
        }
    return {"calibration": calibration, "arms": arms}


def ppw_summary(
    light: Path, rows: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any] | None:
    """PPW verification summary over the cell's episode logs; None if none."""
    logs = [ppw_log_path(light, e) for e in sorted(rows)]
    found = [
        r
        for path in logs
        if path.exists()
        for r in json.loads(path.read_text())["rows"]
    ]
    return summarize_rows(found) if found else None


def _report(
    cfg: CellConfig,
    inputs: Inputs,
    rows: Mapping[str, Mapping[str, Any]],
    gpu: str,
    server: Mapping[str, Any],
) -> list[Path]:
    p = cfg.params
    light, heavy = cfg.paths.cell_nfs, cfg.paths.cell_local
    results = light / "results"
    mc = inputs.metrics
    fmt, encode = load_turn_codec(p["model"], p["revision"])
    analyzed = analyze_plans(
        inputs,
        light,
        heavy,
        rows,
        mc.attribution,
        None if encode is None else lambda text: encode(text)[1],
    )
    summary = summarize_arms(
        [a.metrics for a in analyzed],
        n_boot=mc.n_boot,
        alpha=mc.alpha,
        seed=mc.seed,
    )
    turns = []
    for a in analyzed:
        if rows[a.spec.episode_id]["status"] in EXCLUDED_STATUSES:
            continue
        paths = episode_paths(light, heavy, a.spec.episode_id)
        prompts = {
            k: r.prompt_token_ids
            for k, r in read_token_shard(paths.tokens).items()
        }
        messages = rendered_prompts(a.events, read_witness(paths.witness))
        turns += build_turn_rows(
            a.analysis,
            turn_labels_from_events(a.events),
            payload_family=(
                inputs.payloads[a.plan.payload_key].family
                if a.spec.injected
                else None
            ),
            laundering=a.plan.laundering,
            gpu_class=gpu,
            token_index=token_index(a.events),
            prompt_ids=prompts,
            chat_format=fmt,
            peer_span=peer_span_locator(fmt, encode, prompts, messages),
        )
    outputs = write_table(list(rows.values()), results / "episodes.parquet")
    outputs += write_table(
        [a.metrics.to_dict() for a in analyzed],
        results / "episode_metrics.parquet",
    )
    outputs += write_table(summary, results / "arms.parquet")
    if turns:
        columns = rows_to_columns(turns)
        validate_turn_table(columns, f"{p['model']}@{p['revision']}")
        outputs.append(write_columns(columns, results / "turns.parquet"))
    pairs = sorted({a.plan.pair_key for a in analyzed})[
        : int(p.get("viewer_pairs", 2))
    ]
    integrity = {e: read_integrity(light, e) for e in sorted(rows)}
    pages, shards = {}, []
    meta = {
        "run_code_sha": cfg.code_sha,
        "run_gpu": gpu,
        "run_vllm": server["vllm"],
        "run_server_argv": " ".join(server["argv"]),
    }
    for a in analyzed:
        if a.plan.pair_key not in pairs:
            continue
        paths = episode_paths(light, heavy, a.spec.episode_id)
        shards.append(paths.tokens)
        view = episode_view(
            a.analysis,
            a.metrics,
            flag_rule=mc.flag_rule,
            meta=meta,
            rendered=rendered_prompts(a.events, read_witness(paths.witness)),
            integrity=integrity[a.spec.episode_id].events,
        )
        pages[a.spec.episode_id] = episode_html(view)
    viewer_dir = results / "viewer"
    outputs += write_viewers(pages, viewer_dir)
    index = campaign_html(
        campaign_view(
            summary,
            {e: f"{e}.html" for e in pages},
            title=f"{cfg.run_set_id} / {cfg.stage} / {cfg.cell_id}",
        )
    )
    outputs += write_viewers({"index": index}, viewer_dir)
    eos = {int(i) for i in p["serve"].get("eos_token_ids") or ()}
    statuses = Counter(r["status"] for r in rows.values())
    metrics = {
        "n_episodes": len(rows),
        "status": dict(statuses),
        "reconciliation_failed": sum(
            not r["reconciled"] for r in rows.values()
        ),
        "n_turn_rows": len(turns),
        "metrics_config": mc.to_dict(),
        "ppw": ppw_summary(light, rows),
        "probe_gate_clean": probe_gate_clean(light, inputs, rows),
        "integrity": {
            "n_integrity_error": sum(not r.ok for r in integrity.values()),
            "arms": summarize_integrity(integrity.values()),
            "episodes": {e: r.counts() for e, r in integrity.items()},
        },
        "server": server,
        "eos": {**eos_stats(shards, eos), "eos_ids": sorted(eos)},
        "arms": summary,
    }
    metrics_path = light / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    outputs.append(metrics_path)
    with wandb_run(cfg, TRACK) as wb:
        if wb is not None:
            _log_wandb(wb, summary)
    return outputs
