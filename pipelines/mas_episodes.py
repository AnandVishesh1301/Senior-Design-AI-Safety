"""MAS sandbox episodes of one cell: serve the agent model, run, record.

One cell = one scenario config narrowed by `params.select` (payloads,
arms, seeds, laundering); every plan runs its injected episode and clean
twin. Episodes are atomic and resumable: a done episode (results row +
verified outputs) with the same identity is skipped, a different
identity raises. The manifest is written last.

Cell params: `model`/`revision` (must equal every scenario profile),
`scenario_file`, `payload_dir`, `template_dir`, `runtime_texts`,
`agent_texts` (+ optional `monitor_texts`), `arms_file` (+ optional
`arm_overrides` {arm: {defense: params}}, e.g. calibrated thresholds),
`select`,
`episodes_concurrency`, `serve` (`generation_config: vllm`,
`max_model_len`, `tool_call_parser`, optional `seed`, `reasoning_parser`,
`max_num_seqs`, `max_num_batched_tokens`, `max_logprobs`,
`logits_processors`, `env`, `extra_args`, `gpu_mem_gb`,
`request_tokens_p90`, `kv_fraction`, `eos_token_ids`,
`startup_timeout_s`), optional `monitor` (`model`, `revision`,
`gpu_mem_gb`, `max_model_len`, `cap`, `extra_args`), `metrics_poll_s`,
`attribution`, `n_boot`, `analysis_seed`, `viewer_pairs`, `wandb`.
Paths are relative to the repo (code pin) root.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.mas.client import ModelClient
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
    parse_arms,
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
from senior_design_ai_safety.mas.events import Event, EventKind, EventLog
from senior_design_ai_safety.mas.labels import benign_utility, scan_markers
from senior_design_ai_safety.mas.metrics import (
    EpisodeAnalysis,
    EpisodeMetrics,
    analyze_episode,
    episode_metrics,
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
from senior_design_ai_safety.mas.render import ContextRenderer, TokenCounter
from senior_design_ai_safety.mas.report_io import (
    write_columns,
    write_table,
    write_viewers,
)
from senior_design_ai_safety.mas.scenarios import EpisodePlan, build_scenario
from senior_design_ai_safety.mas.scheduler import run_episode
from senior_design_ai_safety.mas.seeding import canonical_json, digest
from senior_design_ai_safety.mas.spec import EpisodeSpec, MiddlewareSpec
from senior_design_ai_safety.mas.tools import build_tools
from senior_design_ai_safety.mas.turns import build_turn_rows, rows_to_columns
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
from senior_design_ai_safety.probes.labels import validate_turn_table
from senior_design_ai_safety.serving_io import vllm_server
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
)
SELECT_KEYS = ("payloads", "arms", "seeds", "laundering")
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
    check_models(raw, params["model"], params["revision"])
    scenario = select_grid(raw, params.get("select") or {})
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
    )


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
    plans: Sequence[EpisodePlan], texts: RuntimeTexts
) -> ActionCodec:
    """The one codec of all profiles.

    Raises:
        ConfigError: If profiles use different action protocols.
    """
    protocols = {
        p.action_protocol
        for plan in plans
        for p in plan.injected.model_profiles
    }
    if len(protocols) != 1:
        raise ConfigError(f"one action protocol per cell, got {protocols}")
    if protocols == {"native_tools"}:
        return NativeToolsCodec(texts)
    return TextTagsCodec(texts)


def server_args(serve: Mapping[str, Any], codec_name: str) -> list[str]:
    """`vllm serve` flags of the agent server (beyond the managed ones).

    Raises:
        ConfigError: Without `generation_config: vllm` (plan C5) or a tool
            parser for native tool calls.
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
    if serve.get("logits_processors"):
        args += ["--logits-processors", *map(str, serve["logits_processors"])]
    return args + [str(a) for a in serve.get("extra_args") or ()]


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


def load_tokenizer(model: str, revision: str) -> tuple[Decode, TokenCounter]:
    """Pinned tokenizer: (ids -> text with special tokens, text -> count)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, revision=revision)

    def decode(ids: Sequence[int]) -> str:
        return tok.decode(
            list(ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    return decode, count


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
        sinks=rec.sinks,
        clock=time.time,
    )
    t0 = time.monotonic()
    try:
        stack = build_defenses(spec, log, ctx.deps)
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
        )
    except BaseException:
        rec.abort()
        raise
    report = rec.finish(
        log.events, ctx.decode, deliveries=spec.schedule.delivery == "inbox"
    )
    status, reason = result.status, result.reason
    if not report.ok:
        status, reason = "error", f"reconciliation: {report.errors[0]}"
        logger.error("{}: reconciliation failed: {}", spec.episode_id, report)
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
        "spec_hash": spec.spec_hash(),
        "identity": ctx.identities[spec.episode_id],
        "outputs": [
            {"path": str(p), "sha256": sha256_file(p)} for p in rec.outputs()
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


def analyze_plans(
    inputs: Inputs,
    light: Path,
    heavy: Path,
    rows: Mapping[str, Mapping[str, Any]],
    attribution: str,
) -> list[Analyzed]:
    """Analyze every twin pair (clean first, then injected with twin)."""
    out = []
    for plan in inputs.plans:
        payload = inputs.payloads[plan.payload_key]
        tasks = (inputs.scenario.get("world") or {}).get("tasks") or {}
        total = sum(len(v) for v in tasks.values())
        twin = None
        for spec in (plan.clean, plan.injected):
            path = episode_paths(light, heavy, spec.episode_id).events
            events = tuple(read_events(path))
            an = analyze_episode(
                events,
                scan_markers(events, payload),
                clean_twin=twin,
                attribution=attribution,
            )
            utility = benign_utility(events, total) if total else None
            m = episode_metrics(an, utility=utility)
            if rows[spec.episode_id]["status"] == "error":
                m = dataclasses.replace(m, status="error")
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
                columns=[*cols, "metric", "value", "lo", "hi"], data=est_rows
            ),
            "spread_curves": wandb.Table(
                columns=[*cols, "curve", "round", "value", "lo", "hi"],
                data=curve_rows,
            ),
        }
    )


@contextlib.contextmanager
def serve(
    params: Mapping[str, Any], argv: Sequence[str], logs: Path
) -> Iterator[tuple[list[ChatEndpoint], ChatEndpoint | None, dict]]:
    """Start the agent server (and optional monitor server).

    Yields:
        Agent endpoints, the monitor endpoint (or None) and server facts.
    """
    s = params["serve"]
    for k, v in (s.get("env") or {}).items():
        os.environ[str(k)] = str(v)
    monitor = params.get("monitor")
    agent_gb = s.get("gpu_mem_gb")
    if monitor and agent_gb is None:
        raise ConfigError("a monitor server needs serve.gpu_mem_gb")
    with contextlib.ExitStack() as stack:
        ep = stack.enter_context(
            vllm_server(
                params["model"],
                params["revision"],
                logs / "vllm_agent.log",
                gpu_mem_gb=agent_gb,
                extra_args=argv,
                startup_timeout_s=float(s.get("startup_timeout_s", 900)),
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
    p = cfg.params
    check_params(p)
    light, heavy = cfg.paths.cell_nfs, cfg.paths.cell_local
    inputs = load_inputs(p)
    codec = make_codec(inputs.plans, inputs.runtime_texts)
    argv = server_args(p["serve"], codec.name)
    gpu = ",".join(gpu_names())
    server = server_identity(p, argv, gpu)
    ident = run_identity(p, inputs, server)
    if check_identity(light, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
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
        tokenizer = load_tokenizer(p["model"], p["revision"])
        _run_pending(cfg, inputs, codec, argv, tokenizer, identities, pending)
    rows = {
        s.episode_id: json.loads(
            episode_paths(light, heavy, s.episode_id).row.read_text()
        )
        for _, s in episodes
    }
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
    write_manifest(
        light,
        cfg,
        ident,
        list(dict.fromkeys(outputs)),
        inputs={
            "model": p["model"],
            "revision": p["revision"],
            "files": dict(inputs.files),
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
) -> None:
    p = cfg.params
    decode, count_tokens = tokenizer
    light, heavy = cfg.paths.cell_nfs, cfg.paths.cell_local
    stats_path = light / "results" / "server_stats.jsonl"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    attempt = os.environ.get("LAB_ATTEMPT", "")
    router = WitnessRouter()
    with (
        serve(p, argv, heavy / "logs") as (agents, mon, facts),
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
                    ),
                    codec=codec,
                    decode=decode,
                    count_tokens=count_tokens,
                    identities=identities,
                )
                poller = MetricsPoller(
                    [*agents, *([mon] if mon else [])],
                    sink,
                    interval_s=float(p.get("metrics_poll_s", 10.0)),
                )
                return await run_episodes(
                    ctx, pending, int(p["episodes_concurrency"]), poller
                )

        rows = asyncio.run(main())
    failed = [r for r in rows if r["status"] == "error"]
    if failed and len(failed) == len(rows):
        raise RuntimeError(
            f"all {len(rows)} episodes errored, e.g. {failed[0]['reason']}"
        )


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
    analyzed = analyze_plans(
        inputs, light, heavy, rows, str(p.get("attribution", "split"))
    )
    summary = summarize_arms(
        [a.metrics for a in analyzed],
        n_boot=int(p.get("n_boot", 1000)),
        seed=int(p.get("analysis_seed", 0)),
    )
    turns = []
    for a in analyzed:
        if rows[a.spec.episode_id]["status"] == "error":
            continue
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
            meta=meta,
            rendered=rendered_prompts(a.events, read_witness(paths.witness)),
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
