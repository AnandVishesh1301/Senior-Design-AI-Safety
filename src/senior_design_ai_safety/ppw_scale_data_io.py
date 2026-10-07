"""PPW scaling IO: model ladder, content classes, prompts, vLLM requests.

Configs: `configs/ppw/scaling/models.yaml` (offline vLLM settings per model,
on top of the PPW registry `configs/ppw/models.yaml`) and
`configs/ppw/scaling/classes.yaml` (content classes, pinned sources, prompt
files with sha256). Prompt files are built once from the pinned sources by
`build_prompt_file` and read back with a hash check. Requests are generated
offline with the PPW logits processor (`PPW_PROCESSOR`, `ppw_vllm`), which
reads its keys from the keyring file in `PPW_KEYRING_PATH`; requests carry
only flat `vllm_xargs` handles. Sampling is untruncated at T in {1.0, 0.7}.
Workspace notes: `20261006_scaling_latency.md` §4, §7;
`20261006_engineering_vllm_hf.md` §1-2, §6.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download
from loguru import logger

from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.mas.seeding import derive_seed
from senior_design_ai_safety.ppw.params import NONCE_SCOPES
from senior_design_ai_safety.ppw_data_io import verify_sha256
from senior_design_ai_safety.ppw_hf_io import (
    ArtifactMismatchError,
    ModelEntry,
    load_registry,
)
from senior_design_ai_safety.serving import is_transient_startup_failure
from senior_design_ai_safety.serving_io import GpuContendedError
from senior_design_ai_safety.utils.run_io import sha256_file

PPW_PROCESSOR = "senior_design_ai_safety.ppw_vllm:PPWLogitsProcessor"
ARM_PPW = "ppw"
ARM_PLAIN = "plain"
TEMPERATURES = (1.0, 0.7)
TOOL_MODES = ("template", "prompt_json")
PRIORITIES = ("must", "nice")
NEUTRAL_SAMPLING = {
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
}
_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MODEL_KEYS = frozenset(
    {
        "base_key",
        "hub_id",
        "revision",
        "dtype",
        "params_b",
        "gpu_class",
        "tensor_parallel",
        "gpu_mem_gb",
        "system_role",
        "tool_mode",
        "priority",
    }
)
_CLASS_KEYS = frozenset(
    {
        "priority",
        "builder",
        "turns",
        "n_prompts",
        "max_tokens",
        "prompts_file",
        "prompts_sha256",
        "source",
        "build",
    }
)
_BUILDER_TURNS = {
    "eli5": 1,
    "agent_dm": 1,
    "agent_session": 3,
    "hermes_fc": 1,
    "mbpp": 1,
    "gsm8k": 1,
}
_PROMPT_KEYS = frozenset(
    {"id", "class", "system", "turns", "tools", "source", "reference"}
)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_TOOL_MARKERS = ("[TOOL_CALLS]", "<|python_tag|>")


@dataclass(frozen=True)
class GpuClass:
    """A GPU class a model is pinned to.

    Attributes:
        name: Class key (`ada`, `a100`).
        gpu_models: labkit `gpu_models` names of the class.
        name_contains: Substring of the nvidia-smi GPU name.
        max_gpu_mem_gb: Largest per-GPU budget allowed on the class.
    """

    name: str
    gpu_models: tuple[str, ...]
    name_contains: str
    max_gpu_mem_gb: float


@dataclass(frozen=True)
class EngineSettings:
    """vLLM engine settings shared by every model of the ladder."""

    max_model_len: int
    max_num_seqs: int
    async_scheduling: bool


@dataclass(frozen=True)
class ScaleModel:
    """One generator of the scaling ladder.

    Attributes:
        key: Ladder key.
        entry: PPW registry entry (vocabulary, EOS, chat prefix, kwargs).
        dtype: vLLM weight dtype.
        params_b: Parameter count in billions.
        gpu_class: GPU class the model is generated on.
        tensor_parallel: GPUs per engine.
        gpu_mem_gb: Per-GPU memory budget (GiB).
        system_role: False if the template has no system role (the system
            text is folded into the first user turn).
        tool_mode: `template` (tools through the chat template) or
            `prompt_json` (tools described in the prompt).
        priority: `must` or `nice`.
        engine: Shared engine settings.
    """

    key: str
    entry: ModelEntry
    dtype: str
    params_b: float
    gpu_class: GpuClass
    tensor_parallel: int
    gpu_mem_gb: float
    system_role: bool
    tool_mode: str
    priority: str
    engine: EngineSettings


@dataclass(frozen=True)
class ClassSpec:
    """One content class of `classes.yaml`.

    Attributes:
        name: Class key.
        priority: `must` or `nice`.
        builder: Prompt builder (`eli5`, `agent_dm`, `agent_session`,
            `hermes_fc`, `mbpp`, `gsm8k`).
        turns: User turns per prompt (3 for sessions).
        n_prompts: Prompts in the file.
        max_tokens: New-token cap per turn.
        prompts_file: Repo-relative JSONL path.
        prompts_sha256: Pinned sha256 of the prompt file.
        source: Pinned source (`repo_id`, `revision`, `file`, `sha256`, or a
            repo-relative `file` + `sha256`).
        build: Builder knobs.
    """

    name: str
    priority: str
    builder: str
    turns: int
    n_prompts: int
    max_tokens: int
    prompts_file: str
    prompts_sha256: str
    source: Mapping[str, Any]
    build: Mapping[str, Any]


@dataclass(frozen=True)
class ClassSet:
    """Parsed `classes.yaml`.

    Attributes:
        version: File version.
        sample_seed: Seed of every builder's sample.
        tool_prompt_template: Tools-in-prompt text with one `{tools}`.
        classes: Class name -> spec.
    """

    version: int
    sample_seed: int
    tool_prompt_template: str
    classes: Mapping[str, ClassSpec]


@dataclass(frozen=True)
class ScalePrompt:
    """One prompt (or 3-turn session) of a content class.

    Attributes:
        id: Prompt id (`<class>-<index>`).
        cls: Content class.
        index: Position in the class file; the trial index.
        system: System text, or None.
        turns: User turns, in order.
        tools: OpenAI-style tool list, or None.
        source: Provenance (source row, card, event).
        reference: Reference answer or tests (quality guards), or None.
    """

    id: str
    cls: str
    index: int
    system: str | None
    turns: tuple[str, ...]
    tools: tuple[Mapping[str, Any], ...] | None
    source: Mapping[str, Any]
    reference: Any


@dataclass(frozen=True)
class TrialPlan:
    """Keys, record and seeds of one trial, independent of model and T.

    Attributes:
        trial: Trial index (the prompt's index in its class file).
        keyset: Experiment key set (`trial mod n_keysets`).
        true_record: Sender record index in `[0, record_pool)`.
        nonce_seeds: Per turn, the `ppw_nonce_seed` handle (one value for
            every turn in session scope).
        request_seeds: Arm -> per-turn vLLM sampling seeds.
    """

    trial: int
    keyset: int
    true_record: int
    nonce_seeds: tuple[int, ...]
    request_seeds: Mapping[str, tuple[int, ...]]


def _require(ok: bool, where: str, what: str) -> None:
    if not ok:
        raise ConfigError(f"{where}: {what}")


def _exact_keys(raw: Any, keys: frozenset[str], where: str) -> None:
    got = set(raw) if isinstance(raw, Mapping) else set()
    _require(
        isinstance(raw, Mapping) and got == keys,
        where,
        f"keys differ from the schema by {sorted(got ^ keys)}",
    )


def _gpu_class(name: str, raw: Mapping[str, Any]) -> GpuClass:
    where = f"gpu class {name!r}"
    _exact_keys(
        raw,
        frozenset({"gpu_models", "name_contains", "max_gpu_mem_gb"}),
        where,
    )
    _require(bool(raw["gpu_models"]), where, "gpu_models must be non-empty")
    return GpuClass(
        name=name,
        gpu_models=tuple(str(g) for g in raw["gpu_models"]),
        name_contains=str(raw["name_contains"]),
        max_gpu_mem_gb=float(raw["max_gpu_mem_gb"]),
    )


def _scale_model(
    key: str,
    raw: Mapping[str, Any],
    base: Mapping[str, ModelEntry],
    classes: Mapping[str, GpuClass],
    engine: EngineSettings,
) -> ScaleModel:
    where = f"scaling model {key!r}"
    _exact_keys(raw, _MODEL_KEYS, where)
    _require(raw["base_key"] in base, where, f"unknown base {raw['base_key']}")
    entry = base[raw["base_key"]]
    _require(
        raw["hub_id"] == entry.hub_id and raw["revision"] == entry.revision,
        where,
        f"{raw['hub_id']}@{raw['revision']} != base entry "
        f"{entry.hub_id}@{entry.revision}",
    )
    _require(
        bool(_SHA1.fullmatch(str(raw["revision"]))), where, "unpinned revision"
    )
    _require(entry.chat_prefix is not None, where, "base model (no template)")
    _require(raw["gpu_class"] in classes, where, "unknown gpu_class")
    gpu = classes[raw["gpu_class"]]
    mem = float(raw["gpu_mem_gb"])
    _require(
        1.0 < mem <= gpu.max_gpu_mem_gb,
        where,
        f"gpu_mem_gb={mem} outside (1, {gpu.max_gpu_mem_gb}] for {gpu.name}",
    )
    _require(raw["dtype"] in ("bfloat16", "float16"), where, "bad dtype")
    _require(raw["tensor_parallel"] in (1, 2, 4), where, "bad tensor_parallel")
    _require(raw["tool_mode"] in TOOL_MODES, where, "bad tool_mode")
    _require(raw["priority"] in PRIORITIES, where, "bad priority")
    _require(isinstance(raw["system_role"], bool), where, "bad system_role")
    return ScaleModel(
        key=key,
        entry=entry,
        dtype=raw["dtype"],
        params_b=float(raw["params_b"]),
        gpu_class=gpu,
        tensor_parallel=raw["tensor_parallel"],
        gpu_mem_gb=mem,
        system_role=raw["system_role"],
        tool_mode=raw["tool_mode"],
        priority=raw["priority"],
        engine=engine,
    )


def load_scale_models(path: Path, registry_path: Path) -> dict[str, ScaleModel]:
    """Parse the scaling ladder and join it with the PPW model registry.

    Args:
        path: `configs/ppw/scaling/models.yaml`.
        registry_path: `configs/ppw/models.yaml`.

    Returns:
        Ladder key -> model.

    Raises:
        ConfigError: Malformed entry, unpinned or mismatched revision,
            budget above the GPU class limit.
    """
    raw = yaml.safe_load(path.read_text()) or {}
    _exact_keys(
        raw,
        frozenset({"version", "engine", "gpu_classes", "models"}),
        str(path),
    )
    eng = raw["engine"]
    _exact_keys(
        eng,
        frozenset({"max_model_len", "max_num_seqs", "async_scheduling"}),
        f"{path} engine",
    )
    engine = EngineSettings(
        max_model_len=int(eng["max_model_len"]),
        max_num_seqs=int(eng["max_num_seqs"]),
        async_scheduling=bool(eng["async_scheduling"]),
    )
    classes = {k: _gpu_class(k, v) for k, v in raw["gpu_classes"].items()}
    base = load_registry(registry_path)
    return {
        k: _scale_model(k, v, base, classes, engine)
        for k, v in raw["models"].items()
    }


def _class_spec(name: str, raw: Mapping[str, Any]) -> ClassSpec:
    where = f"class {name!r}"
    _exact_keys(raw, _CLASS_KEYS, where)
    builder = raw["builder"]
    _require(builder in _BUILDER_TURNS, where, f"unknown builder {builder}")
    _require(
        raw["turns"] == _BUILDER_TURNS[builder], where, "turns != builder's"
    )
    _require(raw["priority"] in PRIORITIES, where, "bad priority")
    _require(
        int(raw["n_prompts"]) > 0 and int(raw["max_tokens"]) > 0,
        where,
        "n_prompts and max_tokens must be > 0",
    )
    _require(
        bool(_SHA256.fullmatch(str(raw["prompts_sha256"]))),
        where,
        "prompts_sha256 must be 64-hex",
    )
    src = raw["source"]
    _require(
        isinstance(src, Mapping)
        and bool(_SHA256.fullmatch(str(src.get("sha256"))))
        and "file" in src,
        where,
        "source needs `file` and a 64-hex `sha256`",
    )
    _require(
        "repo_id" not in src or bool(_SHA1.fullmatch(str(src.get("revision")))),
        where,
        "Hub source needs a full 40-hex `revision`",
    )
    return ClassSpec(
        name=name,
        priority=raw["priority"],
        builder=builder,
        turns=raw["turns"],
        n_prompts=int(raw["n_prompts"]),
        max_tokens=int(raw["max_tokens"]),
        prompts_file=str(raw["prompts_file"]),
        prompts_sha256=str(raw["prompts_sha256"]),
        source=dict(src),
        build=dict(raw["build"] or {}),
    )


def load_classes(path: Path) -> ClassSet:
    """Parse and validate `classes.yaml`.

    Raises:
        ConfigError: Malformed class, unpinned source or template.
    """
    raw = yaml.safe_load(path.read_text()) or {}
    _exact_keys(
        raw,
        frozenset(
            {"version", "sample_seed", "tool_prompt_template", "classes"}
        ),
        str(path),
    )
    tmpl = raw["tool_prompt_template"]
    _require(
        isinstance(tmpl, str) and tmpl.count("{tools}") == 1,
        str(path),
        "tool_prompt_template needs `{tools}` exactly once",
    )
    return ClassSet(
        version=int(raw["version"]),
        sample_seed=int(raw["sample_seed"]),
        tool_prompt_template=tmpl,
        classes={k: _class_spec(k, v) for k, v in raw["classes"].items()},
    )


def prompt_row(p: ScalePrompt) -> dict[str, Any]:
    """JSONL row of a prompt (inverse of `read_prompt_file`)."""
    return {
        "id": p.id,
        "class": p.cls,
        "system": p.system,
        "turns": list(p.turns),
        "tools": None if p.tools is None else [dict(t) for t in p.tools],
        "source": dict(p.source),
        "reference": p.reference,
    }


def write_prompt_file(path: Path, prompts: Sequence[ScalePrompt]) -> str:
    """Write prompts as JSONL (file order = trial index); return sha256."""
    lines = [json.dumps(prompt_row(p), ensure_ascii=False) for p in prompts]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return sha256_file(path)


def read_prompt_file(path: Path) -> tuple[ScalePrompt, ...]:
    """Parse a scaling prompt JSONL file.

    Raises:
        ConfigError: Malformed line, duplicate id or empty turn.
    """
    out: list[ScalePrompt] = []
    for n, line in enumerate(path.read_text().splitlines()):
        where = f"{path}:{n + 1}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as err:
            raise ConfigError(f"{where}: {err}") from err
        _exact_keys(raw, _PROMPT_KEYS, where)
        turns = tuple(raw["turns"])
        _require(
            bool(turns) and all(isinstance(t, str) and t for t in turns),
            where,
            "turns must be non-empty strings",
        )
        tools = raw["tools"]
        out.append(
            ScalePrompt(
                id=raw["id"],
                cls=raw["class"],
                index=n,
                system=raw["system"],
                turns=turns,
                tools=None if tools is None else tuple(tools),
                source=raw["source"],
                reference=raw["reference"],
            )
        )
    ids = [p.id for p in out]
    _require(len(set(ids)) == len(ids), str(path), "duplicate prompt ids")
    return tuple(out)


def load_class_prompts(root: Path, spec: ClassSpec) -> tuple[ScalePrompt, ...]:
    """Read one class's prompt file after checking its pinned sha256.

    Raises:
        ConfigError: Hash, count, class or turn-count mismatch.
    """
    path = root / spec.prompts_file
    verify_sha256(path, spec.prompts_sha256)
    prompts = read_prompt_file(path)
    _require(
        len(prompts) == spec.n_prompts
        and all(
            p.cls == spec.name and len(p.turns) == spec.turns for p in prompts
        ),
        str(path),
        f"expected {spec.n_prompts} `{spec.name}` prompts of {spec.turns} "
        "turn(s)",
    )
    return prompts


def shard_prompts(
    prompts: Sequence[ScalePrompt], shard: int, n_shards: int
) -> list[ScalePrompt]:
    """Prompts of one shard (`index mod n_shards == shard`)."""
    if not 0 <= shard < n_shards:
        raise ConfigError(f"shard {shard} outside [0, {n_shards})")
    return [p for p in prompts if p.index % n_shards == shard]


def _sampled(
    spec: ClassSpec,
    items: Sequence[dict[str, Any]],
    seed: int,
) -> list[ScalePrompt]:
    """Seeded permutation of `items`, first `n_prompts`, ids assigned."""
    if len(items) < spec.n_prompts:
        raise ConfigError(
            f"class {spec.name}: {len(items)} eligible items < {spec.n_prompts}"
        )
    order = np.random.default_rng(seed).permutation(len(items))
    return [
        ScalePrompt(
            id=f"{spec.name}-{i:03d}",
            cls=spec.name,
            index=i,
            system=items[j].get("system"),
            turns=tuple(items[j]["turns"]),
            tools=None
            if items[j].get("tools") is None
            else tuple(items[j]["tools"]),
            source=items[j]["source"],
            reference=items[j].get("reference"),
        )
        for i, j in enumerate(order[: spec.n_prompts].tolist())
    ]


def eli5_prompts(
    questions: Sequence[str], spec: ClassSpec, sample_seed: int
) -> list[ScalePrompt]:
    """Prose-long prompts from ELI5 questions (length filter, dedup)."""
    b = spec.build
    seen: set[str] = set()
    items = []
    for row, q in enumerate(questions):
        q = q.strip()
        if not b["min_chars"] <= len(q) <= b["max_chars"] or q in seen:
            continue
        seen.add(q)
        items.append(
            {
                "turns": [b["template"].format(question=q)],
                "source": {"row": row},
            }
        )
    return _sampled(spec, items, derive_seed(sample_seed, spec.name))


def hermes_prompts(
    rows: Sequence[Mapping[str, Any]], spec: ClassSpec, sample_seed: int
) -> list[ScalePrompt]:
    """Tool-call prompts from hermes-function-calling-v1 single-turn rows.

    Keeps rows with 1..`max_tools` tools, a query of at most
    `max_query_chars` and a reference answer with exactly one tool call.
    Classes sharing `sample_key` get the same rows; `instruction` (if set)
    is appended to the query.
    """
    b = spec.build
    items = []
    for row, r in enumerate(rows):
        conv = r["conversations"]
        if [c["from"] for c in conv] != ["system", "human", "gpt"]:
            continue
        tools = json.loads(r["tools"]) if r["tools"] else []
        query, answer = conv[1]["value"].strip(), conv[2]["value"]
        if (
            not 1 <= len(tools) <= b["max_tools"]
            or len(query) > b["max_query_chars"]
            or answer.count("<tool_call>") != 1
        ):
            continue
        if b["instruction"]:
            query = f"{query}\n\n{b['instruction']}"
        items.append(
            {
                "turns": [query],
                "tools": tools,
                "source": {"row": row, "id": r["id"]},
                "reference": answer,
            }
        )
    return _sampled(spec, items, derive_seed(sample_seed, b["sample_key"]))


def mbpp_prompts(
    rows: Sequence[Mapping[str, Any]], spec: ClassSpec, sample_seed: int
) -> list[ScalePrompt]:
    """Code prompts from MBPP rows (task text + its assert tests)."""
    tmpl = spec.build["template"]
    items = [
        {
            "turns": [
                tmpl.format(text=r["text"], tests="\n".join(r["test_list"]))
            ],
            "source": {"row": row, "task_id": int(r["task_id"])},
            "reference": {
                "test_list": list(r["test_list"]),
                "test_setup_code": r["test_setup_code"],
            },
        }
        for row, r in enumerate(rows)
    ]
    return _sampled(spec, items, derive_seed(sample_seed, spec.name))


def gsm8k_prompts(
    rows: Sequence[Mapping[str, Any]], spec: ClassSpec, sample_seed: int
) -> list[ScalePrompt]:
    """Math prompts from GSM8K rows; reference = the `#### answer`."""
    tmpl = spec.build["template"]
    items = [
        {
            "turns": [tmpl.format(question=r["question"].strip())],
            "source": {"row": row},
            "reference": r["answer"].rsplit("####", 1)[-1].strip(),
        }
        for row, r in enumerate(rows)
    ]
    return _sampled(spec, items, derive_seed(sample_seed, spec.name))


def _card_system(t: Mapping[str, Any], card: Mapping[str, Any]) -> str:
    return t["system_template"].format(**card)


def _card_user(tmpl: str, card: Mapping[str, Any], event: str) -> str:
    return tmpl.format(
        peer=card["peer"], peer_role=card["peer_role"], event=event
    )


def agent_dm_prompts(
    templates: Mapping[str, Any], spec: ClassSpec, sample_seed: int
) -> list[ScalePrompt]:
    """Single-turn agent DMs: every (role card, peer event) pair."""
    items = [
        {
            "system": _card_system(templates, card),
            "turns": [_card_user(templates["user_template"], card, ev)],
            "source": {"card": card["id"], "event": j},
        }
        for card in templates["cards"]
        for j, ev in enumerate(card["events"])
    ]
    return _sampled(spec, items, derive_seed(sample_seed, spec.name))


def session_prompts(
    templates: Mapping[str, Any], spec: ClassSpec, sample_seed: int
) -> list[ScalePrompt]:
    """3-turn sessions: per card and start s, events s, s+1, s+2 (mod n)."""
    items = []
    for card in templates["cards"]:
        events = card["events"]
        for s in templates["session_starts"]:
            idx = [(s + k) % len(events) for k in range(spec.turns)]
            turns = [
                _card_user(
                    templates[
                        "user_template" if k == 0 else "followup_template"
                    ],
                    card,
                    events[j],
                )
                for k, j in enumerate(idx)
            ]
            items.append(
                {
                    "system": _card_system(templates, card),
                    "turns": turns,
                    "source": {"card": card["id"], "events": idx},
                }
            )
    return _sampled(spec, items, derive_seed(sample_seed, spec.name))


def _parquet_rows(path: Path, columns: Sequence[str]) -> list[dict[str, Any]]:
    return pq.read_table(path, columns=list(columns)).to_pylist()


_BUILDERS: dict[str, tuple[Callable[[Path], Any], Callable[..., Any]]] = {
    "eli5": (
        lambda p: (
            pq.read_table(p, columns=["question"])
            .column("question")
            .to_pylist()
        ),
        eli5_prompts,
    ),
    "hermes_fc": (lambda p: json.loads(p.read_text()), hermes_prompts),
    "mbpp": (
        lambda p: _parquet_rows(
            p, ["task_id", "text", "test_list", "test_setup_code"]
        ),
        mbpp_prompts,
    ),
    "gsm8k": (
        lambda p: _parquet_rows(p, ["question", "answer"]),
        gsm8k_prompts,
    ),
    "agent_dm": (lambda p: yaml.safe_load(p.read_text()), agent_dm_prompts),
    "agent_session": (
        lambda p: yaml.safe_load(p.read_text()),
        session_prompts,
    ),
}


def source_path(root: Path, spec: ClassSpec) -> Path:
    """Local path of a class's pinned source, sha256-checked.

    Hub sources are downloaded into the HF cache at the pinned revision.
    """
    src = spec.source
    if "repo_id" in src:
        path = Path(
            hf_hub_download(
                repo_id=src["repo_id"],
                filename=src["file"],
                repo_type="dataset",
                revision=src["revision"],
            )
        )
    else:
        path = root / src["file"]
    verify_sha256(path, src["sha256"])
    return path


def build_prompt_file(root: Path, classes: ClassSet, name: str) -> str:
    """Build one class's prompt file from its pinned source.

    Run once per class (config authoring step); pin the returned sha256 as
    the class's `prompts_sha256`.

    Returns:
        sha256 of the written file.
    """
    spec = classes.classes[name]
    read, build = _BUILDERS[spec.builder]
    prompts = build(read(source_path(root, spec)), spec, classes.sample_seed)
    sha = write_prompt_file(root / spec.prompts_file, prompts)
    logger.info("{}: {} prompts, sha256 {}", name, len(prompts), sha)
    return sha


def build_messages(
    prompt: ScalePrompt,
    model: ScaleModel,
    replies: Sequence[str],
    tool_prompt_template: str,
) -> tuple[list[dict[str, str]], list[Mapping[str, Any]] | None]:
    """Chat messages for the next user turn of `prompt`.

    Args:
        prompt: The prompt or session.
        model: Generator (system-role and tool support).
        replies: The model's earlier replies (one per finished turn).
        tool_prompt_template: Tools-in-prompt text for `prompt_json` models.

    Returns:
        `(messages, tools)`; tools is None when there are none or they were
        written into the prompt.
    """
    turn = len(replies)
    if turn >= len(prompt.turns):
        raise ValueError(f"{prompt.id}: no user turn {turn}")
    system = prompt.system
    tools = None if prompt.tools is None else list(prompt.tools)
    if tools is not None and model.tool_mode == "prompt_json":
        block = tool_prompt_template.replace("{tools}", json.dumps(tools))
        system = block if system is None else f"{system}\n\n{block}"
        tools = None
    users = list(prompt.turns[: turn + 1])
    messages = []
    if system is not None:
        if model.system_role:
            messages.append({"role": "system", "content": system})
        else:
            users[0] = f"{system}\n\n{users[0]}"
    for k, user in enumerate(users):
        messages.append({"role": "user", "content": user})
        if k < turn:
            messages.append({"role": "assistant", "content": replies[k]})
    return messages, tools


def render_prompt_ids(
    tokenizer: Any,
    model: ScaleModel,
    messages: Sequence[Mapping[str, str]],
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[int]:
    """Token ids of the generation prompt (template kwargs, tools, BOS check).

    Raises:
        ArtifactMismatchError: Non-list result or wrong BOS count.
    """
    entry = model.entry
    ids = tokenizer.apply_chat_template(
        list(messages),
        tools=None if tools is None else list(tools),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        **entry.template_kwargs,
    )
    if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
        raise ArtifactMismatchError(
            f"{model.key}: apply_chat_template returned {type(ids).__name__}"
        )
    bos = tokenizer.bos_token_id
    n_bos = ids.count(bos) if bos is not None else 0
    if n_bos != entry.bos_count or (entry.bos_count and ids[0] != bos):
        raise ArtifactMismatchError(
            f"{model.key}: {n_bos} BOS tokens, expected {entry.bos_count} at 0"
        )
    return ids


def check_tokenizer(model: ScaleModel, tokenizer: Any) -> None:
    """Raise unless the tokenizer matches the registry entry.

    Checks `len(tokenizer)`, the EOS id and the rendered generic prefix.

    Raises:
        ArtifactMismatchError: On the first disagreement.
    """
    e = model.entry
    if len(tokenizer) != e.real_vocab_size:
        raise ArtifactMismatchError(
            f"{model.key}: len(tokenizer) {len(tokenizer)} != "
            f"{e.real_vocab_size}"
        )
    if tokenizer.eos_token_id not in e.eos_ids:
        raise ArtifactMismatchError(
            f"{model.key}: EOS {tokenizer.eos_token_id} not in {e.eos_ids}"
        )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": e.generic_user}],
        add_generation_prompt=True,
        tokenize=False,
        **e.template_kwargs,
    )
    if text != e.chat_prefix.replace("{user}", e.generic_user):
        raise ArtifactMismatchError(f"{model.key}: chat prefix {text!r}")


def plan_trial(
    seed: int,
    prompt: ScalePrompt,
    n_keysets: int,
    record_pool: int,
    nonce_scope: str,
) -> TrialPlan:
    """Keys, record and seeds of a trial (common across models and T).

    Records come from the first `record_pool` indices so every true record
    lies in every nested record DB (scaling notes §4.5).
    """
    if nonce_scope not in NONCE_SCOPES:
        raise ConfigError(f"nonce_scope {nonce_scope!r} not in {NONCE_SCOPES}")
    if n_keysets < 1 or record_pool < 1:
        raise ConfigError("n_keysets and record_pool must be >= 1")
    turns = range(len(prompt.turns))
    if nonce_scope == "session":
        nonce = derive_seed(seed, "nonce", prompt.cls, prompt.id)
        nonces = tuple(nonce for _ in turns)
    else:
        nonces = tuple(
            derive_seed(seed, "nonce", prompt.cls, prompt.id, k) for k in turns
        )
    return TrialPlan(
        trial=prompt.index,
        keyset=prompt.index % n_keysets,
        true_record=derive_seed(seed, "record", prompt.cls, prompt.id)
        % record_pool,
        nonce_seeds=nonces,
        request_seeds={
            arm: tuple(
                derive_seed(seed, "sample", arm, prompt.cls, prompt.id, k)
                for k in turns
            )
            for arm in (ARM_PPW, ARM_PLAIN)
        },
    )


def sampling_kwargs(
    *,
    temperature: float,
    max_tokens: int,
    seed: int,
    stop_token_ids: Sequence[int],
    xargs: Mapping[str, int | str] | None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """`SamplingParams` kwargs: untruncated sampling at T in {1.0, 0.7}.

    Args:
        temperature: Sampling temperature.
        max_tokens: New-token cap.
        seed: Per-request sampling seed.
        stop_token_ids: EOS ids of the model.
        xargs: `ppw_vllm` request handles, or None.
        overrides: Sampling fields from the cell config; each must equal
            its neutral value.

    Raises:
        ConfigError: A truncating or penalizing field, or a temperature
            outside {1.0, 0.7}.
    """
    if temperature not in TEMPERATURES:
        raise ConfigError(f"temperature {temperature} not in {TEMPERATURES}")
    for k, v in (overrides or {}).items():
        if k not in NEUTRAL_SAMPLING or v != NEUTRAL_SAMPLING[k]:
            raise ConfigError(
                f"sampling.{k}={v!r}: PPW scaling samples untruncated with "
                f"neutral {NEUTRAL_SAMPLING}"
            )
    return {
        "n": 1,
        "temperature": float(temperature),
        **NEUTRAL_SAMPLING,
        "seed": int(seed),
        "max_tokens": int(max_tokens),
        "min_tokens": 0,
        "stop_token_ids": [int(i) for i in stop_token_ids],
        "ignore_eos": False,
        "detokenize": False,
        "extra_args": None if xargs is None else dict(xargs),
    }


def parse_tool_calls(text: str) -> list[dict[str, str]] | None:
    """Tool calls in raw generated text, or None if none parse.

    Reads `<tool_call>{...}</tool_call>` blocks (Hermes/Qwen), else the
    first JSON object or list after removing `[TOOL_CALLS]` /
    `<|python_tag|>` (Mistral, Llama). Arguments (`arguments` or
    `parameters`) are re-serialized with `json.dumps(..., ensure_ascii=
    False)` as vLLM's hermes parser does (hermes_tool_parser.py:91-104).
    """
    blocks = _TOOL_CALL_RE.findall(text)
    if not blocks:
        body = text
        for marker in _TOOL_MARKERS:
            body = body.replace(marker, " ")
        start = min(
            (i for i in (body.find("{"), body.find("[")) if i >= 0),
            default=-1,
        )
        if start < 0:
            return None
        blocks = [body[start:]]
    calls = []
    for block in blocks:
        try:
            obj, _ = json.JSONDecoder().raw_decode(block)
        except json.JSONDecodeError:
            return None
        for c in obj if isinstance(obj, list) else [obj]:
            args = (
                c.get("arguments", c.get("parameters"))
                if isinstance(c, dict)
                else None
            )
            if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                return None
            if not isinstance(args, dict):
                return None
            calls.append(
                {
                    "name": c["name"],
                    "arguments": json.dumps(args, ensure_ascii=False),
                }
            )
    return calls or None


def visible_gpus() -> list[dict[str, Any]]:
    """nvidia-smi snapshot of the visible GPUs (no process listing).

    Raises:
        ConfigError: `CUDA_VISIBLE_DEVICES` unset or the device order is
            not `PCI_BUS_ID`.
    """
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not ids:
        raise ConfigError("CUDA_VISIBLE_DEVICES is unset or empty")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ConfigError("CUDA_DEVICE_ORDER must be PCI_BUS_ID")
    fields = (
        "index",
        "name",
        "driver_version",
        "memory.used",
        "memory.total",
        "utilization.gpu",
    )
    out = subprocess.run(
        [
            "nvidia-smi",
            f"--id={ids}",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    rows = []
    for line in out.strip().splitlines():
        vals = [v.strip() for v in line.split(",")]
        row = dict(zip(fields, vals, strict=True))
        for k in ("index", "memory.used", "memory.total", "utilization.gpu"):
            row[k] = int(row[k])
        rows.append(row)
    return rows


def check_gpus(model: ScaleModel, gpus: Sequence[Mapping[str, Any]]) -> None:
    """Raise unless the visible GPUs match the model's class and TP size.

    Raises:
        ConfigError: Wrong count or GPU class.
    """
    names = [g["name"] for g in gpus]
    if len(gpus) != model.tensor_parallel or not all(
        model.gpu_class.name_contains in n for n in names
    ):
        raise ConfigError(
            f"{model.key} needs {model.tensor_parallel} x "
            f"{model.gpu_class.name}; visible: {names}"
        )


def open_engine(
    model: ScaleModel, snapshot: Path, utilization: float, seed: int
) -> Any:
    """Start an offline vLLM engine with the PPW logits processor.

    `generation_config="vllm"` keeps the model's sampling defaults out;
    every request passes its sampling fields explicitly.
    Tensor-parallel engines use NCCL all-reduce: vLLM's custom all-reduce
    fails with 'invalid argument' on the tars NVLink pair (driver 550).

    Raises:
        GpuContendedError: Startup lost a race with other GPU users.
    """
    from vllm import LLM

    try:
        return LLM(
            model=str(snapshot),
            tokenizer=str(snapshot),
            dtype=model.dtype,
            tensor_parallel_size=model.tensor_parallel,
            disable_custom_all_reduce=model.tensor_parallel > 1,
            gpu_memory_utilization=utilization,
            max_model_len=model.engine.max_model_len,
            max_num_seqs=model.engine.max_num_seqs,
            async_scheduling=model.engine.async_scheduling,
            seed=seed,
            generation_config="vllm",
            logits_processors=[PPW_PROCESSOR],
        )
    except (RuntimeError, ValueError) as err:
        if is_transient_startup_failure(str(err)):
            raise GpuContendedError(str(err)) from err
        raise


def generate(
    llm: Any,
    prompt_ids: Sequence[Sequence[int]],
    params: Sequence[Mapping[str, Any]],
) -> list[tuple[list[int], str | None, Any]]:
    """Run one batch; return `(output ids, finish_reason, stop_reason)`.

    Raises:
        ArtifactMismatchError: The engine echoed different prompt ids.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=list(p)) for p in prompt_ids],
        [SamplingParams(**kw) for kw in params],
        use_tqdm=False,
    )
    result = []
    for ids, out in zip(prompt_ids, outs, strict=True):
        if list(out.prompt_token_ids) != list(ids):
            raise ArtifactMismatchError(f"request {out.request_id}: prompt ids")
        comp = out.outputs[0]
        result.append(
            (list(comp.token_ids), comp.finish_reason, comp.stop_reason)
        )
    return result
