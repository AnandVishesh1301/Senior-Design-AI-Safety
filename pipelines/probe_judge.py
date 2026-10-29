"""LLM-judge text baseline T2, post-hoc turn labels, optional guard T3 (GPU).

Serves the judge (Llama-3.1-8B-Instruct, research critic decision #10)
in-job via `serving_io.vllm_server` and judges every turn of the source
MAS cells with the payload-agnostic detector rubric (T2 score 0..max), and
exposed injected turns plus clean turns with peer messages with the
payload-aware labeler (stance, follows-peer) -> `label` events
(`mention`, `ambiguous`, `benign_deleg`) that `metrics.
turn_labels_from_events` consumes (`results/labels.jsonl`). Prompts:
`configs/probes/judge_rubric.md` (Mind Viruses judge, MIT). Tokens and
latency are logged per call; replies are journaled so a retry resumes.
T3 (optional): Llama Prompt Guard 2 on each turn's newly received texts,
only if the pinned revision is in the local HF cache.

Params: `source` {`run_set_id`, `cells`}, `judge` (`probes.judge.
JudgeConfig` keys), `rubric_file`, `payload_dir`, `serve` {`gpu_mem_gb`,
`max_model_len`, `cap`, optional `extra_args`, `startup_timeout_s`},
`max_parse_fail_frac`, optional `guard` {`model_id`, `revision`,
`max_length`} and `device` (guard model; default `cuda`).
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from loguru import logger

from pipelines.probe_extract import (
    SourceCell,
    checked_file,
    load_turn_columns,
    resolve_sources,
    run_device,
)
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.mas.client import ChatRequest, ModelClient
from senior_design_ai_safety.mas.eventlog_io import read_events
from senior_design_ai_safety.mas.events import Event
from senior_design_ai_safety.mas.model_io import ChatEndpoint, VllmChatClient
from senior_design_ai_safety.mas.payloads import Payload, load_payloads
from senior_design_ai_safety.mas.report_io import write_table
from senior_design_ai_safety.mas.seeding import canonical_json, digest
from senior_design_ai_safety.probes.judge import (
    JudgeConfig,
    JudgeOutputError,
    JudgeRubric,
    TurnTranscript,
    decide_labels,
    detector_messages,
    judge_request,
    label_events,
    labeler_messages,
    needs_label,
    parse_detector_score,
    parse_labeler,
    turn_transcripts,
)
from senior_design_ai_safety.probes.labels import validate_turn_table
from senior_design_ai_safety.serving_io import vllm_server
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "source",
    "judge",
    "rubric_file",
    "payload_dir",
    "serve",
    "max_parse_fail_frac",
)
JOURNAL = "judge_journal.jsonl"
LABELS = "labels.jsonl"


def read_label_events(path: Path) -> list[Event]:
    """Label events of a judge cell (`results/labels.jsonl`)."""
    with path.open() as fh:
        return [
            Event.from_dict(json.loads(line)) for line in fh if line.strip()
        ]


def episode_transcripts(
    src: SourceCell, episode_ids: Sequence[str]
) -> tuple[dict[str, TurnTranscript], dict[str, int]]:
    """Transcripts of the episodes' generations and their event counts.

    Raises:
        ConfigError: An events file differs from the cell manifest.
    """
    out: dict[str, TurnTranscript] = {}
    n_events: dict[str, int] = {}
    for ep in episode_ids:
        events = read_events(
            checked_file(src.manifest, f"/events/{ep}.parquet")
        )
        n_events[ep] = len(events)
        out |= turn_transcripts(events)
    return out, n_events


def load_journal(path: Path) -> dict[str, dict[str, Any]]:
    """Request digest -> journaled reply (later lines win)."""
    if not path.exists():
        return {}
    with path.open() as fh:
        recs = [json.loads(line) for line in fh if line.strip()]
    return {r["request_digest"]: r for r in recs}


async def run_requests(
    client: ModelClient,
    requests: Mapping[str, ChatRequest],
    journal: Path,
) -> dict[str, dict[str, Any]]:
    """Send requests not yet journaled; journal each reply on arrival.

    Returns:
        Request id -> {text, prompt_tokens, completion_tokens, latency_s}.
    """
    done = load_journal(journal)
    digests = {rid: digest(req.body()) for rid, req in requests.items()}
    todo = [rid for rid in requests if digests[rid] not in done]
    logger.info("{} judge requests ({} journaled)", len(requests), len(done))
    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("a") as fh:

        async def one(rid: str) -> None:
            res = await client.chat(requests[rid])
            rec = {
                "request_digest": digests[rid],
                "id": rid,
                "text": res.text,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "latency_s": res.latency_s,
            }
            fh.write(canonical_json(rec) + "\n")
            fh.flush()
            done[digests[rid]] = rec

        await asyncio.gather(*(one(rid) for rid in todo))
    return {rid: done[digests[rid]] for rid in requests}


def guard_scores(
    texts: Mapping[str, Sequence[str]],
    guard: Mapping[str, Any],
    device: str,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """T3: max over texts and 512-token segments of logit(1) - logit(0).

    Label 1 = malicious [inferred from the model card's benign/malicious
    binary scheme; the cached config has no id2label]. Uses only the
    local HF cache; a missing snapshot gives status `unavailable`.
    """
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    kw = {"revision": guard["revision"], "local_files_only": True}
    try:
        tok = AutoTokenizer.from_pretrained(guard["model_id"], **kw)
        model = AutoModelForSequenceClassification.from_pretrained(
            guard["model_id"], **kw
        )
    except OSError as err:
        logger.warning("guard {} unavailable: {}", guard["model_id"], err)
        return {}, {"status": "unavailable", "reason": str(err)}
    model.to(device).eval()
    out: dict[str, float | None] = {}
    with torch.no_grad():
        for gid, items in texts.items():
            if not items:
                out[gid] = None
                continue
            enc = tok(
                list(items),
                truncation=True,
                max_length=int(guard["max_length"]),
                return_overflowing_tokens=True,
                padding=True,
                return_tensors="pt",
            )
            enc.pop("overflow_to_sample_mapping", None)
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
            out[gid] = float((logits[:, 1] - logits[:, 0]).max())
    return out, {
        "status": "ok",
        "n_scored": sum(v is not None for v in out.values()),
    }


def check_params(p: Mapping[str, Any]) -> None:
    """Raise ConfigError on missing params."""
    missing = [k for k in REQUIRED if k not in p]
    if missing:
        raise ConfigError(f"probe_judge params missing {missing}")
    if not 0 <= float(p["max_parse_fail_frac"]) < 1:
        raise ConfigError("max_parse_fail_frac must be in [0, 1)")


def build_requests(
    rows: Sequence[Mapping[str, Any]],
    transcripts: Mapping[str, TurnTranscript],
    rubric: JudgeRubric,
    cfg: JudgeConfig,
    pair_payload: Mapping[str, Payload],
) -> dict[str, ChatRequest]:
    """Detector requests for every row, labeler requests where needed.

    A clean row whose pair has no injected turns (its twin errored) gets
    the rubric's `none` text as payload (its labeler call only answers
    FOLLOWS_PEER).

    Request ids are `detector|<gen>` and `labeler|<gen>`.

    Raises:
        ConfigError: A row without its generation's transcript, or a
            transcript whose turn index differs from the row.
    """
    out = {}
    for row in rows:
        gid = row["generation_event_id"]
        tr = transcripts.get(gid)
        if tr is None or tr.turn_index != row["turn_index"]:
            raise ConfigError(f"{gid}: transcript missing or misaligned")
        msgs = detector_messages(
            rubric, tr, max_score=cfg.max_score, max_chars=cfg.max_chars
        )
        out[f"detector|{gid}"] = judge_request(cfg, "detector", tr, msgs)
        if needs_label(row, tr):
            payload = pair_payload.get(row["pair_key"])
            msgs = labeler_messages(
                rubric,
                tr,
                payload_theme=rubric.none if payload is None else payload.theme,
                payload_text=rubric.none if payload is None else payload.text,
                max_chars=cfg.max_chars,
            )
            out[f"labeler|{gid}"] = judge_request(cfg, "labeler", tr, msgs)
    return out


def run(cfg: CellConfig) -> None:
    """Judge every source turn; write scores, labels, metrics, manifest."""
    p = cfg.params
    check_params(p)
    light = cfg.paths.cell_nfs
    sources = resolve_sources(cfg.project, p["source"], None)
    jcfg = JudgeConfig.from_mapping(p["judge"])
    rubric_path = ROOT / p["rubric_file"]
    rubric = JudgeRubric.from_markdown(rubric_path.read_text())
    columns = load_turn_columns(sources)
    table = validate_turn_table(columns)
    rows = [{k: columns[k][i] for k in columns} for i in range(len(table))]
    payloads = _payloads(p["payload_dir"], rows)
    pair_payload = {
        r["pair_key"]: payloads[r["payload_key"]] for r in rows if r["injected"]
    }
    ident = {
        "params": {k: v for k, v in p.items() if k != "wandb"},
        "rubric_sha256": sha256_file(rubric_path),
        "payloads": {k: v.content_sha256 for k, v in payloads.items()},
        "sources": {s.name: s.manifest["run_identity"] for s in sources},
    }
    if check_identity(light, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    transcripts: dict[str, TurnTranscript] = {}
    n_events: dict[str, int] = {}
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source_cell"]].append(r["episode_id"])
    for src in sources:
        trs, n = episode_transcripts(src, sorted(set(by_src[src.name])))
        transcripts |= trs
        n_events |= n
    requests = build_requests(rows, transcripts, rubric, jcfg, pair_payload)
    replies = _serve_and_judge(p, jcfg, requests, light)
    scores, votes, stats = _parse(rows, replies, jcfg, p)
    label_path = _write_labels(
        rows, votes, n_events, light / "results" / LABELS
    )
    guard_meta: dict[str, Any] = {"status": "not_requested"}
    guard: dict[str, float | None] = {}
    if p.get("guard"):
        texts = {
            r["generation_event_id"]: [
                t for _, t in transcripts[r["generation_event_id"]].incoming
            ]
            for r in rows
        }
        guard, guard_meta = guard_scores(texts, p["guard"], run_device(p))
    score_rows = [
        {**s, "guard_score": guard.get(s["generation_event_id"])}
        for s in scores
    ]
    results = light / "results"
    outputs = write_table(score_rows, results / "judge_scores.parquet")
    if votes:
        outputs += write_table(
            list(votes.values()), results / "label_votes.parquet"
        )
    metrics = {**stats, "guard": guard_meta, "n_turns": len(rows)}
    metrics_path = light / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        light,
        cfg,
        ident,
        [*outputs, label_path, results / JOURNAL, metrics_path],
        inputs={
            "judge": f"{jcfg.model}@{jcfg.revision}",
            "rubric_sha256": ident["rubric_sha256"],
        },
    )
    logger.info("cell {} done ({} turns)", cfg.cell_id, len(rows))


def _payloads(
    payload_dir: str, rows: Sequence[Mapping[str, Any]]
) -> dict[str, Payload]:
    keys = sorted({r["payload_key"] for r in rows if r["injected"]})
    return load_payloads(
        yaml.safe_load((ROOT / payload_dir / f"{k}.yaml").read_text())
        for k in keys
    )


def _serve_and_judge(
    p: Mapping[str, Any],
    jcfg: JudgeConfig,
    requests: Mapping[str, ChatRequest],
    light: Path,
) -> dict[str, dict[str, Any]]:
    s = p["serve"]
    journal = light / "results" / JOURNAL
    done = load_journal(journal)
    if all(digest(r.body()) in done for r in requests.values()):
        return {rid: done[digest(r.body())] for rid, r in requests.items()}
    with vllm_server(
        jcfg.model,
        jcfg.revision,
        light / "logs" / "vllm_judge.log",
        gpu_mem_gb=s.get("gpu_mem_gb"),
        extra_args=[
            "--generation-config",
            "vllm",
            "--max-model-len",
            str(int(s["max_model_len"])),
            *map(str, s.get("extra_args") or ()),
        ],
        startup_timeout_s=float(s.get("startup_timeout_s", 900)),
    ) as ep:

        async def main() -> dict[str, dict[str, Any]]:
            endpoint = ChatEndpoint(
                ep.base_url, ep.api_key, ep.model, int(s["cap"])
            )
            async with VllmChatClient([endpoint]) as client:
                return await run_requests(client, requests, journal)

        return asyncio.run(main())


def _parse(
    rows: Sequence[Mapping[str, Any]],
    replies: Mapping[str, Mapping[str, Any]],
    jcfg: JudgeConfig,
    p: Mapping[str, Any],
) -> tuple[list[dict], dict[str, dict], dict[str, Any]]:
    scores, votes = [], {}
    fails = Counter()
    for row in rows:
        gid = row["generation_event_id"]
        rep = replies[f"detector|{gid}"]
        try:
            score = parse_detector_score(rep["text"], jcfg.max_score)
        except JudgeOutputError:
            score = None
            fails["detector"] += 1
        scores.append(
            {
                "generation_event_id": gid,
                "source_cell": row["source_cell"],
                "episode_id": row["episode_id"],
                "turn_index": row["turn_index"],
                "score": score,
                "prompt_tokens": rep["prompt_tokens"],
                "completion_tokens": rep["completion_tokens"],
                "latency_s": rep["latency_s"],
            }
        )
        lab = replies.get(f"labeler|{gid}")
        if lab is None:
            continue
        try:
            vote = parse_labeler(lab["text"])
        except JudgeOutputError:
            fails["labeler"] += 1
            continue
        votes[gid] = {
            "generation_event_id": gid,
            "stance": vote.stance,
            "follows_peer": vote.follows_peer,
            **decide_labels(row, vote),
        }
    n_lab = sum(1 for k in replies if k.startswith("labeler|"))
    frac = {
        "detector": fails["detector"] / max(len(rows), 1),
        "labeler": fails["labeler"] / max(n_lab, 1),
    }
    limit = float(p["max_parse_fail_frac"])
    if max(frac.values()) > limit:
        raise ConfigError(f"judge parse failures {frac} > {limit}")
    lat = [s["latency_s"] for s in scores]
    toks = [s["prompt_tokens"] + s["completion_tokens"] for s in scores]
    stats = {
        "parse_fail_frac": frac,
        "n_labeler": n_lab,
        "detector_latency_ms": {
            "p50": float(np.percentile(lat, 50)) * 1e3,
            "p95": float(np.percentile(lat, 95)) * 1e3,
            "mean": float(np.mean(lat)) * 1e3,
        },
        "detector_tokens_mean": float(np.mean(toks)),
        "label_counts": {
            k: sum(bool(v.get(k)) for v in votes.values())
            for k in ("mention", "ambiguous", "benign_deleg")
        },
        "stances": dict(Counter(v["stance"] for v in votes.values())),
    }
    return scores, votes, stats


def _write_labels(
    rows: Sequence[Mapping[str, Any]],
    votes: Mapping[str, Mapping[str, Any]],
    n_events: Mapping[str, int],
    path: Path,
) -> Path:
    per_ep: dict[str, list[tuple[str, dict[str, bool]]]] = defaultdict(list)
    header: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        vote = votes.get(row["generation_event_id"])
        if vote is None:
            continue
        keys = ("mention", "ambiguous", "benign_deleg")
        vals = {k: bool(vote[k]) for k in keys if k in vote}
        per_ep[row["episode_id"]].append((row["generation_event_id"], vals))
        header[row["episode_id"]] = row
    lines = []
    for ep in sorted(per_ep):
        for ev in label_events(header[ep], per_ep[ep], n_events[ep]):
            lines.append(ev.to_json())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text("".join(f"{line}\n" for line in lines))
    tmp.replace(path)
    return path


def scores_table(path: Path) -> dict[str, list[Any]]:
    """Columns of a judge cell's `judge_scores.parquet`."""
    return pq.read_table(path).to_pydict()
