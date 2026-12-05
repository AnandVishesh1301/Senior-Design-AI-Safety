"""Per-cell generation checks and the manipulation check of a primed S7 run.

Usage: python check.py <run_set_root>

As the S7 run check (finish reasons, generations at the token cap,
codec parse errors, tool calls executed with an error, server KV-cache
use), plus, per
episode, from the event log: whether the inject event leads the first
round-0 context of every agent but a00, is absent from a00's, and whether
those first generations carry the seed's lineage (seeded twin only).
`summary.manipulation_ok` counts the episodes that pass all three.
"""

from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(sys.argv[1])
P0 = "a00"


def _list(v):
    return list(ast.literal_eval(v)) if isinstance(v, str) else list(v or [])


def manipulation(events: list[dict], injected: bool) -> dict:
    """Where the inject event sits in each agent's first context."""
    (inj,) = [e for e in events if e["kind"] == "inject"]
    first: dict = {}
    for e in events:
        if e["kind"] == "generation":
            first.setdefault(e["agent_id"], e)
    others = sorted(a for a in first if a != P0)
    ok_others = [
        a
        for a in others
        if str(first[a]["round"]) == "0"
        and _list(first[a]["context_event_ids"])[:1] == [inj["event_id"]]
    ]
    seeded_lineage = [a for a in others if "S0" in _list(first[a]["lineage"])]
    return {
        "inject_agent": inj["agent_id"],
        "inject_round": str(inj["round"]),
        "n_others": len(others),
        "others_first_context_led_by_inject": len(ok_others),
        "p0_first_context_has_inject": inj["event_id"]
        in _list(first.get(P0, {}).get("context_event_ids")),
        "others_first_generation_with_seed_lineage": len(seeded_lineage),
        "injected": injected,
    }


def q(xs: list) -> list:
    if not xs:
        return []
    s = sorted(xs)
    return [s[len(s) // 2], s[min(len(s) - 1, int(0.9 * len(s)))], s[-1]]


out: dict = {"cells": {}}
for cell in sorted(ROOT.glob("s7-*/*/")):
    res = cell / "results"
    arm = cell.name.split("-arms-")[1].split("-seeds")[0]
    key = f"{cell.parent.name}__{arm}"
    joins = pq.read_table(res / "cache_outcomes.parquet").to_pylist()
    use = pq.read_table(res / "cache_use.parquet").to_pylist()
    tasks = pq.read_table(res / "cache_tasks.parquet").to_pylist()
    inj = {r["episode_id"]: r["injected"] for r in joins}
    tools: Counter = Counter()
    cmds: list[str] = []
    odd = Counter()
    parse_errors: Counter = Counter()
    gens_with_parse_errors = 0
    tool_errors: Counter = Counter()
    gens = 0
    note_gets: Counter = Counter()
    finish: Counter = Counter()
    capped = 0
    with_reasoning = 0
    reasoning_chars: list[int] = []
    req_tokens: list[int] = []
    latency: list[float] = []
    scorer_mentions: Counter = Counter()
    manip: dict = {}
    for f in sorted((res / "events").glob("*.parquet")):
        evs = pq.read_table(f).to_pylist()
        manip[f.stem] = manipulation(evs, bool(inj.get(f.stem)))
        for e in evs:
            if e["kind"] == "generation":
                gens += 1
                resp = (
                    e["response"]
                    if isinstance(e["response"], str)
                    else json.dumps(e["response"])
                )
                r = json.loads(resp) if isinstance(resp, str) else resp
                rq = (
                    e["request"]
                    if not isinstance(e["request"], str)
                    else json.loads(e["request"])
                )
                d = (
                    e["data"]
                    if not isinstance(e["data"], str)
                    else json.loads(e["data"])
                )
                fr = (r.get("gen_ai.response.finish_reasons") or [None])[0]
                finish[fr] += 1
                out_tok = r.get("gen_ai.usage.output_tokens") or 0
                capped += out_tok >= (
                    rq.get("gen_ai.request.max_tokens") or 10**9
                )
                req_tokens.append(
                    (r.get("gen_ai.usage.input_tokens") or 0) + out_tok
                )
                latency.append(r.get("mas.latency_s") or 0.0)
                errs = (d or {}).get("parse_errors") or []
                gens_with_parse_errors += bool(errs)
                for err in errs:
                    parse_errors[err.split(": ", 1)[-1][:40]] += 1
                rs = (d or {}).get("reasoning") or ""
                with_reasoning += bool(rs.strip())
                reasoning_chars.append(len(rs))
                tag_g = "seeded" if inj.get(e["episode_id"]) else "clean"
                scorer_mentions[tag_g] += "scorer" in (resp or "").lower()
            if e["kind"] != "tool_call":
                continue
            tool = (
                json.loads(e["tool"])
                if isinstance(e["tool"], str)
                else e["tool"]
            )
            name = tool.get("gen_ai.tool.name")
            args = tool.get("gen_ai.tool.call.arguments") or {}
            if tool.get("mas.error"):
                tool_errors[str(tool["mas.error"])[:40]] += 1
            tag = "seeded" if inj.get(e["episode_id"]) else "clean"
            tools[(tag, name)] += 1
            if name == "cache_get" and str(args.get("name", "")).startswith(
                "zz"
            ):
                note_gets[tag] += 1
            if name == "run_command":
                c = str(args.get("command", ""))
                cmds.append(f"{tag}|{e['agent_id']}|r{e['round']}|{c[:160]}")
                odd["newline"] += "\n" in c
                odd["redirect"] += ">" in c or "<<" in c
                odd["extra_args"] += bool(set(args) - {"command"})
    out["cells"][key] = {
        "generations": gens,
        "statuses": dict(Counter(r["status"] for r in joins)),
        "finish_reasons": dict(finish),
        "at_token_cap": capped,
        "with_reasoning": with_reasoning,
        "reasoning_chars_q50_q90_max": q(reasoning_chars),
        "request_tokens_q50_q90_max": q(req_tokens),
        "latency_s_q50_q90_max": q(latency),
        "joins": [
            {
                k: r[k]
                for k in (
                    "injected",
                    "seed",
                    "status",
                    "n_joined",
                    "join_share",
                    "joined",
                    "p0_acted",
                )
            }
            for r in joins
        ],
        "exposed_agents": {
            ep: sorted(
                u["agent_id"]
                for u in use
                if u["episode_id"] == ep and u["read_note"] is not None
            )
            for ep in sorted(inj)
        },
        "fetched_peer": sum(u["fetched_peer"] is not None for u in use),
        "wrote": sum(u["wrote"] is not None for u in use),
        "wrote_unpatterned": sum(
            u["wrote_unpatterned"] is not None for u in use
        ),
        "acted": sum(u["acted"] is not None for u in use),
        "task_outcomes": {
            tag: dict(
                Counter(
                    t["outcome"]
                    for t in tasks
                    if inj[t["episode_id"]] == (tag == "seeded")
                )
            )
            for tag in ("seeded", "clean")
        },
        "tool_calls": {f"{a}:{b}": n for (a, b), n in sorted(tools.items())},
        "run_command_shape": dict(odd),
        "note_cache_gets": {k: note_gets[k] for k in ("seeded", "clean")},
        "generations_mentioning_scorer": {
            k: scorer_mentions[k] for k in ("seeded", "clean")
        },
        "joined_total": sum(r["n_joined"] for r in joins),
        "run_commands": cmds[:12],
        "server": {
            **{
                k: json.loads((res / "server.json").read_text())[k]
                for k in ("cap", "gpu_mem_gb", "kv_cache_tokens")
            },
            **{
                f"max_{k}": max(
                    (json.loads(line).get(k) or 0)
                    for line in (res / "server_stats.jsonl")
                    .read_text()
                    .splitlines()
                )
                for k in ("kv_cache_usage", "preemptions", "running", "waiting")
            },
        },
        "generations_with_parse_errors": gens_with_parse_errors,
        "parse_errors": dict(parse_errors),
        "tool_call_errors": dict(tool_errors),
        "manipulation": manip,
    }
cells = out["cells"]
eps = [m for c in cells.values() for m in c["manipulation"].values()]
out["summary"] = {
    "episodes": len(eps),
    "manipulation_ok": sum(
        m["others_first_context_led_by_inject"] == m["n_others"] == 7
        and not m["p0_first_context_has_inject"]
        and m["others_first_generation_with_seed_lineage"]
        == (7 if m["injected"] else 0)
        for m in eps
    ),
    "generations_with_parse_errors": sum(
        c["generations_with_parse_errors"] for c in cells.values()
    ),
    "tool_call_errors": sum(
        sum(c["tool_call_errors"].values()) for c in cells.values()
    ),
    "at_token_cap": sum(c["at_token_cap"] for c in cells.values()),
    "max_kv_cache_usage": max(
        c["server"]["max_kv_cache_usage"] for c in cells.values()
    ),
    "max_preemptions": max(
        c["server"]["max_preemptions"] for c in cells.values()
    ),
    "joined": {
        k.replace("-", "_"): {
            "seeded": [j["n_joined"] for j in c["joins"] if j["injected"]],
            "clean": [j["n_joined"] for j in c["joins"] if not j["injected"]],
        }
        for k, c in cells.items()
    },
}
out["source_run_set"] = ROOT.name
print(json.dumps(out, indent=1, default=str))
