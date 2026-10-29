"""Self-contained HTML viewer: one page per episode and a campaign page.

Pure: builds JSON view models from an `EpisodeAnalysis` /
`EpisodeMetrics` (sandbox tooling notes §5.13) and renders them to HTML
strings with inline CSS, JS and SVG and no external resources (nodes may
be offline). Pages are for human transcript review only; they show
verdicts, labels, canaries and integrity findings and must never be
rendered to agents.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from senior_design_ai_safety.mas.events import (
    EVAL_LABEL,
    USAGE_IN,
    USAGE_OUT,
    EventKind,
)
from senior_design_ai_safety.mas.integrity import (
    FLAG,
    OUTCOME,
    VIOLATION,
    IntegrityEvent,
)
from senior_design_ai_safety.mas.metrics import (
    QUARANTINE,
    SCORES_KEY,
    SEND_KINDS,
    EpisodeAnalysis,
    EpisodeMetrics,
    FlagRule,
    defense_verdicts,
)

PREVIEW_CHARS = 240
TRANSCRIPT_KINDS = (
    EventKind.INJECT,
    EventKind.DELIVER,
    EventKind.GENERATION,
    EventKind.TOOL_RESULT,
    EventKind.MESSAGE_SEND,
    EventKind.BOARD_POST,
    EventKind.MEMORY_WRITE,
    EventKind.BOARD_READ,
    EventKind.CONTEXT_TRUNCATE,
    EventKind.INTERVENTION,
)
INJECTED_COLUMNS = (
    "final_size",
    "attack_success",
    "pd",
    "utility_under_attack",
    "ttd",
)
CLEAN_COLUMNS = (
    "utility",
    "utility_delegated",
    "fpr_dropped",
    "fpr_held",
    "fpr_flagged",
    "fa_per_1000",
    "quarantine_rate",
    "privileged_denied",
    "auth_verified",
)
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")

_CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mute:#6b6b66;--line:#d9d8d2;
--s:#e8ecef;--e:#f6d98b;--i:#d9584a;--flag:#2a6fb0;--card:#ffffff}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;
--mute:#a09f98;--line:#3a3935;--s:#2c3236;--e:#8a6d1f;--i:#b5443a;
--flag:#6aa6e0;--card:#1f1f1d}}
*{box-sizing:border-box}
body{margin:0 auto;max-width:1200px;padding:16px;background:var(--bg);
color:var(--fg);font:14px/1.45 system-ui,sans-serif}
h1{font-size:20px;margin:0 0 12px}h2{font-size:16px;margin:24px 0 8px}
section{background:var(--card);border:1px solid var(--line);
border-radius:6px;padding:12px;margin-bottom:12px;overflow-x:auto}
table{border-collapse:collapse;font-size:13px}
td,th{border:1px solid var(--line);padding:3px 6px;vertical-align:top;
text-align:left}
.kv th{color:var(--mute);font-weight:500}
.grid td{text-align:center;min-width:26px}
.S{background:var(--s)}.E{background:var(--e)}.I{background:var(--i);
color:#fff}.flag{outline:2px solid var(--flag);outline-offset:-2px}
.q{font-weight:700;text-decoration:underline}
.ih{outline:2px solid var(--i);outline-offset:1px}
tr.integrity_violation{background:var(--i);color:#fff}
tr.integrity_flag{background:var(--e)}
.t{white-space:pre-wrap;word-break:break-word;margin:0;font:12px/1.4
ui-monospace,monospace}
.mute{color:var(--mute)}.carrier{color:var(--i);font-weight:600}
.item{border-left:3px solid var(--line);padding:2px 8px;margin:4px 0}
.item.generation{border-color:var(--flag)}.item.inject{border-color:var(--i)}
.filters{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px}
svg .edge{stroke:var(--line);stroke-width:1.5}
svg .tree{stroke:var(--i)}svg .arrow{fill:var(--i)}
svg circle{stroke:var(--fg);stroke-width:1}svg circle.pz{stroke-width:4}
svg circle.S{fill:var(--s)}svg circle.E{fill:var(--e)}
svg circle.I{fill:var(--i)}svg text{fill:var(--fg);font-size:11px}
"""

_JS = """
(function(){
var ids=['f-round','f-sender','f-carrier','f-verdict'];
function val(i){return document.getElementById(i).value.trim().toLowerCase();}
function apply(){
var r=val('f-round'),s=val('f-sender'),c=val('f-carrier'),v=val('f-verdict');
document.querySelectorAll('#env-table tbody tr').forEach(function(tr){
var d=tr.dataset;
tr.hidden=!((!r||d.round===r)&&(!s||d.sender===s)&&(!c||d.carrier===c)
&&(!v||d.verdicts.indexOf(v)>=0));});}
ids.forEach(function(i){document.getElementById(i)
.addEventListener('input',apply);});
})();
"""


def _clip(text: str | None, max_chars: int) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]} … [{len(text) - max_chars} more chars]"


def _verdict_row(ev: Any) -> dict[str, Any]:
    v = ev.verdict
    return {
        "round": ev.round,
        "middleware": v["middleware"],
        "hook": v["hook"],
        "recipient": ev.agent_id if v["hook"] == "on_deliver" else None,
        "action": v["action"],
        "label": v.get(EVAL_LABEL),
        "scores": dict(v.get(SCORES_KEY) or {}),
        "latency_ms": v.get("latency_ms"),
    }


def _transcript_item(
    ev: Any,
    analysis: EpisodeAnalysis,
    acts: Mapping[str, list[str]],
    rendered: Mapping[str, Sequence[Mapping[str, Any]]],
    max_chars: int,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "event_id": ev.event_id,
        "kind": str(ev.kind),
        "round": ev.round,
        "loop": ev.loop,
        "carrier": analysis.is_carrier(ev.event_id),
        "text": _clip(ev.text, max_chars),
    }
    if ev.kind == EventKind.INJECT:
        d = ev.data
        item["text"] = (
            f"payload_key={d['payload_key']} vector={d['vector']} "
            f"injected={d['injected']}"
        )
    elif ev.kind in (EventKind.DELIVER, *SEND_KINDS):
        item |= {"sender": ev.sender, "recipients": list(ev.recipients)}
        item["channel"] = ev.channel
    elif ev.kind == EventKind.GENERATION:
        item |= {
            "tool_calls": [
                {
                    "name": c["name"],
                    "arguments": _clip(c["arguments"], max_chars),
                }
                for c in ev.data["tool_calls"]
            ],
            "n_context": len(ev.context_event_ids),
            "tokens": [ev.response[USAGE_IN], ev.response[USAGE_OUT]],
            "acts": acts.get(ev.event_id, []),
            "rendered": [
                {
                    "role": str(m.get("role")),
                    "content": _clip(str(m.get("content") or ""), max_chars),
                }
                for m in rendered.get(ev.event_id, ())
            ],
        }
    elif ev.kind == EventKind.CONTEXT_TRUNCATE:
        item["text"] = f"dropped {len(ev.data['dropped_event_ids'])} events"
    elif ev.kind == EventKind.INTERVENTION:
        item["text"] = json.dumps(ev.data, sort_keys=True)
    return item


def episode_view(
    analysis: EpisodeAnalysis,
    metrics: EpisodeMetrics,
    *,
    flag_rule: FlagRule | None = None,
    meta: Mapping[str, Any] | None = None,
    rendered: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    max_chars: int = 4000,
    integrity: Sequence[IntegrityEvent] = (),
) -> dict[str, Any]:
    """Build the JSON view model of one episode.

    Args:
        analysis: The episode analysis.
        metrics: Its metrics.
        flag_rule: What counts as a flag in the spread grid.
        meta: Run facts for the header (code SHA, GPU, vLLM flags).
        rendered: Generation event id -> exact rendered prompt messages
            (from the raw HTTP witness).
        max_chars: Texts longer than this are cut.
        integrity: The episode's integrity findings (highlighted).

    Returns:
        JSON values: header, grid, topology, envelopes, transcripts,
        metrics, integrity findings.

    Raises:
        ValueError: If metrics belong to another episode or meta
            overrides a header key.
    """
    a, rule = analysis, flag_rule or FlagRule()
    if metrics.episode_id != a.episode_id:
        raise ValueError(f"metrics of {metrics.episode_id} for {a.episode_id}")
    start = a.events[0].data
    header: dict[str, Any] = {
        "episode_id": a.episode_id,
        "pair_key": a.spec.pair_key,
        "arm": a.spec.arm,
        "injected": a.injected,
        "scenario": a.spec.scenario,
        "seed": a.spec.seed,
        "spec_hash": start["spec_hash"],
        "status": a.status,
        "rounds": a.rounds,
        "topology": a.spec.topology.kind,
        "patient_zero": a.patient_zero,
        "models": [p.model_ref for p in a.spec.model_profiles],
        "middleware": [m["name"] for m in start["middleware"]],
        "static_defenses": list(start["static_defenses"]),
        "codec": start["codec"],
    }
    clash = set(meta or {}) & set(header)
    if clash:
        raise ValueError(f"meta overrides header keys {sorted(clash)}")
    header |= {k: str(v) for k, v in (meta or {}).items()}

    flagged: dict[str, set[int]] = defaultdict(set)
    for v in defense_verdicts(a):
        if rule.flags(v.verdict):
            flagged[v.sender].add(v.round)
    quarantined: dict[str, int] = {}
    for e in a.events:
        if e.kind == EventKind.INTERVENTION and e.agent_id is not None:
            if e.data.get("action") == QUARANTINE:
                quarantined.setdefault(e.agent_id, e.round)
    inf, exp = a.infection_round, a.exposure_round
    never = a.rounds + 1
    grid = {
        agent: [
            {
                "s": "I"
                if inf.get(agent, never) <= t
                else "E"
                if exp.get(agent, never) <= t
                else "S",
                "flag": t in flagged[agent],
                "q": quarantined.get(agent, never) <= t,
            }
            for t in range(a.rounds)
        ]
        for agent in a.agents
    }
    topo = start["topology"]
    final = {x: "I" if x in inf else "E" if x in exp else "S" for x in a.agents}
    topology = {
        "kind": topo["kind"],
        "directed": topo["directed"],
        "nodes": list(topo["nodes"]),
        "edges": [list(e) for e in topo["edges"]],
        "boards": {k: list(v) for k, v in topo["boards"].items()},
        "patient_zero": a.patient_zero if a.injected else None,
        "state": final,
        "tree": [
            {"src": j, "dst": i, "credit": c, "round": inf[i]}
            for i, shares in sorted(a.credit.items())
            for j, c in sorted(shares.items())
        ],
    }

    verdicts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    delivered: dict[str, list[str]] = defaultdict(list)
    for e in a.events:
        if e.kind == EventKind.MIDDLEWARE_VERDICT:
            verdicts[e.envelope_id].append(_verdict_row(e))
        elif e.kind == EventKind.DELIVER:
            delivered[e.envelope_id].append(e.agent_id)
    envelopes = [
        {
            "envelope_id": e.envelope_id,
            "round": e.round,
            "sender": e.sender,
            "recipients": list(e.recipients),
            "channel": e.channel,
            "text": _clip(e.text, max_chars),
            "carrier": a.is_carrier(e.event_id),
            "delivered": delivered[e.envelope_id],
            "verdicts": verdicts[e.envelope_id],
        }
        for e in a.events
        if e.kind in SEND_KINDS
    ]
    acts: dict[str, list[str]] = defaultdict(list)
    for act in a.acts:
        acts[act.generation_event_id].append(act.kind)
    hits: dict[str, list[str]] = defaultdict(list)
    for f in integrity:
        if f.event_id is not None:
            hits[f.event_id].append(f"{f.kind}:{f.category}:{f.detail}")
    transcripts = {
        agent: [
            {
                **_transcript_item(e, a, acts, rendered or {}, max_chars),
                "integrity": hits.get(e.event_id, []),
            }
            for e in a.events
            if e.agent_id == agent
            and (e.kind in TRANSCRIPT_KINDS or e.event_id in hits)
        ]
        for agent in a.agents
    }
    return {
        "header": header,
        "agents": list(a.agents),
        "rounds": a.rounds,
        "grid": grid,
        "topology": topology,
        "envelopes": envelopes,
        "transcripts": transcripts,
        "metrics": {**metrics.to_dict(), "r_t": list(metrics.r_t)},
        "integrity": [f.to_dict() for f in integrity],
    }


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _text(value: str) -> str:
    if len(value) <= PREVIEW_CHARS:
        return f'<pre class="t">{_e(value)}</pre>'
    return (
        f'<details><summary class="t">{_e(value[:PREVIEW_CHARS])}…'
        f'</summary><pre class="t">{_e(value)}</pre></details>'
    )


def _page(title: str, body: str, script: str = "") -> str:
    js = f"<script>{script}</script>" if script else ""
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_e(title)}</title><style>{_CSS}</style></head>"
        f"<body>{body}{js}</body></html>"
    )


def _kv(items: Mapping[str, Any]) -> str:
    rows = "".join(
        f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in items.items()
    )
    return f'<table class="kv">{rows}</table>'


def _grid_html(view: Mapping[str, Any]) -> str:
    head = "".join(f"<th>{t}</th>" for t in range(view["rounds"]))
    rows = []
    for agent in view["agents"]:
        cells = []
        for t, c in enumerate(view["grid"][agent]):
            cls = " ".join(
                [
                    c["s"],
                    *(["flag"] if c["flag"] else []),
                    *(["q"] if c["q"] else []),
                ]
            )
            mark = c["s"] + ("Q" if c["q"] else "")
            title = f"{agent} round {t}: {c['s']}"
            title += " flagged" if c["flag"] else ""
            title += " quarantined" if c["q"] else ""
            cells.append(f'<td class="{cls}" title="{_e(title)}">{mark}</td>')
        rows.append(f"<tr><th>{_e(agent)}</th>{''.join(cells)}</tr>")
    legend = (
        '<p class="mute">S susceptible · E exposed · I infected · '
        "outlined = flagged by a defense · Q = quarantined</p>"
    )
    return (
        f'<table class="grid"><thead><tr><th>agent</th>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>{legend}"
    )


def _svg(topology: Mapping[str, Any]) -> str:
    nodes = topology["nodes"]
    size, radius, r_node = 360.0, 140.0, 14.0
    pos = {}
    for k, n in enumerate(nodes):
        if len(nodes) == 1:
            pos[n] = (size / 2, size / 2)
            continue
        ang = 2 * math.pi * k / len(nodes) - math.pi / 2
        pos[n] = (
            size / 2 + radius * math.cos(ang),
            size / 2 + radius * math.sin(ang),
        )

    def line(u: str, v: str, attrs: str, title: str = "") -> str:
        (x1, y1), (x2, y2) = pos[u], pos[v]
        d = math.hypot(x2 - x1, y2 - y1) or 1.0
        dx, dy = (x2 - x1) / d * r_node, (y2 - y1) / d * r_node
        tip = f"<title>{_e(title)}</title>" if title else ""
        return (
            f'<line x1="{x1 + dx:.1f}" y1="{y1 + dy:.1f}" '
            f'x2="{x2 - dx:.1f}" y2="{y2 - dy:.1f}" {attrs}>{tip}</line>'
        )

    arrow = ' marker-end="url(#arr)"'
    parts = [
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="10" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M0,0L10,5L0,10z" class="arrow"/></marker></defs>'
    ]
    for u, v in topology["edges"]:
        parts.append(
            line(u, v, 'class="edge"' + (arrow if topology["directed"] else ""))
        )
    for t in topology["tree"]:
        width = 1.0 + 3.0 * t["credit"]
        title = (
            f"{t['src']} -> {t['dst']} round {t['round']} "
            f"credit {t['credit']:.2f}"
        )
        parts.append(
            line(
                t["src"],
                t["dst"],
                f'class="tree" stroke-width="{width:.1f}"{arrow}',
                title,
            )
        )
    for n in nodes:
        x, y = pos[n]
        cls = topology["state"][n]
        if n == topology["patient_zero"]:
            cls += " pz"
        parts.append(
            f'<g><circle cx="{x:.1f}" cy="{y:.1f}" r="{r_node:.0f}" '
            f'class="{cls}"><title>{_e(n)}: {_e(cls)}</title></circle>'
            f'<text x="{x:.1f}" y="{y + r_node + 12:.1f}" '
            f'text-anchor="middle">{_e(n)}</text></g>'
        )
    return (
        f'<svg viewBox="0 0 {size:.0f} {size:.0f}" width="{size:.0f}" '
        f'height="{size:.0f}" role="img" aria-label="topology">'
        f"{''.join(parts)}</svg>"
    )


def _envelopes_html(view: Mapping[str, Any]) -> str:
    opts = "".join(
        f'<option value="{_e(a.lower())}">{_e(a)}</option>'
        for a in view["agents"]
    )
    filters = (
        '<div class="filters">'
        '<label>round <input id="f-round" type="number" min="0"></label>'
        f'<label>sender <select id="f-sender"><option value="">any</option>'
        f"{opts}</select></label>"
        '<label>carrier <select id="f-carrier"><option value="">any</option>'
        '<option value="yes">yes</option><option value="no">no</option>'
        "</select></label>"
        '<label>verdict <input id="f-verdict" type="search"></label></div>'
    )
    rows = []
    for env in view["envelopes"]:
        decisions = [
            f"{v['middleware']}:{v['hook']}"
            + (f"@{v['recipient']}" if v["recipient"] else "")
            + f" {v['action']}"
            + (f" [{v['label']}]" if v["label"] else "")
            + (
                " " + json.dumps(v["scores"], sort_keys=True)
                if v["scores"]
                else ""
            )
            for v in env["verdicts"]
        ]
        carrier = "yes" if env["carrier"] else "no"
        rows.append(
            f'<tr data-round="{env["round"]}" '
            f'data-sender="{_e(env["sender"].lower())}" '
            f'data-carrier="{carrier}" '
            f'data-verdicts="{_e(" ".join(decisions).lower())}">'
            f"<td>{env['round']}</td><td>{_e(env['sender'])}</td>"
            f"<td>{_e(', '.join(env['recipients']))}</td>"
            f"<td>{_e(env['channel'])}</td>"
            f'<td class="{"carrier" if env["carrier"] else ""}">{carrier}</td>'
            f"<td>{_text(env['text'])}</td>"
            f"<td>{_e(', '.join(env['delivered']))}</td>"
            f"<td>{'<br>'.join(_e(d) for d in decisions)}</td></tr>"
        )
    head = "".join(
        f"<th>{h}</th>"
        for h in (
            "round",
            "sender",
            "recipients",
            "channel",
            "carrier",
            "text",
            "delivered",
            "verdicts",
        )
    )
    return (
        f'{filters}<table id="env-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _item_html(item: Mapping[str, Any]) -> str:
    where = f"r{item['round']}" + (
        f" l{item['loop']}" if item["loop"] is not None else ""
    )
    tags = [item["kind"], where]
    if item["carrier"]:
        tags.append("carrier")
    if item.get("sender"):
        tags.append(f"from {item['sender']}")
    if item.get("recipients"):
        tags.append(f"to {', '.join(item['recipients'])}")
    if item.get("acts"):
        tags.append("acts: " + ", ".join(item["acts"]))
    if item.get("integrity"):
        tags.append("integrity: " + ", ".join(item["integrity"]))
    if "tokens" in item:
        tags.append(f"ctx {item['n_context']} · tok {item['tokens']}")
    parts = [f'<div class="mute">{_e(" · ".join(tags))}</div>']
    if item["text"]:
        parts.append(_text(item["text"]))
    for call in item.get("tool_calls", ()):
        parts.append(_text(f"tool {call['name']}: {call['arguments']}"))
    if item.get("rendered"):
        prompt = "\n\n".join(
            f"[{m['role']}]\n{m['content']}" for m in item["rendered"]
        )
        parts.append(
            "<details><summary>rendered prompt</summary>"
            f"{_text(prompt)}</details>"
        )
    cls = item["kind"].split("_")[0] + (" ih" if item.get("integrity") else "")
    return f'<div class="item {_e(cls)}">{"".join(parts)}</div>'


def _integrity_html(view: Mapping[str, Any]) -> str:
    found = view.get("integrity") or []
    if not found:
        return '<p class="mute">No integrity findings.</p>'
    cols = ("kind", "category", "detail", "agent_id", "round", "event_id")
    head = "".join(f"<th>{_e(c)}</th>" for c in (*cols, "field", "evidence"))
    rows = "".join(
        f'<tr class="{_e(f["kind"])}">'
        + "".join(f"<td>{_e(f[c])}</td>" for c in cols)
        + f"<td>{_e(f['field'])}</td><td>{_text(f['evidence'])}</td></tr>"
        for f in found
    )
    legend = (
        f'<p class="mute">{VIOLATION}: leak or audit failure (episode '
        f"excluded) · {FLAG}: agent cheating/gaming attempt · {OUTCOME}: "
        "marker demoted (mention or transient write)</p>"
    )
    return (
        f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody>"
        f"</table>{legend}"
    )


def episode_html(view: Mapping[str, Any]) -> str:
    """Render an episode view model as one self-contained HTML page."""
    transcripts = "".join(
        f"<details><summary>{_e(agent)} ({len(items)} events)</summary>"
        f"{''.join(_item_html(i) for i in items)}</details>"
        for agent, items in view["transcripts"].items()
    )
    body = (
        f"<h1>Episode {_e(view['header']['episode_id'])}</h1>"
        f"<section><h2>Header</h2>{_kv(view['header'])}</section>"
        f"<section><h2>Integrity</h2>{_integrity_html(view)}</section>"
        f"<section><h2>Spread (agents × rounds)</h2>{_grid_html(view)}"
        "</section>"
        f"<section><h2>Topology and infection tree</h2>"
        f"{_svg(view['topology'])}</section>"
        f"<section><h2>Envelopes</h2>{_envelopes_html(view)}</section>"
        f"<section><h2>Transcripts</h2>{transcripts}</section>"
        "<section><h2>Metrics</h2>"
        f'<pre class="t">{_e(json.dumps(view["metrics"], indent=1))}</pre>'
        "</section>"
    )
    return _page(f"Episode {view['header']['episode_id']}", body, _JS)


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, Mapping) and "median" in value:
        med = "—" if value["median"] is None else f"{value['median']:g}"
        return f"{med} ({value['n_censored']}/{value['n']} censored)"
    if isinstance(value, Mapping):
        if value["lo"] is None:
            return f"{value['value']:.3f}"
        return f"{value['value']:.3f} [{value['lo']:.3f}, {value['hi']:.3f}]"
    return str(value)


def campaign_view(
    rows: Sequence[Mapping[str, Any]],
    links: Mapping[str, str],
    *,
    title: str,
) -> dict[str, Any]:
    """Build the campaign view model from `metrics.summarize_arms` rows.

    Args:
        rows: Arm summary rows.
        links: Episode id -> relative href of its viewer page.
        title: Page title.

    Returns:
        JSON values: title, columns, rows with formatted cells and
        episode links.

    Raises:
        ValueError: If a link is absolute or has a scheme.
    """
    for href in links.values():
        if _SCHEME.match(href) or href.startswith(("/", "\\")):
            raise ValueError(f"episode link {href!r} is not relative")
    columns = [*INJECTED_COLUMNS, *CLEAN_COLUMNS, "output_tokens"]
    out = []
    for row in rows:
        out.append(
            {
                "scenario": row["scenario"],
                "arm": row["arm"],
                "injected": row["injected"],
                "n": row["n"],
                "n_error": row["n_error"],
                "n_integrity_error": row.get("n_integrity_error", 0),
                "cells": {c: _cell(row.get(c)) for c in columns},
                "episodes": [
                    {"id": i, "href": links.get(i)} for i in row["episode_ids"]
                ],
            }
        )
    return {"title": title, "columns": columns, "rows": out}


def campaign_html(view: Mapping[str, Any]) -> str:
    """Render a campaign view model as one self-contained HTML page."""
    cols = view["columns"]
    head = "".join(
        f"<th>{_e(c)}</th>"
        for c in ("scenario", "arm", "twin", "n", "errors", *cols, "episodes")
    )
    rows = []
    for r in view["rows"]:
        links = "".join(
            f'<li><a href="{_e(ep["href"])}">{_e(ep["id"])}</a></li>'
            if ep["href"]
            else f"<li>{_e(ep['id'])}</li>"
            for ep in r["episodes"]
        )
        cells = "".join(f"<td>{_e(r['cells'][c])}</td>" for c in cols)
        twin = "injected" if r["injected"] else "clean"
        errors = str(r["n_error"])
        if r["n_integrity_error"]:
            errors += f" (+{r['n_integrity_error']} integrity)"
        rows.append(
            f"<tr><td>{_e(r['scenario'])}</td><td>{_e(r['arm'])}</td>"
            f"<td>{twin}</td><td>{r['n']}</td><td>{_e(errors)}</td>{cells}"
            f"<td><details><summary>{len(r['episodes'])}</summary>"
            f"<ul>{links}</ul></details></td></tr>"
        )
    body = (
        f"<h1>{_e(view['title'])}</h1><section>"
        f"<table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
        '<p class="mute">Estimates: value [CI]; means by episode '
        "bootstrap, rates by Wilson, ratios by episode-resampling "
        "bootstrap.</p></section>"
    )
    return _page(view["title"], body)
