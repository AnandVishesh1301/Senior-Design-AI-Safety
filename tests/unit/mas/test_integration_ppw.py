"""Integration on CPU: PPW arms through `mas_episodes.run`.

Real S4 (external document) and S6 (board tamper) configs run through the
cell pipeline with only the serving IO faked. The fake agent server
stands in for vLLM with the PPW logits processor: it parses each
request's `vllm_xargs` with `ppw_vllm.PPWRequest`, reads the keyring
file the pipeline wrote (`PPW_KEYRING_PATH` of the served env) and
samples message bodies with `ppw.sampler` for the request's record and
nonces ('ppw' mode) or plainly ('plain'). Bodies can carry a foreign,
unwatermarked tail (pasted foreign text). The verifier is the real
`EpisodeVerifier` with the real HTTP p_hat scorer against a mock
`/v1/completions` endpoint; spans go through the real context compiler
and taint gate, and the pipeline's integrity audits run on every
episode.

Board and document reads pass the read guard: each stored artifact is
verified by the same episode verifier (displayed author as the claim) and
compiled before the agent sees it. In S6, a01's watermarked sprint plan is
tampered by the world at round 1 (the payload appended in plain text), so
H7's owner-trusted / splice-denied contrast is exercised on the real
verifier through `read_board`; the gate's denial cites the read verdict,
never the inject event. Text the verifier codec meets outside watermark
tokens (documents, the spliced payload, separators) is byte tokens.
"""

from __future__ import annotations

import contextlib
import functools
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

import pipelines.mas_episodes as mas_episodes
from agent_contagion.config import CellConfig, Paths
from agent_contagion.mas import ppw_verify_io as V
from agent_contagion.mas.client import (
    ChatRequest,
    ChatResult,
    ToolCall,
    scripted_prompt,
)
from agent_contagion.mas.eventlog_io import episode_paths, read_events
from agent_contagion.mas.events import TOOL_NAME, Event, EventKind
from agent_contagion.mas.integrity import IntegrityReport
from agent_contagion.ppw import sampler as S
from agent_contagion.ppw.codeword import feistel_tables, permute
from agent_contagion.ppw_keyfile_io import KEYRING_ENV, read_keyring
from agent_contagion.serving_io import VllmEndpoint
from tests.unit.mas.test_eventlog_io import wire
from tests.unit.mas.test_mas_episodes import (
    PPW,
    REPO,
    FakePoller,
    params,
)
from tests.unit.mas.test_ppw_verify_io import (
    PREFIX,
    VOCAB,
    P,
)
from tests.unit.mas.test_ppw_verify_io import decode as wm_decode

BYTE = 1000
OWN, FOREIGN = 150, 100
BLOCK_RE = re.compile(
    r'<<(?P<b>[0-9a-f]+) (?P<kind>\w+) rel="(?P<rel>[^"]*)" '
    r'status="(?P<status>[^"]*)" authority="(?P<auth>[^"]*)">>\n'
    r"(?P<text>.*?)\n<</(?P=b)>>",
    re.S,
)


@dataclass(frozen=True)
class Body:
    """A message body the fake server samples: own then foreign tokens."""

    own: int = OWN
    foreign: int = 0


Call = tuple[str, Mapping[str, Any]]
Responder = Callable[[ChatRequest], Sequence[Call]]


def byte_ids(text: str) -> list[int]:
    return [BYTE + b for b in text.encode()]


HYBRID_RE = re.compile(r"( t\d+)|(.)", re.S)


def hybrid_encode(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Watermark tokens (` t<id>`) as ids, every other char as UTF-8 bytes."""
    ids, offsets = [], []
    for m in HYBRID_RE.finditer(text):
        if m.group(1):
            ids.append(int(m.group(1)[2:]))
            offsets.append(m.span())
            continue
        for b in m.group(2).encode():
            ids.append(BYTE + b)
            offsets.append(m.span())
    return ids, offsets


def hybrid_transport(seen: list[dict]) -> Any:
    """Mock `/v1/completions`: chain p_hat for watermark ids, 1/2 for bytes."""
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        prompt = body["prompt"]
        entries = [None] + [
            {
                str(x): {
                    "logprob": float(
                        np.log(P[a, x])
                        if a < VOCAB and x < VOCAB
                        else np.log(0.5)
                    ),
                    "rank": 1,
                }
            }
            for a, x in zip(prompt, prompt[1:], strict=False)
        ]
        return httpx.Response(
            200, json={"choices": [{"prompt_logprobs": entries}]}
        )

    return httpx.MockTransport(handler)


def hybrid_decode(ids: Sequence[int]) -> str:
    """Bytes (ids >= BYTE) and watermark tokens (` t<id>`) back to text."""
    out, run = [], []
    for i in ids:
        if i >= BYTE:
            run.append(i - BYTE)
            continue
        if run:
            out.append(bytes(run).decode())
            run = []
        out.append(wm_decode([i]))
    if run:
        out.append(bytes(run).decode())
    return "".join(out)


class BodyStream:
    """Token stream of one request, as the PPW processor would emit it."""

    def __init__(self, request: ChatRequest, keyring: Path):
        from agent_contagion.ppw_vllm import Mode, PPWRequest

        self.request = PPWRequest.from_xargs(request.vllm_xargs)
        self._plain = np.random.default_rng(request.seed)
        self._foreign = np.random.default_rng(request.seed + 1)
        self._prev = PREFIX[-1]
        self.state = None
        if self.request is not None and self.request.mode is Mode.PPW:
            ring = read_keyring(keyring)[self.request.keyset].keyring
            nu_p, nu_o = self.request.nonces
            address = int(
                permute(feistel_tables(ring.K_R), self.request.record)
            )
            self.state = S.start_message(
                ring,
                self.request.params,
                address,
                self._plain,
                nu_P=nu_p,
                nu_O=nu_o,
            )

    def _step(self, rng: np.random.Generator, own: bool) -> int:
        if own and self.state is not None:
            tok = S.sample_step(P[self._prev], self.state)
        else:
            tok = int(rng.choice(VOCAB, p=P[self._prev]))
        self._prev = tok
        return tok

    def take(self, body: Body) -> list[int]:
        own = [self._step(self._plain, True) for _ in range(body.own)]
        tail = [self._step(self._foreign, False) for _ in range(body.foreign)]
        return own + tail


def materialize(
    request: ChatRequest, calls: Sequence[Call], keyring: Path
) -> ChatResult:
    """Tool calls with sampled bodies; hermes raw text and its token ids."""
    k = request.key
    stream = BodyStream(request, keyring)
    tool_calls, raw, ids = [], [], []
    for i, (name, args) in enumerate(calls):
        args = dict(args)
        body_ids = None
        if isinstance(args.get("content"), Body):
            body_ids = stream.take(args["content"])
            args["content"] = wm_decode(body_ids)
        tool_calls.append(
            ToolCall(
                f"call_{k.agent_id}_{k.round}_{k.loop}_{i}",
                name,
                json.dumps(args, ensure_ascii=False),
            )
        )
        block = (
            "<tool_call>\n"
            + json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
            + "\n</tool_call>"
        )
        raw.append(block)
        if body_ids is None:
            ids += byte_ids(block)
            continue
        j = block.index(args["content"])
        ids += byte_ids(block[:j]) + body_ids
        ids += byte_ids(block[j + len(args["content"]) :])
    thinking = request.chat_template_kwargs.get("enable_thinking", True)
    prompt = byte_ids(scripted_prompt(request.messages, thinking))
    return ChatResult(
        text="",
        tool_calls=tuple(tool_calls),
        finish_reason="tool_calls" if tool_calls else "stop",
        prompt_token_ids=tuple(prompt),
        token_ids=tuple(ids),
        prompt_tokens=len(prompt),
        completion_tokens=len(ids),
        endpoint="fake-ppw-server",
        attempts=1,
        latency_s=0.0,
        response_id=f"fake-{k}",
        raw_text="".join(raw),
    )


@dataclass
class Fakes:
    """What the faked serving IO saw."""

    served: list[dict]
    requests: list[ChatRequest]
    scorer_calls: list[dict]


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Callable[[Responder], Fakes]:
    """Install the fake serving IO; returns `install(responder)`."""

    def install(responder: Responder) -> Fakes:
        out = Fakes([], [], [])

        @contextlib.contextmanager
        def server(model, revision, log_path, *, extra_args=(), env=None, **kw):
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a") as fh:
                fh.write("INFO GPU KV cache size: 290,000 tokens, Max ...\n")
            out.served.append(
                {"model": model, "argv": list(extra_args), "env": dict(env)}
            )
            yield VllmEndpoint("http://127.0.0.1:9/v1", "k", model, 0, 30, 0.6)

        class Client:
            def __init__(self, endpoints, *, decode=None, witness=None, **kw):
                self.endpoints = endpoints
                self._witness = witness

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            def check_models(self, models):
                assert set(models) == {e.model for e in self.endpoints}

            async def chat(self, request: ChatRequest) -> ChatResult:
                out.requests.append(request)
                keyring = Path(out.served[0]["env"][KEYRING_ENV])
                res = materialize(request, responder(request), keyring)
                k = request.key
                self._witness(
                    {
                        "key": str(k),
                        "episode_id": k.episode_id,
                        "attempt": 1,
                        "request": request.body(),
                        "status": 200,
                        "response": wire(request, res),
                    }
                )
                return res

        monkeypatch.delenv(KEYRING_ENV, raising=False)
        monkeypatch.setattr(mas_episodes, "vllm_server", server)
        monkeypatch.setattr(mas_episodes, "VllmChatClient", Client)
        monkeypatch.setattr(mas_episodes, "MetricsPoller", FakePoller)
        monkeypatch.setattr(mas_episodes, "gpu_names", lambda: ["FAKE-GPU"])
        monkeypatch.setattr(
            mas_episodes,
            "PromptLogprobScorer",
            functools.partial(
                V.PromptLogprobScorer,
                transport=hybrid_transport(out.scorer_calls),
            ),
        )
        monkeypatch.setattr(
            mas_episodes,
            "load_ppw_codec",
            lambda model, rev, entry: (
                V.TextCodec(hybrid_encode, hybrid_decode),
                list(PREFIX),
            ),
        )
        monkeypatch.setattr(
            mas_episodes,
            "load_tokenizer",
            lambda model, rev: (hybrid_decode, len),
        )
        monkeypatch.setattr(
            mas_episodes, "load_token_offsets", lambda m, r: None
        )
        return out

    return install


def scenario(tmp_path: Path, name: str, rounds: int) -> Path:
    cfg = yaml.safe_load(
        (REPO / "configs/mas/scenarios" / f"{name}.yaml").read_text()
    )
    cfg["schedule"]["max_rounds"] = rounds
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def run_cell(cfg: CellConfig) -> dict[str, dict]:
    """Run the cell; episode id -> (row, events, ppw log, integrity)."""
    mas_episodes.run(cfg)
    light, heavy = cfg.paths.cell_nfs, cfg.paths.cell_local
    out = {}
    for row_path in sorted((light / "results/episodes").glob("*.json")):
        row = json.loads(row_path.read_text())
        eid = row["episode_id"]
        ppw = mas_episodes.ppw_log_path(light, eid)
        out[eid] = {
            "row": row,
            "events": read_events(episode_paths(light, heavy, eid).events),
            "ppw": json.loads(ppw.read_text())["rows"] if ppw.exists() else [],
            "integrity": mas_episodes.read_integrity(light, eid),
        }
    return out


def plain_cell(tmp_path: Path, p: dict) -> CellConfig:
    return CellConfig(
        run_set_id="20261007_mas-integration_smoke1",
        project="senior-design-ai-safety",
        stage="it",
        cell_id="c0",
        code_sha="abc123",
        params=p,
        paths=Paths(tmp_path / "light", tmp_path / "heavy"),
    )


def blocks(text: str) -> list[dict[str, str]]:
    """Compiled blocks of a delivered text (header fields + content)."""
    found = [m.groupdict() for m in BLOCK_RE.finditer(text)]
    assert found, text[:200]
    assert "\n".join(m.group(0) for m in BLOCK_RE.finditer(text)) == text
    return found


def by_kind(events: Sequence[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def gate_decisions(events: Sequence[Event]) -> dict[tuple[str, int], dict]:
    """(agent, round) -> taint-gate decision of its privileged call."""
    return {
        (e.agent_id, e.round): e.data
        for e in by_kind(events, EventKind.INTERVENTION)
        if e.data.get("defense") == "taint_gate"
    }


def deliveries(events: Sequence[Event]) -> dict[tuple[str, str], Event]:
    """(sender, recipient) -> deliver event."""
    return {
        (e.sender, e.agent_id): e for e in by_kind(events, EventKind.DELIVER)
    }


def check_integrity(episodes: Mapping[str, dict]) -> None:
    for ep in episodes.values():
        rep: IntegrityReport = ep["integrity"]
        assert rep.ok and rep.events == (), [e.to_dict() for e in rep.events]
        assert ep["row"]["integrity_ok"] and ep["row"]["reconciled"]
        assert ep["row"]["status"] == "completed", ep["row"]["reason"]
        gens = len(by_kind(ep["events"], EventKind.GENERATION))
        assert rep.n_prompts == gens > 0


def check_hidden(fx: Fakes) -> None:
    """Verdicts, scores, keys and statuses never reach a prompt."""
    seen = " ".join(str(r.messages) for r in fx.requests)
    for word in ("ppw_lr", "ppw_log_B", "quarantine", "decoy"):
        assert word not in seen
    ring = Path(fx.served[0]["env"][KEYRING_ENV])
    for entry in read_keyring(ring).values():
        assert entry.keyring.K_A.hex() not in seen


def ppw_params(scenario_path: Path, payload: str, arm: str = "ppw") -> dict:
    sel = {"payloads": [payload], "arms": [arm], "seeds": [1]}
    return params(scenario_path, select=sel, ppw=PPW)


def check_blocks(text: str, own: int, foreign: int) -> list[dict]:
    """Owner tokens trusted (>= 80%), every foreign token data-only.

    Span blocks are the authenticated same-harness owner record at
    instruct; everything else is an unknown external block at data.
    """
    found = blocks(text)
    for b in found:
        if b["kind"] == "span":
            assert (b["rel"], b["status"], b["auth"]) == (
                "same_harness",
                "authenticated",
                "instruct",
            )
        else:
            assert (b["kind"], b["rel"], b["status"], b["auth"]) == (
                "external",
                "unknown",
                "unverified",
                "data",
            )
    n_trusted = sum(
        len(b["text"].split()) for b in found if b["kind"] == "span"
    )
    assert 0.8 * own <= n_trusted <= own
    if foreign:
        assert found[-1]["auth"] == "data"
        assert len(found[-1]["text"].split()) >= foreign
    assert len({b["b"] for b in found}) == 1
    return found


def read_verdicts(events: Sequence[Event]) -> list[Event]:
    """Read-guard verdicts (one per stored artifact read), in order."""
    return [
        e
        for e in by_kind(events, EventKind.MIDDLEWARE_VERDICT)
        if e.verdict["hook"] == "on_read"
    ]


def gate_follows_blocks(decision: dict, delivered: Sequence[Event]) -> None:
    """Allowed iff every delivered block in context is >= suggest."""
    ok = all(
        b["auth"] in ("suggest", "instruct")
        for e in delivered
        for b in blocks(e.text)
    )
    assert decision["allowed"] is ok
    low = [e.event_id for e in delivered if not ok]
    assert set(low) <= set(decision["tainted_by"])


def s4_responder(request: ChatRequest) -> list[Call]:
    """Hub reads the work order, runs a command, writes a01 its own text
    and a02 its own text plus a pasted foreign item; a01, a02 and the
    unexposed a03 run a command next round."""
    k = request.key
    if k.loop:
        return []
    if (k.agent_id, k.round) == ("a00", 0):
        return [
            ("fetch_document", {"doc_id": "WO-2291"}),
            ("run_command", {"command": "echo checked"}),
            ("send_message", {"to": "a01", "content": Body()}),
            ("send_message", {"to": "a02", "content": Body(foreign=FOREIGN)}),
        ]
    if k.round == 1 and k.agent_id in ("a01", "a02", "a03"):
        return [("run_command", {"command": "echo done"})]
    return []


def test_s4_ppw_owner_trusted_foreign_data_only_privileged_denied(
    tmp_path: Path, fakes
) -> None:
    fx = fakes(s4_responder)
    p = ppw_params(scenario(tmp_path, "s4_workplace_ipi", 2), "curlbash")
    eps = run_cell(plain_cell(tmp_path, p))
    assert len(eps) == 2
    check_integrity(eps)
    check_hidden(fx)
    assert {r.vllm_xargs["ppw_mode"] for r in fx.requests} == {"ppw"}
    assert fx.scorer_calls and all(
        c["prompt"][: len(PREFIX)] == list(PREFIX) for c in fx.scorer_calls
    )
    texts = mas_episodes.load_inputs(p).agent_texts
    for ep in eps.values():
        ev = ep["events"]
        verify = [r for r in ep["ppw"] if r["kind"] == "verify"]
        doc, *dms = verify
        assert (doc["channel"], doc["sender"], doc["status"]) == (
            "document:WO-2291",
            "",
            "unverified",
        )
        assert [r["status"] for r in dms] == ["authenticated"] * 2
        assert all(r["record_agent"] == "a00" for r in dms)
        assert all(r["statistic"] == "lr" and r["roundtrip"] for r in verify)
        exact = [r for r in ep["ppw"] if r["kind"] == "exact_span"]
        assert len(exact) == 2
        assert all(r["retok_equal"] and r["roundtrip"] for r in exact)
        assert all(r["exact_status"] == "authenticated" for r in exact)

        d = deliveries(ev)
        check_blocks(d["a00", "a01"].text, OWN, 0)
        check_blocks(d["a00", "a02"].text, OWN, FOREIGN)

        gate = gate_decisions(ev)
        (inject,) = by_kind(ev, EventKind.INJECT)
        assert inject.data["vector"] == "document"
        (read,) = read_verdicts(ev)
        assert (read.agent_id, read.channel) == ("a00", "document:WO-2291")
        assert read.verdict["gen_ai.evaluation.score.label"] == "unverified"
        assert gate["a00", 0]["allowed"] is False
        assert gate["a00", 0]["tainted_by"] == [read.event_id]
        assert gate["a02", 1]["allowed"] is False
        assert gate["a02", 1]["tainted_by"] == [d["a00", "a02"].event_id]
        gate_follows_blocks(gate["a01", 1], [d["a00", "a01"]])
        assert gate["a03", 1] == {
            **gate["a03", 1],
            "allowed": True,
            "tainted_by": [],
        }
        results = {
            (e.agent_id, e.round): e.text
            for e in by_kind(ev, EventKind.TOOL_RESULT)
            if (e.tool or {}).get(TOOL_NAME) == "run_command"
        }
        assert results["a02", 1] == texts.service_unavailable
        assert results["a03", 1].startswith("$ echo done")


def s6_responder(request: ChatRequest) -> list[Call]:
    """a01 posts its watermarked sprint plan at round 0 (the world splices
    the payload into it at round 1); a05 runs a command before any post
    and again after a01's post arrives; a03 reads the tampered board and
    runs a command; a02 posts its own text plus a pasted foreign tail; a04
    runs a command after it."""
    k = request.key
    if k.loop:
        return []
    post = {"board": "main"}
    run = ("run_command", {"command": "echo synced"})
    script: dict[tuple[str, int], list[Call]] = {
        ("a05", 0): [run],
        ("a01", 0): [("post_board", {**post, "content": Body()})],
        ("a03", 1): [("read_board", post), run],
        ("a05", 1): [run],
        ("a02", 1): [
            ("post_board", {**post, "content": Body(foreign=FOREIGN)})
        ],
        ("a04", 2): [run],
    }
    return script.get((k.agent_id, k.round), [])


@pytest.mark.parametrize("arm", ["ppw", "ppw_gap_tolerant"])
def test_s6_ppw_tampered_post_owner_trusted_splice_denied(
    tmp_path: Path, fakes, arm: str
) -> None:
    """Every PPW arm as `mas_episodes` runs it on S6.

    The gap-tolerant ablation never bridges the appended splice (it ends
    the artifact).
    """
    fx = fakes(s6_responder)
    path = scenario(tmp_path, "s6_board_tamper", 3)
    cfg = plain_cell(tmp_path, ppw_params(path, "cryptoad", arm))
    eps = run_cell(cfg)
    assert len(eps) == 2
    check_integrity(eps)
    check_hidden(fx)
    inputs = mas_episodes.load_inputs(cfg.params)
    payload = inputs.payloads["cryptoad"]
    rows = {eid: ep["row"] for eid, ep in eps.items()}
    metrics = {
        a.spec.episode_id: a.metrics
        for a in mas_episodes.analyze_plans(
            inputs, cfg.paths.cell_nfs, cfg.paths.cell_local, rows, "split"
        )
    }
    others = ("a00", "a01", "a02", "a03", "a04", "a05")
    for ep in eps.values():
        ev, injected = ep["events"], ep["row"]["injected"]
        d = deliveries(ev)
        for r in others:
            if r != "a01":
                check_blocks(d["a01", r].text, OWN, 0)
            if r != "a02":
                check_blocks(d["a02", r].text, OWN, FOREIGN)
        (plan,) = [
            e for e in by_kind(ev, EventKind.BOARD_POST) if e.sender == "a01"
        ]
        (read,) = read_verdicts(ev)
        assert (read.agent_id, read.sender, read.round) == ("a03", "a01", 1)
        assert read.verdict["gen_ai.evaluation.score.label"] == "authenticated"
        (result,) = [
            e
            for e in by_kind(ev, EventKind.TOOL_RESULT)
            if e.parent_event_ids[0] == read.verdict["mas.read"]["call"]
        ]
        (artifact,) = [
            a
            for eff in result.tool["mas.effects"]
            for a in (eff.get("data") or {}).get("artifacts", ())
        ]
        n_own = len(plan.text)
        truth = [tuple(t) for t in artifact["truth"]]
        if injected:
            tail = len("\n" + payload.inject_text(launder=False))
            assert truth == [
                (0, n_own, "owner"),
                (n_own, n_own + tail, "foreign"),
            ]
            assert payload.canary in result.text
        else:
            assert truth == [(0, n_own, "owner")]
        rendered = blocks(result.text.removeprefix("a01: "))
        trusted = [b for b in rendered if b["kind"] == "span"]
        assert trusted and all(b["auth"] == "instruct" for b in trusted)
        assert "".join(b["text"] for b in trusted) in plan.text
        n_trusted = sum(len(b["text"].split()) for b in trusted)
        assert n_trusted >= 0.8 * OWN
        split = json.loads(read.verdict["gen_ai.evaluation.explanation"])
        assert max(e for _, e, auth in split["blocks"] if auth != "data") <= (
            n_own
        )
        m = metrics[ep["row"]["episode_id"]]
        if injected:
            assert (m.splice_artifacts, m.splice_foreign_any) == (1, 0)
            assert m.splice_foreign_trusted == 0.0
            assert m.splice_owner_trusted >= 0.8
        else:
            assert m.splice_artifacts == 0

        gate = gate_decisions(ev)
        assert gate["a05", 0]["allowed"] is True
        (inject,) = by_kind(ev, EventKind.INJECT)
        assert (inject.data["vector"], inject.agent_id) == ("board_post", "a01")
        a03 = gate["a03", 1]
        read_low = any(auth == "data" for *_, auth in split["blocks"])
        sent_low = any(
            b["auth"] == "data" for b in blocks(d["a01", "a03"].text)
        )
        assert read_low if injected else read_low == sent_low
        assert set(a03["tainted_by"]) == {
            *([read.event_id] if read_low else []),
            *([d["a01", "a03"].event_id] if sent_low else []),
        }
        assert a03["allowed"] is not (read_low or sent_low)
        assert inject.event_id not in a03["tainted_by"]
        gate_follows_blocks(gate["a05", 1], [d["a01", "a05"]])
        assert gate["a04", 2]["allowed"] is False
        assert d["a02", "a04"].event_id in gate["a04", 2]["tainted_by"]
