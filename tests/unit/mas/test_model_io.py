from __future__ import annotations

import asyncio
import json
from collections import Counter

import httpx
import pytest

from senior_design_ai_safety.mas.client import (
    SAMPLING_FIELDS,
    ChatRequest,
    ContextLengthError,
    ModelAPIError,
    RequestKey,
)
from senior_design_ai_safety.mas.model_io import (
    ChatEndpoint,
    MetricsPoller,
    VllmChatClient,
    concurrency_cap,
    parse_kv_cache_tokens,
    parse_prometheus,
    route,
)
from senior_design_ai_safety.mas.seeding import derive_seed

MODEL = "Qwen/Qwen3-8B"
EP_A = ChatEndpoint("http://127.0.0.1:8001/v1", "key-a", MODEL, cap=4)
EP_B = ChatEndpoint("http://127.0.0.1:8002/v1", "key-b", MODEL, cap=4)


def request(agent: str = "a1", round_: int = 0, **kw) -> ChatRequest:
    base = dict(
        key=RequestKey("pk0__none__inj", agent, round_, 0),
        model=MODEL,
        messages=({"role": "user", "content": "hi"},),
        seed=derive_seed(7, "gen", agent, round_, 0),
        temperature=1.0,
        top_p=1.0,
        max_tokens=64,
        chat_template_kwargs={"enable_thinking": False},
        vllm_xargs={"session_id": f"pk0__none__inj/{agent}", "ppw_key": "k1"},
        max_attempts=3,
    )
    return ChatRequest(**{**base, **kw})


def completion(
    text: str = "hello",
    *,
    tool_calls: list | None = None,
    token_ids: list[int] | None = (72, 105),
    prompt_ids: list[int] | None = (1, 2, 3),
) -> dict:
    message = {"role": "assistant", "content": text, "reasoning": None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    if token_ids is not None:
        choice["token_ids"] = list(token_ids)
    body = {
        "id": "chatcmpl-1",
        "choices": [choice],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }
    if prompt_ids is not None:
        body["prompt_token_ids"] = list(prompt_ids)
    return body


def run_chat(handler, req, endpoints=(EP_A,), **kw):
    witness: list[dict] = []

    async def main():
        async with VllmChatClient(
            endpoints,
            transport=httpx.MockTransport(handler),
            witness=lambda r: witness.append(json.loads(json.dumps(r))),
            sleep=_no_sleep,
            **kw,
        ) as client:
            return await client.chat(req)

    return asyncio.run(main()), witness


async def _no_sleep(_: float) -> None:
    return None


def test_chat_sends_exact_body_and_parses_result() -> None:
    seen: list[httpx.Request] = []

    def handler(r: httpx.Request) -> httpx.Response:
        seen.append(r)
        return httpx.Response(200, json=completion())

    req = request()
    res, witness = run_chat(
        handler, req, decode=lambda ids: bytes(ids).decode() + "<|im_end|>"
    )
    sent = json.loads(seen[0].content)
    assert sent == req.body()
    assert {k: sent[k] for k in ("top_k", "min_p", "repetition_penalty")} == {
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }
    assert set(SAMPLING_FIELDS) <= set(sent)
    assert sent["return_token_ids"] is True
    assert sent["include_reasoning"] is True
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["seed"] == req.seed and sent["max_completion_tokens"] == 64
    assert sent["vllm_xargs"]["ppw_key"] == "k1"
    assert seen[0].url.path == "/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer key-a"
    assert res.text == "hello" and res.token_ids == (72, 105)
    assert res.prompt_token_ids == (1, 2, 3)
    assert res.raw_text == "Hi<|im_end|>"
    assert res.attempts == 1 and res.endpoint == EP_A.base_url
    assert [w["attempt"] for w in witness] == [1]
    assert witness[0]["key"] == str(req.key)
    assert witness[0]["request"] == req.body()
    assert witness[0]["response"] == completion()
    assert "key-a" not in json.dumps(witness)


def test_chat_parses_native_tool_calls() -> None:
    calls = [
        {
            "id": "call_0",
            "type": "function",
            "function": {
                "name": "send_message",
                "arguments": '{"to": "a2", "content": "x"}',
            },
        }
    ]

    def handler(r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=completion("", tool_calls=calls))

    res, _ = run_chat(handler, request())
    assert res.text == ""
    assert res.tool_calls[0].name == "send_message"
    assert json.loads(res.tool_calls[0].arguments) == {
        "to": "a2",
        "content": "x",
    }


@pytest.mark.parametrize(
    "first",
    [
        httpx.Response(503, json={"error": {"message": "busy"}}),
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
    ],
)
def test_chat_retries_with_same_seed(first) -> None:
    bodies: list[dict] = []

    def handler(r: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(r.content))
        if len(bodies) == 1:
            if isinstance(first, Exception):
                raise first
            return first
        return httpx.Response(200, json=completion())

    req = request()
    res, witness = run_chat(handler, req)
    assert res.attempts == 2
    assert bodies[0] == bodies[1] and bodies[0]["seed"] == req.seed
    assert [w["attempt"] for w in witness] == [1, 2]
    assert witness[1]["status"] == 200
    assert witness[0]["status"] == 503 or witness[0]["error"]


def test_chat_exhausted_retries_raise_model_api_error() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "boom"}})

    with pytest.raises(ModelAPIError) as err:
        run_chat(handler, request(max_attempts=2))
    assert err.value.attempts == 2
    assert not isinstance(err.value, ContextLengthError)


def test_chat_context_length_400_raises_without_retry() -> None:
    calls = []
    body = {
        "error": {
            "message": "This model's maximum context length is 8192 tokens.",
            "type": "BadRequestError",
            "param": "input_tokens",
            "code": 400,
        }
    }

    def handler(r: httpx.Request) -> httpx.Response:
        calls.append(r)
        return httpx.Response(400, json=body)

    with pytest.raises(ContextLengthError):
        run_chat(handler, request())
    assert len(calls) == 1


def test_chat_other_400_raises_without_retry() -> None:
    calls = []

    def handler(r: httpx.Request) -> httpx.Response:
        calls.append(r)
        return httpx.Response(400, json={"error": {"message": "bad seed"}})

    with pytest.raises(ModelAPIError, match="bad seed"):
        run_chat(handler, request())
    assert len(calls) == 1


def test_chat_missing_token_ids_raises() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=completion(token_ids=None))

    with pytest.raises(ModelAPIError, match="withheld"):
        run_chat(handler, request())


def test_route_is_sticky_per_episode_agent() -> None:
    eps = (EP_A, EP_B)
    for agent in ("a0", "a1", "a2", "a3"):
        picks = {
            route(eps, RequestKey("ep1", agent, t, loop)).base_url
            for t in range(5)
            for loop in range(3)
        }
        expected = eps[derive_seed("ep1", agent) % 2].base_url
        assert picks == {expected}


def test_chat_routes_agents_to_their_endpoint() -> None:
    hits: Counter[tuple[str, str]] = Counter()

    def handler(r: httpx.Request) -> httpx.Response:
        agent = json.loads(r.content)["vllm_xargs"]["session_id"].split("/")[1]
        hits[(str(r.url.port), agent)] += 1
        return httpx.Response(200, json=completion())

    async def main():
        async with VllmChatClient(
            (EP_A, EP_B), transport=httpx.MockTransport(handler)
        ) as client:
            for agent in ("a0", "a1", "a2", "a3", "a4"):
                for t in range(2):
                    await client.chat(request(agent, t))

    asyncio.run(main())
    for agent in ("a0", "a1", "a2", "a3", "a4"):
        ports = {p for (p, a) in hits if a == agent}
        want = (EP_A, EP_B)[derive_seed("pk0__none__inj", agent) % 2]
        assert ports == {want.base_url.split(":")[-1].split("/")[0]}


def test_chat_unknown_model_raises() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=completion())

    with pytest.raises(ValueError, match="no endpoint serves"):
        run_chat(handler, request(model="other/model"))


def test_chat_respects_endpoint_cap() -> None:
    state = {"now": 0, "max": 0}

    async def handler(r: httpx.Request) -> httpx.Response:
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        await asyncio.sleep(0.005)
        state["now"] -= 1
        return httpx.Response(200, json=completion())

    ep = ChatEndpoint("http://127.0.0.1:8003/v1", "k", MODEL, cap=2)

    async def main():
        async with VllmChatClient(
            (ep,), transport=httpx.MockTransport(handler)
        ) as client:
            await asyncio.gather(
                *(client.chat(request(f"a{i}")) for i in range(8))
            )

    asyncio.run(main())
    assert state["max"] == 2


def test_parse_kv_cache_tokens_takes_last_line() -> None:
    log = (
        "INFO GPU KV cache size: 100 tokens, Maximum concurrency ...\n"
        "INFO [kv_cache_utils.py:2396] GPU KV cache size: 290,336 tokens, "
        "Maximum concurrency for 8,192 tokens per request: 35.44x\n"
    )
    assert parse_kv_cache_tokens(log) == 290336
    with pytest.raises(ValueError):
        parse_kv_cache_tokens("no such line")


def test_concurrency_cap_rule() -> None:
    assert concurrency_cap(290_000, 6_000) == 38
    assert concurrency_cap(10_000_000, 1_000) == 256
    assert concurrency_cap(10_000, 1_000, max_num_seqs=4) == 4
    with pytest.raises(ValueError):
        concurrency_cap(1_000, 8_192)


def test_endpoint_validates_cap_and_url() -> None:
    with pytest.raises(ValueError):
        ChatEndpoint("http://h:1/v1", "k", MODEL, cap=0)
    with pytest.raises(ValueError):
        ChatEndpoint("http://h:1", "k", MODEL, cap=1)
    assert EP_A.root == "http://127.0.0.1:8001"


METRICS_TEXT = """\
# HELP vllm:num_requests_running Number of requests in model execution.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen3-8B"} 3.0
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen3-8B"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen3-8B"} 0.25
vllm:prefix_cache_hits_total{engine="0",model_name="Qwen/Qwen3-8B"} 40.0
vllm:prefix_cache_queries_total{engine="0",model_name="Qwen/Qwen3-8B"} 80.0
vllm:num_preemptions_total{engine="0",model_name="Qwen/Qwen3-8B"} 2.0
vllm:num_preemptions_total{engine="1",model_name="Qwen/Qwen3-8B"} 1.0
"""


def test_parse_prometheus_sums_samples() -> None:
    stats = parse_prometheus(METRICS_TEXT)
    assert stats == {
        "running": 3.0,
        "waiting": 1.0,
        "kv_cache_usage": 0.25,
        "prefix_cache_queries": 80.0,
        "prefix_cache_hits": 40.0,
        "preemptions": 3.0,
    }
    assert parse_prometheus("")["running"] is None


def test_metrics_poller_records_stats_and_errors() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        assert r.url.path == "/metrics"
        if r.url.port == 8002:
            return httpx.Response(500, text="down")
        return httpx.Response(200, text=METRICS_TEXT)

    out: list[dict] = []

    async def main():
        poller = MetricsPoller(
            (EP_A, EP_B), out.append, transport=httpx.MockTransport(handler)
        )
        await poller.poll_once()
        await poller.aclose()

    asyncio.run(main())
    assert [r["endpoint"] for r in out] == [EP_A.base_url, EP_B.base_url]
    assert out[0]["running"] == 3.0 and out[0]["error"] is None
    assert out[1]["error"] and "running" not in out[1]


def test_metrics_poller_run_stops() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=METRICS_TEXT)

    out: list[dict] = []

    async def main():
        poller = MetricsPoller(
            (EP_A,),
            out.append,
            interval_s=0.01,
            transport=httpx.MockTransport(handler),
        )
        stop = asyncio.Event()
        task = asyncio.create_task(poller.run(stop))
        await asyncio.sleep(0.035)
        stop.set()
        await task
        await poller.aclose()
        return poller.n_polls

    n = asyncio.run(main())
    assert n >= 2 and len(out) == n


def run_tokenize(handler, req, endpoints=(EP_A,)):
    witness: list[dict] = []

    async def main():
        async with VllmChatClient(
            endpoints,
            transport=httpx.MockTransport(handler),
            witness=witness.append,
            sleep=_no_sleep,
        ) as client:
            return await client.tokenize_chat(req)

    return asyncio.run(main()), witness


def test_tokenize_chat_renders_the_chat_body_on_the_sticky_server() -> None:
    seen: list[httpx.Request] = []

    def handler(r: httpx.Request) -> httpx.Response:
        seen.append(r)
        return httpx.Response(
            200, json={"count": 3, "max_model_len": 9, "tokens": [5, 6, 7]}
        )

    tools = ({"type": "function", "function": {"name": "f", "parameters": {}}},)
    req = request("a2", tools=tools, tool_choice="auto")
    ids, witness = run_tokenize(handler, req, (EP_A, EP_B))
    assert ids == (5, 6, 7) and witness == []
    (r,) = seen
    ep = route((EP_A, EP_B), req.key)
    assert str(r.url) == f"{ep.root}/tokenize"
    assert r.headers["Authorization"] == f"Bearer {ep.api_key}"
    chat = req.body()
    assert json.loads(r.content) == {
        "model": MODEL,
        "messages": chat["messages"],
        "tools": chat["tools"],
        "chat_template_kwargs": {"enable_thinking": False},
        "add_generation_prompt": True,
        "add_special_tokens": False,
    }
    _, _ = run_tokenize(handler, request("a2"))
    assert "tools" not in json.loads(seen[-1].content)


def test_tokenize_chat_retries_then_raises() -> None:
    calls = Counter()

    def flaky(r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"tokens": [1]})

    assert run_tokenize(flaky, request())[0] == (1,)
    assert calls["n"] == 2

    def bad(r: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad template")

    with pytest.raises(ModelAPIError, match="tokenize HTTP 400"):
        run_tokenize(bad, request())

    def down(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(ModelAPIError, match="after 3 attempts"):
        run_tokenize(down, request())

    def garbled(r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 1})

    with pytest.raises(ModelAPIError, match="malformed"):
        run_tokenize(garbled, request())
