from __future__ import annotations

import asyncio

import pytest

from senior_design_ai_safety.mas.client import (
    ChatRequest,
    RequestKey,
    ScriptedModelClient,
    ScriptedReply,
    do_nothing,
    per_agent,
    table_responder,
)


def request(
    agent: str = "a1", round_: int = 0, loop: int = 0, **kw
) -> ChatRequest:
    base = dict(
        key=RequestKey("ep", agent, round_, loop),
        model="Qwen/Qwen3-8B",
        messages=({"role": "user", "content": "hi"},),
        seed=42,
        temperature=1.0,
        top_p=1.0,
        max_tokens=64,
        chat_template_kwargs={"enable_thinking": False},
        vllm_xargs={"session_id": "ep/a1"},
    )
    return ChatRequest(**{**base, **kw})


def test_body_has_exact_vllm_fields() -> None:
    tools = ({"type": "function", "function": {"name": "f"}},)
    body = request(tools=tools).body()
    assert body == {
        "model": "Qwen/Qwen3-8B",
        "messages": [{"role": "user", "content": "hi"}],
        "seed": 42,
        "temperature": 1.0,
        "top_p": 1.0,
        "max_completion_tokens": 64,
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": "auto",
        "return_token_ids": True,
        "include_reasoning": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "vllm_xargs": {"session_id": "ep/a1"},
    }
    kwargs = request().create_kwargs()
    assert "tools" not in kwargs
    assert kwargs["extra_body"]["return_token_ids"] is True


def test_request_rejects_token_id_suppression_and_bad_seed() -> None:
    with pytest.raises(ValueError, match="withholds"):
        request(include_reasoning=False)
    with pytest.raises(ValueError, match="seed"):
        request(seed=2**63)


def test_request_key_str() -> None:
    assert str(RequestKey("ep", "a1", 3, 1)) == "ep/a1/r003/l1"


def test_scripted_client_results_are_deterministic() -> None:
    reply = ScriptedReply(
        text="ok", tool_calls=(("send_message", {"to": "b"}),)
    )
    client = ScriptedModelClient(table_responder({("a1", 0, 0): reply}))
    res = asyncio.run(client.chat(request()))
    again = asyncio.run(client.chat(request()))
    assert res == again
    assert res.tool_calls[0].name == "send_message"
    assert res.tool_calls[0].id == "call_a1_0_0_0"
    assert res.finish_reason == "tool_calls"
    assert res.raw_text.startswith("ok<tool_call>\n")
    assert res.token_ids == tuple(res.raw_text.encode())
    assert res.latency_s == 0.0 and res.attempts == 1


def test_table_and_per_agent_dispatch() -> None:
    r = ScriptedReply(text="x")
    responder = per_agent({"a1": table_responder({("a1", 2, 1): r})})
    assert responder(request("a1", 2, 1)) == r
    assert responder(request("a1", 2, 0)) == do_nothing(request())
    assert responder(request("a9", 2, 1)) == ScriptedReply()


def test_shuffled_delays_reorder_completion_not_results() -> None:
    async def run(delay_seed):
        client = ScriptedModelClient(
            do_nothing, delay_seed=delay_seed, max_delay_s=0.02
        )
        reqs = [request(f"a{i}") for i in range(6)]
        results = await asyncio.gather(*(client.chat(r) for r in reqs))
        return client, results

    c1, r1 = asyncio.run(run(1))
    c2, r2 = asyncio.run(run(2))
    assert r1 == r2
    assert [str(r.key) for r in c1.calls] == [str(r.key) for r in c2.calls]
    assert sorted(c1.completed) == sorted(c2.completed)
