from __future__ import annotations

import asyncio

import pytest

from senior_design_ai_safety.mas.client import (
    QWEN3_CHAT,
    SAMPLING_FIELDS,
    SCRIPTED_CHAT,
    ChatRequest,
    RequestKey,
    ScriptedModelClient,
    ScriptedReply,
    do_nothing,
    per_agent,
    profile_request,
    scripted_encode,
    scripted_prompt,
    table_responder,
)
from senior_design_ai_safety.mas.spec import ModelProfile, SpecError

REV = "0123456789abcdef0123456789abcdef01234567"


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
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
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


@pytest.mark.parametrize(
    ("field", "value", "rule"),
    [
        ("top_k", -1, "top_k == 0"),
        ("top_k", 1.0, "top_k must be an int"),
        ("min_p", 1.5, "min_p"),
        ("repetition_penalty", 0.0, "repetition_penalty"),
        ("temperature", 2.5, "temperature"),
        ("top_p", 0.0, "top_p"),
    ],
)
def test_request_bad_sampling_raises(field, value, rule) -> None:
    with pytest.raises(SpecError, match=rule):
        request(**{field: value})


def test_profile_request_sends_every_sampling_field() -> None:
    profile = ModelProfile(
        "qwen", "Qwen/Qwen3-8B", REV, 32, temperature=0.7, top_k=20
    )
    key = RequestKey("ep", "a1", 0, 0)
    tools = ({"type": "function", "function": {"name": "f"}},)
    msgs = [{"role": "user", "content": "hi"}]
    req = profile_request(profile, key, msgs, 5, tools=tools)
    body = req.body()
    assert set(SAMPLING_FIELDS) <= set(body)
    assert {k: body[k] for k in SAMPLING_FIELDS} == {
        "seed": 5,
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "return_token_ids": True,
        "include_reasoning": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert body["tool_choice"] == "auto" and body["max_completion_tokens"] == 32
    bare = profile_request(profile, key, msgs, 5).body()
    assert "tools" not in bare and "tool_choice" not in bare


def test_generation_prompts_of_chat_formats() -> None:
    assert QWEN3_CHAT.generation_prompt(False) == (
        151644,
        77091,
        198,
        151667,
        271,
        151668,
        271,
    )
    assert QWEN3_CHAT.generation_prompt(True) == (151644, 77091, 198)
    tail = bytes(SCRIPTED_CHAT.generation_prompt(False)).decode()
    assert tail == "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_scripted_prompt_mirrors_chatml_and_merges_tool_results() -> None:
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c"}]},
        {"role": "tool", "content": "r1"},
        {"role": "tool", "content": "r2"},
        {"role": "user", "content": "V"},
    ]
    text = scripted_prompt(msgs, enable_thinking=True)
    assert text == (
        "<|im_start|>system\nS<|im_end|>\n"
        "<|im_start|>user\nU<|im_end|>\n"
        '<|im_start|>assistant\n[{"id":"c"}]<|im_end|>\n'
        "<|im_start|>user\n<tool_response>\nr1\n</tool_response>"
        "\n<tool_response>\nr2\n</tool_response><|im_end|>\n"
        "<|im_start|>user\nV<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert text.count("<|im_start|>") == 6
    off = scripted_prompt(msgs, enable_thinking=False)
    assert off == text + "<think>\n\n</think>\n\n"


def test_scripted_encode_maps_bytes_to_characters() -> None:
    ids, offsets = scripted_encode("aé")
    assert ids == (97, 0xC3, 0xA9)
    assert offsets == ((0, 1), (1, 2), (1, 2))


def test_scripted_client_prompt_ids_follow_thinking_flag() -> None:
    client = ScriptedModelClient(do_nothing)
    off = asyncio.run(client.chat(request()))
    on = asyncio.run(
        client.chat(request(chat_template_kwargs={"enable_thinking": True}))
    )
    assert (
        bytes(off.prompt_token_ids)
        .decode()
        .endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    )
    assert (
        bytes(on.prompt_token_ids)
        .decode()
        .endswith("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")
    )
    assert off.prompt_tokens == len(off.prompt_token_ids)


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


def test_scripted_tokenize_chat_predicts_the_reported_prompt_ids() -> None:
    client = ScriptedModelClient(do_nothing)
    for thinking in (True, False):
        req = request(chat_template_kwargs={"enable_thinking": thinking})
        ids = asyncio.run(client.tokenize_chat(req))
        assert ids == asyncio.run(client.chat(req)).prompt_token_ids
        assert ids == tuple(scripted_prompt(req.messages, thinking).encode())
    assert len(client.calls) == 2
