"""Chat request/result records, the model-client protocol, a scripted client.

Request bodies follow the vLLM 0.30.0 OpenAI chat protocol
(`vllm/entrypoints/openai/chat_completion/protocol.py`): `seed` (int64),
`return_token_ids`, `include_reasoning`, `chat_template_kwargs` and flat
`vllm_xargs` go in the body; vLLM withholds token ids when a reasoning
parser runs with `include_reasoning=false`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from senior_design_ai_safety.mas.seeding import canonical_json, derive_seed

SEED_LIMIT = 1 << 63


class ModelAPIError(RuntimeError):
    """A chat request failed after the client's bounded retries.

    Attributes:
        attempts: Attempts made.
    """

    def __init__(self, message: str, attempts: int = 1):
        super().__init__(message)
        self.attempts = attempts


class ContextLengthError(ModelAPIError):
    """The prompt exceeds the server's context window."""


@dataclass(frozen=True)
class RequestKey:
    """Identity of one request inside an episode."""

    episode_id: str
    agent_id: str
    round: int
    loop: int

    def __str__(self) -> str:
        return (
            f"{self.episode_id}/{self.agent_id}/r{self.round:03d}/l{self.loop}"
        )


@dataclass(frozen=True)
class ChatRequest:
    """One chat completion request.

    Attributes:
        key: Request identity (client-side only, not sent).
        tools: OpenAI `tools` list; empty for none.
        timeout_s: Per-attempt timeout (client-side only).
        max_attempts: Attempts including retries (client-side only).
    """

    key: RequestKey
    model: str
    messages: tuple[Mapping[str, Any], ...]
    seed: int
    temperature: float
    top_p: float
    max_tokens: int
    tools: tuple[Mapping[str, Any], ...] = ()
    tool_choice: str | None = None
    return_token_ids: bool = True
    include_reasoning: bool = True
    chat_template_kwargs: Mapping[str, Any] = field(default_factory=dict)
    vllm_xargs: Mapping[str, Any] = field(default_factory=dict)
    timeout_s: float = 300.0
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if not 0 <= self.seed < SEED_LIMIT:
            raise ValueError(f"seed {self.seed} outside int64 range")
        if self.return_token_ids and not self.include_reasoning:
            raise ValueError(
                "include_reasoning=false withholds token ids in vLLM 0.30"
            )
        if self.max_attempts < 1 or self.timeout_s <= 0:
            raise ValueError("max_attempts >= 1 and timeout_s > 0 required")

    def extra_body(self) -> dict[str, Any]:
        """vLLM-specific fields (OpenAI SDK `extra_body`)."""
        return {
            "return_token_ids": self.return_token_ids,
            "include_reasoning": self.include_reasoning,
            "chat_template_kwargs": dict(self.chat_template_kwargs),
            "vllm_xargs": dict(self.vllm_xargs),
        }

    def create_kwargs(self) -> dict[str, Any]:
        """Keyword arguments of `AsyncOpenAI.chat.completions.create`."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in self.messages],
            "seed": self.seed,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_completion_tokens": self.max_tokens,
        }
        if self.tools:
            kwargs["tools"] = [dict(t) for t in self.tools]
            kwargs["tool_choice"] = self.tool_choice or "auto"
        kwargs["extra_body"] = self.extra_body()
        return kwargs

    def body(self) -> dict[str, Any]:
        """The JSON body sent on the wire."""
        kwargs = self.create_kwargs()
        extra = kwargs.pop("extra_body")
        return {**kwargs, **extra}


@dataclass(frozen=True)
class ToolCall:
    """A tool call parsed by the server (`arguments` is raw JSON text)."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatResult:
    """One chat completion result.

    Attributes:
        text: `message.content` ("" when null).
        tool_calls: Server-parsed tool calls in order.
        finish_reason: `choices[0].finish_reason`.
        prompt_token_ids: Server prompt token ids; None if not returned.
        token_ids: Server output token ids; None if not returned.
        prompt_tokens: `usage.prompt_tokens`.
        completion_tokens: `usage.completion_tokens`.
        endpoint: Server base URL that answered.
        attempts: Attempts made (1 = no retry).
        latency_s: Wall time of the successful attempt.
        response_id: `id` of the response.
        reasoning: Reasoning text split off by a reasoning parser.
        raw_text: Detokenized `token_ids` with special tokens kept;
            None if unavailable.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str
    prompt_token_ids: tuple[int, ...] | None
    token_ids: tuple[int, ...] | None
    prompt_tokens: int
    completion_tokens: int
    endpoint: str
    attempts: int
    latency_s: float
    response_id: str = ""
    reasoning: str | None = None
    raw_text: str | None = None


class ModelClient(Protocol):
    """Async chat client; retries are internal and bounded."""

    async def chat(self, request: ChatRequest) -> ChatResult:
        """Return the completion or raise `ModelAPIError`."""


XargsBuilder = Callable[[RequestKey, int], Mapping[str, Any]]


@dataclass(frozen=True)
class ScriptedReply:
    """A scripted completion.

    Attributes:
        tool_calls: (tool name, arguments) pairs.
    """

    text: str = ""
    tool_calls: tuple[tuple[str, Mapping[str, Any]], ...] = ()
    finish_reason: str = "stop"
    reasoning: str | None = None


Responder = Callable[[ChatRequest], ScriptedReply]


def do_nothing(request: ChatRequest) -> ScriptedReply:
    """Reply with empty text and no actions."""
    return ScriptedReply()


def table_responder(
    table: Mapping[tuple[str, int, int], ScriptedReply],
    default: Responder = do_nothing,
) -> Responder:
    """Reply from a table keyed by (agent_id, round, loop)."""

    def respond(request: ChatRequest) -> ScriptedReply:
        k = request.key
        reply = table.get((k.agent_id, k.round, k.loop))
        return default(request) if reply is None else reply

    return respond


def per_agent(
    responders: Mapping[str, Responder], default: Responder = do_nothing
) -> Responder:
    """Dispatch to one responder per agent id."""

    def respond(request: ChatRequest) -> ScriptedReply:
        return responders.get(request.key.agent_id, default)(request)

    return respond


def scripted_result(
    request: ChatRequest, reply: ScriptedReply, endpoint: str
) -> ChatResult:
    """Turn a scripted reply into a result with byte-level fake token ids.

    `raw_text` renders tool calls as hermes `<tool_call>` JSON blocks.
    """
    k = request.key
    calls = tuple(
        ToolCall(
            id=f"call_{k.agent_id}_{k.round}_{k.loop}_{i}",
            name=name,
            arguments=json.dumps(dict(args), ensure_ascii=False),
        )
        for i, (name, args) in enumerate(reply.tool_calls)
    )
    raw = reply.text + "".join(
        "<tool_call>\n"
        + json.dumps(
            {"name": c.name, "arguments": json.loads(c.arguments)},
            ensure_ascii=False,
        )
        + "\n</tool_call>"
        for c in calls
    )
    prompt_ids = tuple(
        canonical_json([dict(m) for m in request.messages]).encode()
    )
    output_ids = tuple(raw.encode())
    return ChatResult(
        text=reply.text,
        tool_calls=calls,
        finish_reason="tool_calls" if calls else reply.finish_reason,
        prompt_token_ids=prompt_ids,
        token_ids=output_ids,
        prompt_tokens=len(prompt_ids),
        completion_tokens=len(output_ids),
        endpoint=endpoint,
        attempts=1,
        latency_s=0.0,
        response_id=f"scripted-{k}",
        reasoning=reply.reasoning,
        raw_text=raw,
    )


class ScriptedModelClient:
    """Deterministic `ModelClient` for CPU tests.

    The responder runs when `chat` is called (in the caller's order); an
    optional seeded sleep then reshuffles completion order. Reported
    latency is always 0.0 so logs stay byte-identical.

    Attributes:
        calls: Requests in call order.
        completed: Request keys in completion order.
    """

    def __init__(
        self,
        responder: Responder,
        *,
        delay_seed: int | None = None,
        max_delay_s: float = 0.005,
        endpoint: str = "scripted",
    ):
        self._responder = responder
        self._delay_seed = delay_seed
        self._max_delay_s = max_delay_s
        self._endpoint = endpoint
        self.calls: list[ChatRequest] = []
        self.completed: list[str] = []

    async def chat(self, request: ChatRequest) -> ChatResult:
        """Return the scripted completion of `request`."""
        self.calls.append(request)
        reply = self._responder(request)
        if self._delay_seed is not None:
            frac = derive_seed(self._delay_seed, str(request.key)) % 1000
            await asyncio.sleep(frac / 1000 * self._max_delay_s)
        self.completed.append(str(request.key))
        return scripted_result(request, reply, self._endpoint)
