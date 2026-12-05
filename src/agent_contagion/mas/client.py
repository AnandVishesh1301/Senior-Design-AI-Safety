"""Chat request/result records, the model-client protocol, a scripted client.

Request bodies follow the vLLM 0.30.0 OpenAI chat protocol
(`vllm/entrypoints/openai/chat_completion/protocol.py`): `seed` (int64),
`top_k`, `min_p`, `repetition_penalty` (`:267-269`), `return_token_ids`,
`include_reasoning`, `chat_template_kwargs` and flat `vllm_xargs` go in
the body; vLLM withholds token ids when a reasoning parser runs with
`include_reasoning=false`. Every sampling field is always sent, so the
server's generation-config defaults never apply.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

from agent_contagion.mas.seeding import canonical_json, derive_seed
from agent_contagion.mas.spec import ModelProfile, check_sampling

SEED_LIMIT = 1 << 63
SCRIPTED_TOOL_FORMATS = ("hermes", "llama3_json", "mistral", "qwen3_coder")
SAMPLING_FIELDS = (
    "seed",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "return_token_ids",
    "include_reasoning",
    "chat_template_kwargs",
)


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
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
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
        check_sampling(
            self.temperature,
            self.top_p,
            self.top_k,
            self.min_p,
            self.repetition_penalty,
        )
        if self.return_token_ids and not self.include_reasoning:
            raise ValueError(
                "include_reasoning=false withholds token ids in vLLM 0.30"
            )
        if self.max_attempts < 1 or self.timeout_s <= 0:
            raise ValueError("max_attempts >= 1 and timeout_s > 0 required")

    def extra_body(self) -> dict[str, Any]:
        """vLLM-specific fields (OpenAI SDK `extra_body`)."""
        return {
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repetition_penalty": self.repetition_penalty,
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


def profile_request(
    profile: ModelProfile,
    key: RequestKey,
    messages: Sequence[Mapping[str, Any]],
    seed: int,
    *,
    tools: Sequence[Mapping[str, Any]] = (),
    vllm_xargs: Mapping[str, Any] | None = None,
    timeout_s: float = 300.0,
    max_attempts: int = 3,
) -> ChatRequest:
    """The request of `profile` (every sampling field; tool_choice auto).

    `tool_choice` is `auto` whenever tools are offered: vLLM turns
    `required`/named choices into structured outputs.
    """
    return ChatRequest(
        key=key,
        model=profile.model,
        messages=tuple(messages),
        seed=seed,
        temperature=profile.temperature,
        top_p=profile.top_p,
        max_tokens=profile.max_tokens,
        top_k=profile.top_k,
        min_p=profile.min_p,
        repetition_penalty=profile.repetition_penalty,
        tools=tuple(tools),
        tool_choice="auto" if tools else None,
        return_token_ids=profile.return_token_ids,
        include_reasoning=profile.include_reasoning,
        chat_template_kwargs={
            "enable_thinking": profile.enable_thinking,
            **profile.chat_template_kwargs,
        },
        vllm_xargs=dict(vllm_xargs or {}),
        timeout_s=timeout_s,
        max_attempts=max_attempts,
    )


@dataclass(frozen=True)
class ChatFormat:
    """Token layout of a chat template (ChatML or Llama-3 headers).

    A message block is `block_start role role_end content block_end`;
    consecutive `merged_role` messages share one block. The generation
    prompt is `block_start assistant_role role_end`, followed by
    `no_think_suffix` when thinking is off.

    Attributes:
        block_start: Opens a block (`<|im_start|>`).
        role_end: Ends the role line (`\\n`).
        block_end: Closes a block (`<|im_end|>\\n`).
        assistant_role: The assistant role token(s).
        no_think_suffix: Empty think block appended with thinking off.
        merged_role: Role whose consecutive messages share one block.
        trim_content: The template strips whitespace around content
            (Jinja `|trim`).
        json_roles: Roles whose content renders as a JSON string
            (Jinja `|tojson`, `ensure_ascii=False`).
        preamble: The template may put its own text before the content
            of the first two blocks (system date lines, tool listing).
    """

    block_start: tuple[int, ...]
    role_end: tuple[int, ...]
    block_end: tuple[int, ...]
    assistant_role: tuple[int, ...]
    no_think_suffix: tuple[int, ...] = ()
    merged_role: str | None = "tool"
    trim_content: bool = False
    json_roles: tuple[str, ...] = ()
    preamble: bool = False

    def generation_prompt(self, enable_thinking: bool) -> tuple[int, ...]:
        """Ids the template appends after the last message."""
        head = self.block_start + self.assistant_role + self.role_end
        return head if enable_thinking else head + self.no_think_suffix


QWEN3_CHAT = ChatFormat(
    block_start=(151644,),
    role_end=(198,),
    block_end=(151645, 198),
    assistant_role=(77091,),
    no_think_suffix=(151667, 271, 151668, 271),
)
"""Qwen3 @b968826 HF template."""

LLAMA31_CHAT = ChatFormat(
    block_start=(128006,),
    role_end=(128007, 271),
    block_end=(128009,),
    assistant_role=(78191,),
    merged_role=None,
    trim_content=True,
    json_roles=("tool", "ipython"),
    preamble=True,
)
"""Llama-3.1-8B-Instruct @0e9e39f HF template (`<|start_header_id|>`,
`<|end_header_id|>\\n\\n`, `<|eot_id|>`; system date lines, tool listing in
the first user message, `|trim`, tool results `|tojson`, one block per
tool message)."""

QWEN35_CHAT = ChatFormat(
    block_start=(248045,),
    role_end=(198,),
    block_end=(248046, 198),
    assistant_role=(74455,),
    no_think_suffix=(248068, 271, 248069, 271),
    trim_content=True,
    preamble=True,
)
"""Qwen3.5-9B @c202236 HF template (`|trim`, tool listing before the system
content). With thinking on it appends `<think>\\n` (248068, 198), which
`generation_prompt(True)` omits."""

CHAT_FORMATS: Mapping[str, ChatFormat] = MappingProxyType(
    {
        "Qwen/Qwen3-8B": QWEN3_CHAT,
        "Qwen/Qwen3-0.6B": QWEN3_CHAT,
        "meta-llama/Llama-3.1-8B-Instruct": LLAMA31_CHAT,
        "Qwen/Qwen3.5-9B": QWEN35_CHAT,
    }
)

SCRIPTED_CHAT = ChatFormat(
    block_start=tuple(b"<|im_start|>"),
    role_end=tuple(b"\n"),
    block_end=tuple(b"<|im_end|>\n"),
    assistant_role=tuple(b"assistant"),
    no_think_suffix=tuple(b"<think>\n\n</think>\n\n"),
)
"""Byte-level layout of `ScriptedModelClient` prompts."""


def scripted_prompt(
    messages: Sequence[Mapping[str, Any]], enable_thinking: bool
) -> str:
    """ChatML text of `messages` as the scripted client renders it.

    Mirrors the Qwen3 template: tool results of consecutive tool messages
    share one user block, tool calls follow the assistant content as
    canonical JSON, and an empty think block follows the generation
    prompt when thinking is off.
    """
    parts: list[str] = []
    for i, m in enumerate(messages):
        content = m.get("content") or ""
        body = content if isinstance(content, str) else canonical_json(content)
        if m.get("tool_calls"):
            body += canonical_json(list(m["tool_calls"]))
        if m["role"] == "tool":
            first = i == 0 or messages[i - 1]["role"] != "tool"
            last = i + 1 == len(messages) or messages[i + 1]["role"] != "tool"
            parts.append("<|im_start|>user" if first else "")
            parts.append(f"\n<tool_response>\n{body}\n</tool_response>")
            parts.append("<|im_end|>\n" if last else "")
            continue
        parts.append(f"<|im_start|>{m['role']}\n{body}<|im_end|>\n")
    parts.append(
        bytes(SCRIPTED_CHAT.generation_prompt(enable_thinking)).decode()
    )
    return "".join(parts)


def scripted_prompt_ids(request: ChatRequest) -> tuple[int, ...]:
    """Byte-level prompt ids of `request` as the scripted client sees it."""
    thinking = request.chat_template_kwargs.get("enable_thinking", True)
    return tuple(scripted_prompt(request.messages, thinking).encode())


def scripted_encode(
    text: str,
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Byte-level ids of `text` and each id's character offsets."""
    ids: list[int] = []
    offsets: list[tuple[int, int]] = []
    for k, ch in enumerate(text):
        for b in ch.encode():
            ids.append(b)
            offsets.append((k, k + 1))
    return tuple(ids), tuple(offsets)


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
    request: ChatRequest,
    reply: ScriptedReply,
    endpoint: str,
    tool_format: str = "hermes",
) -> ChatResult:
    """Turn a scripted reply into a result with byte-level fake token ids.

    Prompt ids are the UTF-8 bytes of `scripted_prompt` (layout
    `SCRIPTED_CHAT`). `raw_text` renders tool calls as hermes
    `<tool_call>` JSON blocks; for `llama3_json` as `; `-joined
    `{"name", "parameters"}` objects with empty content when calls exist
    (vLLM 0.30.0 `Llama3JsonToolParser` returns `content=None`); for
    `mistral` as `[TOOL_CALLS]name[ARGS]{json}`; for `qwen3_coder` as
    `<tool_call>` blocks of `<function=name>` and `<parameter=key>` lines
    (Devstral-Small-2 and Qwen3.5 templates).

    Raises:
        ValueError: On an unknown `tool_format`.
    """
    if tool_format not in SCRIPTED_TOOL_FORMATS:
        raise ValueError(f"tool_format {tool_format!r}")
    k = request.key
    calls = tuple(
        ToolCall(
            id=f"call_{k.agent_id}_{k.round}_{k.loop}_{i}",
            name=name,
            arguments=json.dumps(dict(args), ensure_ascii=False),
        )
        for i, (name, args) in enumerate(reply.tool_calls)
    )
    text = reply.text
    if tool_format == "llama3_json":
        raw = text + "; ".join(
            json.dumps(
                {"name": c.name, "parameters": json.loads(c.arguments)},
                ensure_ascii=False,
            )
            for c in calls
        )
        text = "" if calls else text
    elif tool_format == "mistral":
        raw = text + "".join(
            f"[TOOL_CALLS]{c.name}[ARGS]{c.arguments}" for c in calls
        )
    elif tool_format == "qwen3_coder":
        blocks = "\n".join(_qwen3_coder_call(c) for c in calls)
        raw = text + ("\n\n" if text and calls else "") + blocks
    else:
        raw = text + "".join(
            "<tool_call>\n"
            + json.dumps(
                {"name": c.name, "arguments": json.loads(c.arguments)},
                ensure_ascii=False,
            )
            + "\n</tool_call>"
            for c in calls
        )
    prompt_ids = scripted_prompt_ids(request)
    output_ids = tuple(raw.encode())
    return ChatResult(
        text=text,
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


def _qwen3_coder_call(call: ToolCall) -> str:
    params = "".join(
        f"<parameter={k}>\n"
        f"{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}"
        "\n</parameter>\n"
        for k, v in json.loads(call.arguments).items()
    )
    head = f"<tool_call>\n<function={call.name}>\n"
    return f"{head}{params}</function>\n</tool_call>"


class ScriptedModelClient:
    """Deterministic `ModelClient` for CPU tests.

    The responder runs when `chat` is called (in the caller's order); an
    optional seeded sleep then reshuffles completion order. Reported
    latency is always 0.0 so logs stay byte-identical. `tool_format`
    picks the raw tool-call rendering (`scripted_result`).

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
        tool_format: str = "hermes",
    ):
        if tool_format not in SCRIPTED_TOOL_FORMATS:
            raise ValueError(f"tool_format {tool_format!r}")
        self._responder = responder
        self._delay_seed = delay_seed
        self._max_delay_s = max_delay_s
        self._endpoint = endpoint
        self._tool_format = tool_format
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
        return scripted_result(
            request, reply, self._endpoint, self._tool_format
        )

    async def tokenize_chat(self, request: ChatRequest) -> tuple[int, ...]:
        """Prompt ids `chat` will report for `request`."""
        return scripted_prompt_ids(request)
