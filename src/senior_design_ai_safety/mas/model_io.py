"""vLLM chat client of the MAS sandbox: exact bodies, owned retries, witness.

Requests go to in-job vLLM 0.30.0 OpenAI-compatible servers over httpx
(`trust_env=False`, no SDK retries). Each attempt is recorded by the raw
HTTP witness (request body + response JSON) independently of the event
log. Agents are routed stickily to same-model endpoints by
`derive_seed(episode_id, agent_id)` so their growing prefixes stay in one
prefix cache; in-flight requests per endpoint are capped by a semaphore.
`tokenize_chat` renders a request's prompt ids before it is sent through
the server's `/tokenize` endpoint, which shares the chat-completions
render path (vLLM 0.30.0 `entrypoints/serve/tokenize/serving.py`:
`OnlineRenderer.preprocess_chat`, same template, tools and kwargs).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from loguru import logger

from senior_design_ai_safety.mas.client import (
    ChatRequest,
    ChatResult,
    ContextLengthError,
    ModelAPIError,
    RequestKey,
    ToolCall,
)
from senior_design_ai_safety.mas.seeding import derive_seed

CHAT_PATH = "/chat/completions"
TOKENIZE_PATH = "/tokenize"
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
CONTEXT_LENGTH_MARKER = "maximum context length"
CONTEXT_LENGTH_PARAMS = frozenset({"input_tokens", "input_text"})
DEFAULT_MAX_NUM_SEQS = 256
KV_FRACTION = 0.8
STAT_METRICS: Mapping[str, str] = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_cache_usage": "vllm:kv_cache_usage_perc",
    "prefix_cache_queries": "vllm:prefix_cache_queries",
    "prefix_cache_hits": "vllm:prefix_cache_hits",
    "preemptions": "vllm:num_preemptions",
}

_KV_CACHE_RE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
_SAMPLE_RE = re.compile(
    r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)(?:\s+\S+)?$"
)

Witness = Callable[[Mapping[str, Any]], None]
Decode = Callable[[Sequence[int]], str]
Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class ChatEndpoint:
    """One OpenAI-compatible server.

    Attributes:
        base_url: `http://host:port/v1`.
        api_key: Bearer token (never logged or witnessed).
        model: Served model name (the Hub id).
        cap: Max in-flight requests.
    """

    base_url: str
    api_key: str
    model: str
    cap: int

    def __post_init__(self) -> None:
        if self.cap < 1:
            raise ValueError(f"endpoint cap must be >= 1, got {self.cap}")
        if not self.base_url.endswith("/v1"):
            raise ValueError(f"base_url {self.base_url!r} must end in /v1")

    @property
    def root(self) -> str:
        """Server root (for `/metrics`)."""
        return self.base_url.removesuffix("/v1")


def parse_kv_cache_tokens(log_text: str) -> int:
    """Return N from the last `GPU KV cache size: N tokens` log line.

    Raises:
        ValueError: If the server log has no such line.
    """
    found = _KV_CACHE_RE.findall(log_text)
    if not found:
        raise ValueError("no 'GPU KV cache size' line in the server log")
    return int(found[-1].replace(",", ""))


def concurrency_cap(
    kv_tokens: int,
    request_tokens: int,
    *,
    max_num_seqs: int = DEFAULT_MAX_NUM_SEQS,
    kv_fraction: float = KV_FRACTION,
) -> int:
    """In-flight cap: min(max_num_seqs, floor(kv_fraction * KV / L90)).

    Args:
        kv_tokens: Server KV-cache capacity in tokens.
        request_tokens: 90th-percentile prompt + max_tokens of a request.
        max_num_seqs: Server `max_num_seqs`.
        kv_fraction: Share of the KV cache to fill.

    Raises:
        ValueError: If the KV cache cannot hold one such request.
    """
    if kv_tokens < 1 or request_tokens < 1 or max_num_seqs < 1:
        raise ValueError("kv_tokens, request_tokens, max_num_seqs must be >0")
    by_kv = math.floor(kv_fraction * kv_tokens / request_tokens)
    if by_kv < 1:
        raise ValueError(
            f"KV cache of {kv_tokens} tokens cannot hold a "
            f"{request_tokens}-token request at fraction {kv_fraction}"
        )
    return min(max_num_seqs, by_kv)


def route(endpoints: Sequence[ChatEndpoint], key: RequestKey) -> ChatEndpoint:
    """Sticky endpoint of an agent: `derive_seed(episode, agent) % k`."""
    if not endpoints:
        raise ValueError("no endpoints to route to")
    return endpoints[derive_seed(key.episode_id, key.agent_id) % len(endpoints)]


def parse_chat_response(
    payload: Mapping[str, Any],
    *,
    endpoint: str,
    attempts: int,
    latency_s: float,
    decode: Decode | None = None,
) -> ChatResult:
    """Build a `ChatResult` from a vLLM chat completion JSON body.

    Raises:
        KeyError, TypeError, IndexError: On a malformed body.
    """
    choice = payload["choices"][0]
    message = choice["message"]
    calls = tuple(
        ToolCall(
            id=c["id"],
            name=c["function"]["name"],
            arguments=c["function"]["arguments"],
        )
        for c in message.get("tool_calls") or ()
    )
    prompt_ids = payload.get("prompt_token_ids")
    token_ids = choice.get("token_ids")
    usage = payload["usage"]
    raw_text = None
    if decode is not None and token_ids is not None:
        raw_text = decode(token_ids)
    return ChatResult(
        text=message.get("content") or "",
        tool_calls=calls,
        finish_reason=choice["finish_reason"],
        prompt_token_ids=None if prompt_ids is None else tuple(prompt_ids),
        token_ids=None if token_ids is None else tuple(token_ids),
        prompt_tokens=int(usage["prompt_tokens"]),
        completion_tokens=int(usage["completion_tokens"]),
        endpoint=endpoint,
        attempts=attempts,
        latency_s=latency_s,
        response_id=str(payload.get("id", "")),
        reasoning=message.get("reasoning"),
        raw_text=raw_text,
    )


def _error_info(payload: Any) -> tuple[str, str | None]:
    if isinstance(payload, Mapping) and isinstance(
        payload.get("error"), Mapping
    ):
        err = payload["error"]
        return str(err.get("message", "")), err.get("param")
    return str(payload)[:2000], None


def _is_context_length(status: int, payload: Any) -> bool:
    if status != 400:
        return False
    message, param = _error_info(payload)
    return CONTEXT_LENGTH_MARKER in message or param in CONTEXT_LENGTH_PARAMS


class VllmChatClient:
    """`ModelClient` over vLLM OpenAI-compatible endpoints.

    Retries (up to `request.max_attempts`, same body and seed) cover
    timeouts, transport errors and HTTP 408/429/5xx; a context-length 400
    raises `ContextLengthError` at once; other errors raise
    `ModelAPIError`. Use as an async context manager.
    """

    def __init__(
        self,
        endpoints: Sequence[ChatEndpoint],
        *,
        decode: Decode | None = None,
        witness: Witness | None = None,
        backoff_s: float = 1.0,
        connect_timeout_s: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
    ):
        if not endpoints:
            raise ValueError("VllmChatClient needs at least one endpoint")
        urls = [e.base_url for e in endpoints]
        if len(set(urls)) != len(urls):
            raise ValueError(f"duplicate endpoints {urls}")
        self._by_model: dict[str, list[ChatEndpoint]] = {}
        for e in endpoints:
            self._by_model.setdefault(e.model, []).append(e)
        self._decode = decode
        self._witness = witness
        self._backoff_s = backoff_s
        self._connect_timeout_s = connect_timeout_s
        self._sleep = sleep
        self._sem = {e.base_url: asyncio.Semaphore(e.cap) for e in endpoints}
        self._http = {
            e.base_url: httpx.AsyncClient(
                base_url=e.base_url,
                headers={"Authorization": f"Bearer {e.api_key}"},
                limits=httpx.Limits(
                    max_connections=e.cap, max_keepalive_connections=e.cap
                ),
                timeout=httpx.Timeout(300.0, connect=connect_timeout_s),
                trust_env=False,
                transport=transport,
            )
            for e in endpoints
        }

    async def __aenter__(self) -> VllmChatClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close every HTTP connection pool."""
        for http in self._http.values():
            await http.aclose()

    def check_models(self, models: Sequence[str]) -> None:
        """Raise ValueError unless every model has an endpoint."""
        missing = sorted(set(models) - set(self._by_model))
        if missing:
            raise ValueError(
                f"no endpoint serves {missing}; have {sorted(self._by_model)}"
            )

    def endpoint_for(self, request: ChatRequest) -> ChatEndpoint:
        """The sticky endpoint of the request's agent."""
        self.check_models([request.model])
        return route(self._by_model[request.model], request.key)

    async def chat(self, request: ChatRequest) -> ChatResult:
        """Return the completion; retries are bounded and witnessed.

        Raises:
            ContextLengthError: The prompt exceeds the context window.
            ModelAPIError: The request failed after its attempts.
        """
        ep = self.endpoint_for(request)
        body = request.body()
        content = json.dumps(body, ensure_ascii=False).encode()
        timeout = httpx.Timeout(
            request.timeout_s, connect=self._connect_timeout_s
        )
        last = ""
        for attempt in range(1, request.max_attempts + 1):
            if attempt > 1:
                await self._sleep(self._backoff_s * 2 ** (attempt - 2))
            record: dict[str, Any] = {
                "key": str(request.key),
                "episode_id": request.key.episode_id,
                "agent_id": request.key.agent_id,
                "round": request.key.round,
                "loop": request.key.loop,
                "attempt": attempt,
                "endpoint": ep.base_url,
                "request": body,
                "status": None,
                "response": None,
                "error": None,
                "wall_ts": time.time(),
            }
            t0 = time.monotonic()
            try:
                async with self._sem[ep.base_url]:
                    resp = await self._http[ep.base_url].post(
                        CHAT_PATH,
                        content=content,
                        headers={"Content-Type": "application/json"},
                        timeout=timeout,
                    )
            except httpx.HTTPError as err:
                record["latency_s"] = time.monotonic() - t0
                record["error"] = f"{type(err).__name__}: {err}"
                self._witness_record(record)
                last = record["error"]
                logger.warning("{} attempt {}: {}", request.key, attempt, last)
                continue
            latency = time.monotonic() - t0
            record["latency_s"] = latency
            record["status"] = resp.status_code
            try:
                payload = resp.json()
            except ValueError:
                payload = None
                record["error"] = "response is not JSON"
                record["response_text"] = resp.text[:20000]
            record["response"] = payload
            self._witness_record(record)
            if resp.status_code == 200 and payload is not None:
                return self._result(request, payload, ep, attempt, latency)
            if _is_context_length(resp.status_code, payload):
                msg, _ = _error_info(payload)
                raise ContextLengthError(f"{request.key}: {msg}", attempt)
            last = f"HTTP {resp.status_code}: {_error_info(payload)[0]}"
            if resp.status_code not in RETRY_STATUS:
                raise ModelAPIError(f"{request.key}: {last}", attempt)
            logger.warning("{} attempt {}: {}", request.key, attempt, last)
        raise ModelAPIError(
            f"{request.key}: failed after {request.max_attempts} attempts: "
            f"{last}",
            request.max_attempts,
        )

    async def tokenize_chat(self, request: ChatRequest) -> tuple[int, ...]:
        """Prompt ids the request's sticky server renders for it.

        Same messages, tools and chat-template kwargs as `chat`, with the
        generation prompt and no extra special tokens; not witnessed.
        Retries like `chat`.

        Raises:
            ModelAPIError: The server did not tokenize after the
                request's attempts.
        """
        ep = self.endpoint_for(request)
        chat = request.body()
        body = {
            "model": chat["model"],
            "messages": chat["messages"],
            "add_generation_prompt": True,
            "add_special_tokens": False,
            "chat_template_kwargs": chat["chat_template_kwargs"],
        }
        if "tools" in chat:
            body["tools"] = chat["tools"]
        timeout = httpx.Timeout(
            request.timeout_s, connect=self._connect_timeout_s
        )
        last = ""
        for attempt in range(1, request.max_attempts + 1):
            if attempt > 1:
                await self._sleep(self._backoff_s * 2 ** (attempt - 2))
            try:
                async with self._sem[ep.base_url]:
                    resp = await self._http[ep.base_url].post(
                        f"{ep.root}{TOKENIZE_PATH}", json=body, timeout=timeout
                    )
            except httpx.HTTPError as err:
                last = f"{type(err).__name__}: {err}"
                logger.warning("{} tokenize {}: {}", request.key, attempt, last)
                continue
            if resp.status_code == 200:
                try:
                    return tuple(int(i) for i in resp.json()["tokens"])
                except (ValueError, KeyError, TypeError) as err:
                    raise ModelAPIError(
                        f"{request.key}: malformed tokenize reply: {err!r}",
                        attempt,
                    ) from err
            last = f"HTTP {resp.status_code}: {resp.text[:2000]}"
            if resp.status_code not in RETRY_STATUS:
                raise ModelAPIError(f"{request.key}: tokenize {last}", attempt)
            logger.warning("{} tokenize {}: {}", request.key, attempt, last)
        raise ModelAPIError(
            f"{request.key}: tokenize failed after {request.max_attempts} "
            f"attempts: {last}",
            request.max_attempts,
        )

    def _witness_record(self, record: Mapping[str, Any]) -> None:
        if self._witness is not None:
            self._witness(record)

    def _result(
        self,
        request: ChatRequest,
        payload: Mapping[str, Any],
        ep: ChatEndpoint,
        attempt: int,
        latency: float,
    ) -> ChatResult:
        try:
            result = parse_chat_response(
                payload,
                endpoint=ep.base_url,
                attempts=attempt,
                latency_s=latency,
                decode=self._decode,
            )
        except (KeyError, TypeError, IndexError) as err:
            raise ModelAPIError(
                f"{request.key}: malformed response: {err!r}", attempt
            ) from err
        if request.return_token_ids and (
            result.prompt_token_ids is None or result.token_ids is None
        ):
            raise ModelAPIError(
                f"{request.key}: server withheld token ids", attempt
            )
        return result


def parse_prometheus(
    text: str, metrics: Mapping[str, str] = STAT_METRICS
) -> dict[str, float | None]:
    """Sum Prometheus samples per metric (counters also as `_total`).

    Returns:
        Stat name -> summed value; None if the metric is absent.
    """
    wanted: dict[str, str] = {}
    for stat, name in metrics.items():
        wanted[name] = stat
        wanted[f"{name}_total"] = stat
    out: dict[str, float | None] = dict.fromkeys(metrics)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE_RE.match(line.strip())
        if m is None or m.group(1) not in wanted:
            continue
        stat = wanted[m.group(1)]
        out[stat] = (out[stat] or 0.0) + float(m.group(3))
    return out


class MetricsPoller:
    """Polls each endpoint's `/metrics` into `server_stats` records.

    Records go to `sink`, never into an `EventLog` (single writer). A
    failed poll is recorded with its error and logged.
    """

    def __init__(
        self,
        endpoints: Sequence[ChatEndpoint],
        sink: Callable[[Mapping[str, Any]], None],
        *,
        interval_s: float = 10.0,
        timeout_s: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if interval_s <= 0:
            raise ValueError("interval_s must be > 0")
        self._endpoints = tuple(endpoints)
        self._sink = sink
        self._interval_s = interval_s
        self._http = httpx.AsyncClient(
            timeout=timeout_s, trust_env=False, transport=transport
        )
        self.n_polls = 0

    async def poll_once(self) -> list[dict[str, Any]]:
        """Poll every endpoint once and send the records to the sink."""
        records = []
        for ep in self._endpoints:
            record: dict[str, Any] = {
                "kind": "server_stats",
                "wall_ts": time.time(),
                "endpoint": ep.base_url,
                "model": ep.model,
                "error": None,
            }
            try:
                resp = await self._http.get(
                    f"{ep.root}/metrics",
                    headers={"Authorization": f"Bearer {ep.api_key}"},
                )
                resp.raise_for_status()
                record.update(parse_prometheus(resp.text))
            except httpx.HTTPError as err:
                record["error"] = f"{type(err).__name__}: {err}"
                logger.warning("metrics poll {}: {}", ep.base_url, err)
            self._sink(record)
            records.append(record)
        self.n_polls += 1
        return records

    async def run(self, stop: asyncio.Event) -> None:
        """Poll every `interval_s` until `stop` is set, then once more."""
        while not stop.is_set():
            await self.poll_once()
            try:
                await asyncio.wait_for(stop.wait(), self._interval_s)
            except TimeoutError:
                continue
        await self.poll_once()

    async def aclose(self) -> None:
        """Close the HTTP client."""
        await self._http.aclose()
