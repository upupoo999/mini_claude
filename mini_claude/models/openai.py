"""OpenAI 兼容模型适配器 —— 实现 core 的 ModelProvider 协议。

职责四件事：
1. serialize：core 的 typed 消息 → OpenAI wire format（dict）
2. 调用：AsyncOpenAI chat.completions.create（流式）
3. parse：把流式 chunk 累加成 core 的 ModelResponse
4. translate：把 provider 异常翻译成 core 的分类错误（`core/errors.py`）

本文件是唯一知道 OpenAI wire format 的地方 —— 也是唯一知道 `openai` 异常类型的地方。
翻译之后，重试策略（`models/retry.py`）只看分类、不看 provider。
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Callable

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAIError,
    Timeout,
)

from mini_claude.config.agent import ModelConfig
from mini_claude.core.errors import (
    ContextOverflowModelError,
    FatalModelError,
    ModelCallError,
    NetworkModelError,
    RateLimitedModelError,
)
from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from mini_claude.core.protocols import Delta, ModelProvider, ModelResponse, Tool, Usage

#: 连接阶段的超时（秒）：TCP/TLS 连不上就是连不上，用不着跟着 read 一起等两分钟。
_CONNECT_TIMEOUT_S = 10.0

try:                                    # openai 3.x 自带的传输层（内嵌的 httpx）
    import httpx2 as _http
except ImportError:                     # pragma: no cover - 老版本用标准 httpx
    try:
        import httpx as _http
    except ImportError:
        _http = None


# ─── 序列化：core 消息 → OpenAI dict ────────────────────────────

def serialize_message(msg: Message) -> dict[str, Any]:
    """把 core 的 typed 消息转成 OpenAI 兼容的 dict。"""
    if isinstance(msg, SystemMessage):
        return {"role": "system", "content": msg.content}
    if isinstance(msg, UserMessage):
        return {"role": "user", "content": msg.content}
    if isinstance(msg, AssistantMessage):
        d: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in msg.tool_calls
            ]
        return d
    if isinstance(msg, ToolMessage):
        return {"role": "tool", "tool_call_id": msg.tool_call_id, "content": msg.content}
    raise ValueError(f"Unknown message type: {type(msg)!r}")


def serialize_tool(tool: Tool) -> dict[str, Any]:
    """把 core 的 Tool 转成 OpenAI function 格式。"""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
        },
    }


# ─── 异常翻译：provider 异常 → core 分类 ────────────────────────

#: 这些 HTTP 状态码算「临时故障」：重试通常有效（429 另有专门分支）
_RETRYABLE_STATUS = frozenset({408, 409, 425, 500, 502, 503, 504, 522, 524, 529})

#: 状态码 → 该做什么（fatal 用；只看 4xx 分不清 400/404）
_STATUS_HINTS = {
    401: "api_key 无效或已过期（检查 config.toml 里的 api_key）",
    403: "该 api_key 无权访问这个模型或接口",
    404: "模型名或 base_url 不存在（检查 model / base_url）",
}

#: 文案兜底：provider 换了异常类型时，靠关键词仍能定性
_NETWORK_KEYWORDS = (
    "connection error", "connection reset", "connection refused", "econnreset",
    "econnrefused", "timed out", "timeout", "socket hang up",
    "temporarily unavailable", "server error", "bad gateway",
    "service unavailable", "502", "503", "504",
)
_RATE_KEYWORDS = ("rate limit", "too many requests", "429")
_OVERFLOW_KEYWORDS = (
    "context_length_exceeded", "context length", "maximum context",
    "too many tokens", "reduce the length",
)


def _retry_after_s(exc: BaseException) -> float | None:
    """取 `Retry-After` 头（秒）。拿不到 / 解析不了 → None（退回本地退避）。

    规范允许该头写成 HTTP-date；provider 实际都用秒数，故只解析数字 ——
    非数字一律 None（不猜）。
    """
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if not headers:
        return None
    try:
        raw = headers.get("retry-after")
    except Exception:                       # 头对象行为异常不该盖过原始错误
        return None
    if raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None
    return value if value >= 0 else None


def _text_has(text: str, keywords: tuple[str, ...]) -> bool:
    return any(k in text for k in keywords)


def _is_overflow(exc: BaseException) -> bool:
    """超窗判定：`code` 优先，其次文案（provider 不一定回 code）。"""
    code = str(getattr(exc, "code", "") or "").lower()
    if "context_length_exceeded" in code:
        return True
    return _text_has(str(exc).lower(), _OVERFLOW_KEYWORDS)


def _translate_status(exc: APIStatusError) -> ModelCallError:
    """按 HTTP 状态码定性。"""
    status = exc.status_code
    detail = str(exc)
    if status == 429:
        return RateLimitedModelError(
            "provider 返回 429", status_code=status,
            retry_after_s=_retry_after_s(exc), detail=detail,
        )
    if status in _RETRYABLE_STATUS or status >= 500:
        return NetworkModelError("provider 暂时不可用", status_code=status, detail=detail)
    if status < 400:                        # 不该发生：兜到未知，别伪装成配置错
        return ModelCallError(
            f"provider 返回异常状态 {status}", status_code=status, detail=detail
        )
    if status == 400 and _is_overflow(exc):
        return ContextOverflowModelError(detail=detail)
    return FatalModelError(
        "provider 拒绝了这次请求", status_code=status, detail=detail,
        hint=_STATUS_HINTS.get(status),
    )


def translate_error(exc: BaseException) -> ModelCallError | None:
    """provider 异常 → `core/errors.py` 的分类错误；**None = 不认识，调用方原样抛出**。

    判定顺序：**异常类型 → `status_code` → 文案兜底**。
    只翻译 `openai` 家族的异常（已经分类过的直接透传）：
    本地编程错误（`ValueError` 之类）不属于"模型调用失败"，
    翻译它只会让真 bug 被当成网络抖动重试掉。
    """
    if isinstance(exc, ModelCallError):
        return exc
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return NetworkModelError("连接 provider 失败", detail=str(exc))
    if isinstance(exc, APIStatusError):
        return _translate_status(exc)
    if _http is not None and isinstance(exc, _http.HTTPError):
        # 传输层错误：SDK 只在**握手**阶段把它包成 APIConnectionError，
        # 迭代流的过程中（读到一半连接被重置）会原样抛出 —— 这里补上分类，
        # 否则用户看到的是一句 httpx 原文，重试策略也认不出来。
        return NetworkModelError("与 provider 的连接中断", detail=str(exc))
    if isinstance(exc, OpenAIError):
        # 没有状态码的 provider 错误：靠文案定性，最后兜到未知（不重试）
        text = str(exc).lower()
        if _text_has(text, _NETWORK_KEYWORDS):
            return NetworkModelError("连接 provider 失败", detail=str(exc))
        if _text_has(text, _RATE_KEYWORDS):
            return RateLimitedModelError("provider 返回限流", detail=str(exc))
        return ModelCallError("provider 返回未分类错误", detail=str(exc))
    return None


# ─── 流式 chunk 累加：→ ModelResponse ──────────────────────────

async def _accumulate_stream(
    stream: AsyncIterator[Any],
    on_delta: Callable[[Delta], None] | None = None,
) -> ModelResponse:
    """把 OpenAI 流式 chunk 累加成完整的 ModelResponse。

    独立成函数，方便用 fake chunks 测试（不需要真实 API）。
    on_delta：每收到 content 增量同步回调（L2 真流式 UI 用；None = 静默攒流）。
    """
    content = ""
    tool_calls_accum: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    usage: Usage | None = None

    async for chunk in stream:
        # usage 可能出现在任何 chunk（通常是最末尾、choices 为空的那个）
        if chunk.usage:
            ptd = getattr(chunk.usage, "prompt_tokens_details", None)
            ctd = getattr(chunk.usage, "completion_tokens_details", None)
            usage = Usage(
                prompt_tokens=chunk.usage.prompt_tokens,
                completion_tokens=chunk.usage.completion_tokens,
                total_tokens=chunk.usage.total_tokens,
                reasoning_tokens=int(getattr(ctd, "reasoning_tokens", None) or 0) if ctd else 0,
                cached_tokens=int(getattr(ptd, "cached_tokens", None) or 0) if ptd else 0,
            )
        if not chunk.choices:
            continue

        choice = chunk.choices[0]
        delta = choice.delta

        if delta and delta.content:
            content += delta.content
            if on_delta is not None:
                on_delta(Delta(text=delta.content))

        if delta and delta.tool_calls:
            for tc in delta.tool_calls:
                acc = tool_calls_accum.setdefault(
                    tc.index, {"id": "", "name": "", "arguments": ""}
                )
                if tc.id:
                    acc["id"] = tc.id
                if tc.function and tc.function.name:
                    acc["name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    acc["arguments"] += tc.function.arguments

        if choice.finish_reason:
            finish_reason = choice.finish_reason

    # 组装 tool_calls（按 index 排序，保证顺序稳定）
    tool_calls: list[ToolCall] = []
    for idx in sorted(tool_calls_accum):
        acc = tool_calls_accum[idx]
        try:
            args = json.loads(acc["arguments"]) if acc["arguments"] else {}
        except json.JSONDecodeError:
            args = {}
        tool_calls.append(ToolCall(id=acc["id"], name=acc["name"], arguments=args))

    return ModelResponse(
        content=content or None,
        tool_calls=tuple(tool_calls),
        finish_reason=finish_reason,
        usage=usage,
    )


# ─── Provider 实现 ──────────────────────────────────────────────

class OpenAIModelProvider:
    """OpenAI 兼容后端的 ModelProvider 实现。"""

    def __init__(self, config: ModelConfig):
        self._config = config
        # 显式拒绝「没有 key」：否则 openai SDK 会自己回落读 $OPENAI_API_KEY，
        # 绕开「配置只来自 config.toml」的约定（本地无鉴权服务可填占位串）。
        if not config.api_key:
            raise ValueError(
                "缺少 model.api_key：请在 ~/.mini_claude/config.toml 中配置"
                "（本地无鉴权的服务填任意占位串即可）"
            )
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            max_retries=0,          # 重试权归 models/retry.py：SDK 自己的重试不带事件、不可观测
            **self._timeout_kwargs(config.timeout_s),
        )

    @staticmethod
    def _timeout_kwargs(timeout_s: float | None) -> dict[str, Any]:
        """HTTP 超时：不给就**不传**（吃 SDK 默认 read=600s），给了就管住 read/write/pool。

        为什么要显式管：SDK 默认允许单次请求静默 10 分钟，而账本 / 事件只在调用*返回*时
        才写一行 —— 用户看到的是"卡住了、什么都不知道"（2026-09-21 实测）。收紧之后，
        挂起会在 `timeout_s` 秒变成 `APITimeoutError` → 翻译成可重试的网络错误，
        由 `models/retry.py` 带着事件退避重试。
        """
        if timeout_s is None:
            return {}
        return {"timeout": Timeout(
            connect=min(_CONNECT_TIMEOUT_S, timeout_s),
            read=timeout_s,
            write=timeout_s,
            pool=timeout_s,
        )}

    async def complete(
        self,
        messages: list[Message],
        tools: list[Tool] | None = None,
    ) -> ModelResponse:
        return await self.stream(messages, tools, on_delta=None)

    async def stream(
        self,
        messages: list[Message],
        tools: list[Tool] | None = None,
        on_delta: Callable[[Delta], None] | None = None,
    ) -> ModelResponse:
        payload = [serialize_message(m) for m in messages]
        tool_schemas = [serialize_tool(t) for t in tools] if tools else None

        # 先铺 extra（用户自定义参数），再覆盖程序自身控制的字段——
        # 保证 model / messages / stream 这些结构字段不会被配置意外改写。
        kwargs: dict[str, Any] = dict(self._config.extra)
        kwargs.update({
            "model": self._config.name,
            "messages": payload,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        if tool_schemas:
            kwargs["tools"] = tool_schemas

        # 出口守卫：从这一层往外的异常一律是 core 的分类错误（翻译不了的原样抛出）。
        # 覆盖两段：create() 的握手失败，以及迭代流的过程中的断流。
        try:
            stream = await self._client.chat.completions.create(**kwargs)
            return await _accumulate_stream(stream, on_delta=on_delta)
        except Exception as exc:
            translated = translate_error(exc)
            if translated is None:
                raise
            raise translated from exc

    async def close(self) -> None:
        """显式关闭底层 httpx 客户端（避免收尾时 async 生成器 GC 噪音）。"""
        await self._client.close()
