"""OpenAI 兼容模型适配器 —— 实现 core 的 ModelProvider 协议。

职责三件事：
1. serialize：core 的 typed 消息 → OpenAI wire format（dict）
2. 调用：AsyncOpenAI chat.completions.create（流式）
3. parse：把流式 chunk 累加成 core 的 ModelResponse

本文件是唯一知道 OpenAI wire format 的地方。
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Callable

from openai import AsyncOpenAI

from mini_claude.config.agent import ModelConfig
from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from mini_claude.core.protocols import Delta, ModelProvider, ModelResponse, Tool, Usage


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
        # 绕开「配置只来自 config.json」的约定（本地无鉴权服务可填占位串）。
        if not config.api_key:
            raise ValueError(
                "缺少 model.api_key：请在 ~/.mini_claude/config.json 中配置"
                "（本地无鉴权的服务填任意占位串即可）"
            )
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
        )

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

        stream = await self._client.chat.completions.create(**kwargs)
        return await _accumulate_stream(stream, on_delta=on_delta)

    async def close(self) -> None:
        """显式关闭底层 httpx 客户端（避免收尾时 async 生成器 GC 噪音）。"""
        await self._client.close()
