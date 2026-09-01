"""MockModel —— 无 API 的模型实现，用于测试 loop 与集成测试。

按脚本依次返回 tool_calls 或最终文本，模拟真实模型的 agentic 行为。
"""
from __future__ import annotations

from typing import Any, Callable

from mini_claude.core.messages import Message, ToolCall
from mini_claude.core.protocols import Delta, ModelProvider, ModelResponse, Tool, Usage


class MockModel:
    """脚本化模型：script 里每个元素要么是 [(tool_name, args), ...]（工具回合），
    要么是 str（最终回答）。"""

    def __init__(self, script: list[Any]):
        self._script = list(script)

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
        """Mock 流式：有 content 时按字符回调 on_delta（模拟真实逐字）。"""
        step = self._script.pop(0)
        if isinstance(step, str):
            if on_delta is not None:
                for ch in step:
                    on_delta(Delta(text=ch))
            return ModelResponse(
                content=step, tool_calls=(), finish_reason="stop", usage=Usage(1, 1, 2)
            )
        tool_calls = tuple(
            ToolCall(id=f"mock-{i}", name=name, arguments=args)
            for i, (name, args) in enumerate(step)
        )
        return ModelResponse(
            content=None, tool_calls=tool_calls, finish_reason="tool_calls", usage=Usage(1, 1, 2)
        )

    @property
    def remaining(self) -> int:
        return len(self._script)
