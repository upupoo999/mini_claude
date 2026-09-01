"""BuiltinTool —— core 的 Tool 协议的第一个实现。

Tool 协议在 core/protocols.py 保持纯净（只有契约），
BuiltinTool 在工具层加上 capabilities 权限元数据（策略读取它）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.tools.permissions import ToolCapabilities

Runner = Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]]


@dataclass
class BuiltinTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    capabilities: ToolCapabilities
    _run: Runner

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return await self._run(args, ctx)
