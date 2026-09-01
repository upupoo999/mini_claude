"""ToolRegistry —— 工具通讯录。

只做纯查找。旧版的 deferred / activate / search_deferred 逻辑去掉——
「哪些工具给模型看」由 loop 根据模式决定（Day 4），registry 不掺和。
"""
from __future__ import annotations

from .base import BuiltinTool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BuiltinTool] = {}

    def register(self, tool: BuiltinTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BuiltinTool | None:
        return self._tools.get(name)

    def list_enabled(self, names: list[str]) -> list[BuiltinTool]:
        """按 AgentConfig.tools 的名字列表过滤出工具实例。"""
        return [t for n in names if (t := self._tools.get(n))]

    def is_parallel_safe(self, name: str) -> bool:
        """该工具是否可并行执行（读取 capabilities.concurrency_safe）。

        供 loop 做受控并行：只对只读工具 gather，run_shell/write/edit 保持串行。
        """
        tool = self._tools.get(name)
        return bool(tool and getattr(tool, "capabilities", None) and tool.capabilities.concurrency_safe)
