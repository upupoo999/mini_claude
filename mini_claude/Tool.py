from dataclasses import dataclass
from typing import Any, Callable
from .schemas import ToolResult, ToolContext


Runner = Callable[[dict[str, Any], ToolContext], ToolResult]

@dataclass(slots=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    run: Runner

    read_only: bool = False #权限放行、并发执行、plan mode 可用性。
    concurrency_safe: bool = False #控制：能否与其他工具同时执行。
    plan_safe: bool = False #控制：plan mode 下是否可用。
    is_destructive: bool = False #控制：是否弹二次确认。
    deferred: bool = False # 控制：是否默认不发给模型，enter_plan_mode，exit_plan_mode，tool_search
    custom_permissions: Callable | None = None #控制：完全自定义的权限逻辑，替代字段驱动判断。
    prompt_guide: str | None = None #控制：是否在 system prompt 中注入工具使用指南。


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._activated: set[str] = set()

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def activate(self, name: str) -> None:
        """激活一个 deferred 工具，使其出现在 API schema 中。"""
        self._activated.add(name)

    def deactivate(self, name: str) -> None:
        """将工具退回 deferred 状态。"""
        self._activated.discard(name)

    def list_active(self) -> list[ToolDefinition]:
        """返回非 deferred 或已激活的工具。"""
        return [t for t in self._tools.values()
                if not t.deferred or t.name in self._activated]

    def list_deferred(self) -> list[str]:
        """返回未激活的 deferred 工具名。替代 get_deferred_tool_names()。"""
        return [t.name for t in self._tools.values()
                if t.deferred and t.name not in self._activated]

    def search_deferred(self, query: str) -> list[dict]:
        """按名称/描述搜索 deferred 工具，匹配到就激活，返回 schema。
        替代 tools.py 里 execute_tool 的 tool_search 硬编码分支。"""
        q = query.lower()
        matches = [t for t in self._tools.values()
                    if t.deferred
                    and t.name not in self._activated
                    and (q in t.name.lower() or q in (t.description or "").lower())]
        if not matches:
            return []
        for m in matches:
            self._activated.add(m.name)
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in matches
        ]
    
    def to_api_format(self) -> list[dict]:
        """动态生成 Anthropic API 工具列表。替代手写 tool_definitions 列表。"""
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in self.list_active()
        ]