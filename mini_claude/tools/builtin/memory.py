"""write_memory —— 长期记忆工具（极简版：整文件注入 + 同 topic 覆盖）。

权限：不算危险操作 —— 只改 agent 自己的工作记忆，对用户系统无副作用。

依赖方向（W3-T2）：本模块**不** import context。写入动作由 `MemoryWriter`
回调注入（bootstrap 传 `context.memory.append_memory`），否则 tools ↔ context
会形成 peer 依赖，两边都不能单独测试。
"""
from __future__ import annotations

from mini_claude.core.protocols import MemoryWriter, ToolContext, ToolResult
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities


def make_write_memory_tool(writer: MemoryWriter) -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        content = args.get("content", "").strip()
        if not content:
            return ToolResult(ok=False, is_error=True, output="Error: content is required")
        topic = args.get("topic") or None
        try:
            summary = writer(content, topic, ctx.cwd)
            return ToolResult(ok=True, output=summary)
        except OSError as e:
            return ToolResult(ok=False, is_error=True, output=f"Error writing memory: {e}")

    return BuiltinTool(
        name="write_memory",
        description=(
            "Save a fact to long-term memory (.mini_claude/memory.md). "
            "Use when the user asks you to remember something or a key decision "
            "should persist across sessions. Pass topic (e.g. tech_stack) to "
            "overwrite the previous value of that topic."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "The fact or decision to remember"},
                "topic": {"type": "string", "description": "Optional topic key; same topic overwrites the old value"},
            },
            "required": ["content"],
        },
        capabilities=ToolCapabilities(
            read_only=True,   # 只改 agent 自己的工作记忆，对用户系统无副作用 → 自动放行
            plan_safe=True,
            concurrency_safe=False,
        ),
        _run=_run,
    )
