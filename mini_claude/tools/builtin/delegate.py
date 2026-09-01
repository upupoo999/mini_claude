"""delegate_task —— 委托只读探索子 agent（上下文隔离）。

- 主 agent 把大范围探索丢给独立上下文的子 agent，结果只回传一段文本
- 标记 concurrency_safe=True：一轮发多个 delegate 会并行执行（受控并行）
- 标记 read_only=True：子 agent 本身只读 → 自动放行，不弹权限
- 子 agent 里没有 delegate_task → 嵌套天然禁止
"""
from __future__ import annotations

import sys

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.runtime.subagent import SubAgentRunner
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities


def _default_progress(done: int, total: int) -> None:
    """CLI 进度提示：\r 覆盖当前行（青色），完成后换行。"""
    sys.stdout.write(f"\r\033[36m⏳ 子 Agent 探索中... ({done}/{total} 轮)\033[0m")
    sys.stdout.flush()
    if done >= total:
        sys.stdout.write("\n")


def make_delegate_task_tool(runner: SubAgentRunner) -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        task = str(args.get("task", "")).strip()
        if not task:
            return ToolResult(ok=False, is_error=True, output="Error: delegate_task 需要 task")
        try:
            report = await runner(task, ctx.cwd, _default_progress)
        except Exception as e:
            return ToolResult(
                ok=False, is_error=True,
                output=f"Subagent failed: {type(e).__name__}: {e}",
            )
        return ToolResult(ok=True, output=report)

    return BuiltinTool(
        name="delegate_task",
        description=(
            "Delegate a focused exploration/investigation to a subagent that runs "
            "in an ISOLATED read-only context; only its final report returns. "
            "Use for large multi-file investigation, understanding unfamiliar code, "
            "or parallel investigation of independent areas. The subagent cannot "
            "edit files or run mutating commands."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "What to investigate"},
            },
            "required": ["task"],
        },
        capabilities=ToolCapabilities(
            read_only=True,      # 子 agent 只读 → 自动放行
            plan_safe=True,
            concurrency_safe=True,  # 一轮多个 delegate 并行
        ),
        _run=_run,
    )
