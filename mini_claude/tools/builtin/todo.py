"""todo_write —— 模型自己的任务清单（W6-T5）。

为什么要这个工具：长任务里模型会跑偏（忘记做到第几步、把刚读过的文件再读一遍），
用户也看不到进度。工具把计划**外化**成结构化状态，状态栏 / 提醒 / 压缩后重注入
都从同一份状态读 —— 这是"看得见的进度"的地基。

权限：`read_only=True`（只改 agent 自己的会话状态，对用户系统零副作用 → 不触发审批）、
`plan_safe=True`（Plan 模式与待办正交，两者可同时用）、`pinned=True`（所在工具回合
不参与压缩 —— 待办是常驻状态，丢了它模型就丢规划）。`concurrency_safe=False`：
写状态必须串行，否则同轮多次调用的先后顺序不可保证，广播顺序也会乱。
"""
from __future__ import annotations

import json

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.core.todos import (
    TODO_TOOL_NAME,
    TodoBoard,
    TodoFormatError,
    parse_todos,
    summarize,
)
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities

#: 工具描述本身就是给模型的引导（对齐 Claude Code 的措辞；引导一致性见 W6-T6）
DESCRIPTION = (
    "Creates and manages a structured todo list for the current session. "
    "Tracks task status and progress. Each call replaces the current todo list "
    "with the provided list. Use proactively for any task with 3 or more "
    "distinct steps; skip planning for simple or single-step tasks. Mark a task "
    "in_progress before starting it and completed immediately after finishing. "
    "Keep exactly one task in_progress at a time. After updating, do not repeat "
    "the full list - summarize what changed and what is next. "
    "Pass an empty list once everything is done (the panel is hidden)."
)

INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "todos": {
            "type": "array",
            "description": "The full todo list (replaces the previous one).",
            "items": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": 'Imperative description, for example "Run tests"',
                    },
                    "activeForm": {
                        "type": "string",
                        "description": 'Present continuous form, for example "Running tests"',
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "completed"],
                    },
                },
                "required": ["content", "activeForm", "status"],
            },
        }
    },
    "required": ["todos"],
}


def _result_payload(todos) -> str:
    """工具出参：**结构化** JSON（状态栏 / 提醒 / 重建都靠它从历史里读回来）。

    比"Todos updated (2/4)"多花几十个 token，换来的是：历史自带状态快照，
    压缩后、`/resume` 后、第三方消费事件流时都不用重放工具调用。
    """
    payload = {"summary": summarize(todos), "todos": [t.to_dict() for t in todos]}
    return json.dumps(payload, ensure_ascii=False)


def make_todo_write_tool(board: TodoBoard) -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        try:
            todos = parse_todos(args.get("todos"))
        except TodoFormatError as e:
            # 整条拒绝，不做"部分生效"：状态悄悄变了而模型以为没变，比报错难查得多
            return ToolResult(ok=False, is_error=True, output=f"todo_write rejected: {e}")
        board.update(todos)
        return ToolResult(ok=True, output=_result_payload(todos))

    return BuiltinTool(
        name=TODO_TOOL_NAME,
        description=DESCRIPTION,
        input_schema=INPUT_SCHEMA,
        capabilities=ToolCapabilities(
            read_only=True,        # 只改会话内状态 → 默认放行
            plan_safe=True,
            pinned=True,           # 常驻状态：所在工具回合免疫压缩
            concurrency_safe=False,
        ),
        _run=_run,
    )
