"""core/todos —— 待办数据、校验与渲染（零依赖）。

为什么要单独一层：四个模块都要用它 —— `tools`（`todo_write` 写入）、
`runtime`（发现变化并广播事件）、`context`（压缩后重注入）、
`transport` / `entrypoints`（面板与 `/todos` 渲染）。放进任何一层都会制造跨层依赖。

**真相只有一个：会话历史**。模型每次 `todo_write` 的**结果**里带着完整列表，
`last_todos_in(history)` 能把它读回来 —— 所以压缩、`/resume`、无 REPL 的嵌入用法
都不需要为待办发明持久化格式。`TodoBoard` 只是内存里的投影（广播 + 面板用）。

为什么不给模型"隐藏开关"：模型只能靠"全部完成 → 传空列表"收起面板，
这是"完成即收起"，不是逃避提醒的后门（用户想收起用 `/todos clear`）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .messages import Message, ToolMessage

#: 工具名。tools / runtime / 渲染三边都靠它对齐，所以定义在这里而不是各处硬编码。
TODO_TOOL_NAME = "todo_write"

#: 一次最多多少项（超过就是"清单当笔记写"，提醒反而被稀释）
MAX_TODOS = 20
STATUSES = ("pending", "in_progress", "completed")
#: 状态 → 渲染标记（面板 / 快照 / 工具行共用同一套）
STATUS_MARKS = {"completed": "[x]", "in_progress": "[>]", "pending": "[ ]"}


class TodoFormatError(ValueError):
    """入参不合规。工具把它转成 `is_error` 结果，模型据此改正（状态保持不变）。"""


@dataclass(frozen=True)
class TodoItem:
    content: str        # 祈使句："Run tests"
    active_form: str    # 进行时："Running tests"
    status: str         # pending | in_progress | completed

    def to_dict(self) -> dict:
        """wire 形态（工具出参 / 事件落盘）。字段名与入参一致，避免两套拼写。"""
        return {"content": self.content, "activeForm": self.active_form, "status": self.status}

    def line(self) -> str:
        return f"{STATUS_MARKS.get(self.status, STATUS_MARKS['pending'])} {self.content}"


def parse_todos(raw: object) -> tuple[TodoItem, ...]:
    """把工具的 `todos` 参数校验成 `TodoItem` 元组；不合法抛 `TodoFormatError`。

    空列表是**合法**的 —— 它表示"全部完成，收起面板"（不是错误，也不是"没传"）。
    """
    if not isinstance(raw, list):
        raise TodoFormatError("todos must be a list of objects")
    if len(raw) > MAX_TODOS:
        raise TodoFormatError(f"too many todos ({len(raw)} > {MAX_TODOS})")

    items: list[TodoItem] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise TodoFormatError(f"todos[{i}] must be an object")
        content = entry.get("content")
        if not isinstance(content, str) or not content.strip():
            raise TodoFormatError(f"todos[{i}].content must be a non-empty string")
        content = content.strip()
        active = entry.get("activeForm")
        if not isinstance(active, str) or not active.strip():
            raise TodoFormatError(f"todos[{i}].activeForm must be a non-empty string")
        status = entry.get("status")
        if status not in STATUSES:
            raise TodoFormatError(
                f"todos[{i}].status must be one of {'|'.join(STATUSES)}"
            )
        if content in seen:
            raise TodoFormatError(f"duplicate todo content: {content!r}")
        seen.add(content)
        items.append(TodoItem(content=content, active_form=active.strip(), status=status))

    in_progress = [t.content for t in items if t.status == "in_progress"]
    if len(in_progress) > 1:
        raise TodoFormatError(
            f"at most one todo may be in_progress (got {len(in_progress)}: "
            + ", ".join(repr(c) for c in in_progress) + ")"
        )
    return tuple(items)


def summarize(todos) -> str:
    """一行进度摘要：`2/4 completed · Running tests`（空列表 → `cleared`）。

    工具出参、面板标题、`/todos` 都用它，保证"同一份状态只有一种说法"。
    """
    todos = tuple(todos)
    if not todos:
        return "cleared"
    done = sum(1 for t in todos if t.status == "completed")
    active = next((t for t in todos if t.status == "in_progress"), None)
    base = f"{done}/{len(todos)} completed"
    return f"{base} · {active.content}" if active is not None else base


def render_panel(todos, *, max_lines: int | None = 6) -> list[str]:
    """面板 / `/todos` 共用的行渲染。

    `max_lines=None` → 全部行（用户显式要 `/todos` 时不该藏着）；
    否则超出就留 `max_lines - 1` 行 + 一行"... (+N more)" —— 常驻面板永远不占满屏幕。
    """
    lines = [t.line() for t in todos]
    if max_lines is None or len(lines) <= max_lines:
        return lines
    keep = max(0, max_lines - 1)
    return lines[:keep] + [f"... (+{len(lines) - keep} more)"]


class TodoBoard:
    """待办的**内存投影**：工具写它、loop 靠它发现变化、面板读它。

    不加锁：写它的只有 `todo_write`（`concurrency_safe=False`，串行执行）与入口层命令。
    `revision` 每写一次 +1，loop 用它判断"有没有新版本要广播" ——
    这样 runtime 不需要知道哪个工具会写待办（工具名不出现判定逻辑里）。
    """

    def __init__(self) -> None:
        self.todos: tuple[TodoItem, ...] = ()
        self.revision = 0

    def update(self, todos) -> None:
        self.todos = tuple(todos)
        self.revision += 1

    def rebuild(self, todos) -> None:
        """从历史重建（`/resume` 换会话、`/restore` 回滚归档之后）。

        与 `update` 的区别只在于语义：调用方是"重新对齐真相"，不是模型又写了一次。
        """
        self.update(todos or ())

    def clear(self) -> bool:
        """清空面板（用户 `/todos clear`）。返回是否真的变了（空 → 提示"没什么可清"）。"""
        if not self.todos:
            return False
        self.update(())
        return True

    def is_empty(self) -> bool:
        return not self.todos


def last_todos_in(history: list[Message]) -> tuple[TodoItem, ...] | None:
    """从历史里读回**最后一次被接受的**待办；没写过 → None。

    读"结果"而不是读模型发的参数：参数只代表"模型想写什么"，校验不通过就不该算数；
    结果是我们自己写的结构化 JSON，成功才落盘。历史被压缩后这里自然只剩最近的状态。
    """
    call_names: dict[str, str] = {}
    found: tuple[TodoItem, ...] | None = None
    for msg in history:
        calls = getattr(msg, "tool_calls", None)
        if calls:
            for tc in calls:
                call_names[tc.id] = tc.name
            continue
        if not isinstance(msg, ToolMessage):
            continue
        if call_names.get(msg.tool_call_id) != TODO_TOOL_NAME:
            continue
        try:
            payload = json.loads(msg.content)
            found = parse_todos(payload["todos"])
        except (ValueError, TypeError, KeyError):
            continue    # 不是我们的结构化结果（旧格式 / 被截断）→ 跳过，别把面板清空
    return found
