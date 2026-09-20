"""context/todo_inject —— 压缩后把待办快照补回上下文（`CompressObserver` 实现）。

为什么需要：压缩会把旧轮次换成摘要，模型可能就此忘了"计划走到哪一步"。
待办所在回合声明了 `pinned`，轮内裁剪（L2(a)）不会动它；但丢整轮（L2(b)）是按轮切的，
连 pinned 回合一起走 —— 所以压缩后补一条快照，比"猜哪些情况会丢"可靠。

为什么**无条件**补（而不是"发现丢了才补"）：判断"到底丢没丢"要重新扫一遍历史找
`todo_write` 结果，成本比多注入几十个 token 高；而漏判的代价（模型忘了计划、
从头重来）远比多一条快照严重。板子为空时什么都不补，所以没启用待办的装配零成本。
"""
from __future__ import annotations

from mini_claude.core.protocols import CompressEvent, ContextItem
from mini_claude.core.todos import TodoBoard, render_snapshot


class TodoSnapshotInjector:
    """压缩刚发生时产出待办快照；装配层把它当普通注入项，下一轮注入一次。"""

    def __init__(self, board: TodoBoard) -> None:
        self._board = board

    async def after_compress(self, event: CompressEvent) -> list[ContextItem]:
        if self._board.is_empty():
            return []
        return [
            ContextItem(
                kind="todo",
                text=(
                    "# Current todos (snapshot after context compression)\n"
                    + render_snapshot(self._board.todos)
                ),
            )
        ]
