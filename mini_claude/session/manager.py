"""SessionManager —— 消息历史 owner。

loop 通过它追加消息；snapshot/rollback 用于中断回滚（旧 chat() 的快照逻辑搬来）。
"""
from __future__ import annotations

import time
import uuid

from typing import Any

from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)


class SessionManager:
    def __init__(
        self,
        system_prompt: str = "",
        *,
        session_id: str = "",
        state: object | None = None,
        meta: dict[str, Any] | None = None,
    ):
        # 会话 id：归档命名空间与会话落盘文件名都用它。
        # 缺省自生成唯一 id —— 经 session_factory 创建的会话（一次性 / benchmark）
        # 因此不会共用归档目录（W4-T1）。
        self.session_id = session_id or f"s-{time.strftime('%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        # 会话级不透明状态（本环节放 CompressionState：W4-T4）。
        # session 不 import context，只负责存取 —— 生命周期与历史绑定由 loop 保证。
        self.state = state
        # 跟随会话落盘的元数据（如 last_usage）。loop 写，entrypoints 存。
        self.meta: dict[str, Any] = dict(meta or {})
        # 历史版本：整体替换（restore / replace / rollback）时 +1。
        # 压缩的 usage 基线据此判断"历史是否已被换掉"（W4-T4）。
        self.revision = 0
        self._history: list[Message] = []
        if system_prompt:
            self._history.append(SystemMessage(content=system_prompt))

    @property
    def history(self) -> list[Message]:
        return self._history

    @property
    def message_count(self) -> int:
        return len(self._history)

    @property
    def append_count(self) -> int:
        """当前历史长度；同时用作 usage 测量点的切片下标（`history[mark:]` = 新增部分）。"""
        return len(self._history)

    def restore(self, messages: list[Message]) -> None:
        """从磁盘恢复历史（resume）：直接替换 canonical 历史。

        调用方负责：传入的 messages 应含 system 消息（save 时保存的）。
        """
        self._history = list(messages)
        self.revision += 1

    def replace(self, messages: list[Message]) -> None:
        """替换历史（/restore 回滚用）：与 restore 同义，语义更明确。"""
        self._history = list(messages)
        self.revision += 1

    def add_user(self, content: str) -> None:
        self._history.append(UserMessage(content=content))

    def add_assistant(self, content: str | None, tool_calls: list[ToolCall] | None = None) -> None:
        self._history.append(AssistantMessage(content=content, tool_calls=tool_calls))

    def add_tool(self, tool_call_id: str, content: str) -> None:
        self._history.append(ToolMessage(tool_call_id=tool_call_id, content=content))

    # ── 中断回滚 ────────────────────────────────────────────

    def snapshot(self) -> int:
        """返回当前位置，用于回滚。"""
        return len(self._history)

    def rollback(self, position: int) -> None:
        self._history = self._history[:position]
        self.revision += 1
