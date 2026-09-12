"""core/serialization —— 消息 ↔ dict（持久化专用）。

从 `session/store.py` 搬来（W4-T2）。原因：`context/archiver.py` 也要序列化消息
（压缩快照里存完整历史），如果序列化能力留在 `session`，就会出现
`context` → `session` 的反向依赖 —— B3 的第三条边，两边都不能被单独拿走。

`core` 是 `context` / `session` 共同的底层，放这里后两边都只依赖 core。

注意：这是**持久化**格式（历史落盘 / 归档），与 `models/openai.py` 的 wire 格式
（面向 API 请求）不是一回事，不要互相复用。
"""
from __future__ import annotations

from typing import Any

from .messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)


def message_to_dict(m: Message) -> dict[str, Any]:
    if isinstance(m, SystemMessage):
        return {"role": "system", "content": m.content}
    if isinstance(m, UserMessage):
        return {"role": "user", "content": m.content}
    if isinstance(m, AssistantMessage):
        d: dict[str, Any] = {"role": "assistant", "content": m.content}
        if m.tool_calls:
            d["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in m.tool_calls
            ]
        return d
    if isinstance(m, ToolMessage):
        return {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
    raise ValueError(f"Unknown message type: {type(m)!r}")


def message_from_dict(d: dict[str, Any]) -> Message:
    role = d["role"]
    if role == "system":
        return SystemMessage(content=d["content"])
    if role == "user":
        return UserMessage(content=d["content"])
    if role == "assistant":
        tool_calls = (
            [
                ToolCall(id=t["id"], name=t["name"], arguments=t.get("arguments", {}))
                for t in d.get("tool_calls", [])
            ]
            if d.get("tool_calls")
            else None
        )
        return AssistantMessage(content=d.get("content"), tool_calls=tool_calls)
    if role == "tool":
        return ToolMessage(tool_call_id=d["tool_call_id"], content=d["content"])
    raise ValueError(f"Unknown role: {role!r}")
