"""Canonical 消息表示 —— 模型看到的对话内容。

我们只支持 OpenAI 兼容格式，所以 canonical 消息直接定义为
OpenAI 结构的类型化版本。序列化（转 dict）由 models/openai.py 负责，
core 不接触 wire format。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """模型发起的一次工具调用。"""
    id: str
    name: str
    arguments: dict[str, Any]  # 已解析的 JSON 参数


@dataclass
class Message:
    """所有消息的基类。"""
    role: str


@dataclass
class SystemMessage(Message):
    role: str = field(default="system", init=False)
    content: str


@dataclass
class UserMessage(Message):
    role: str = field(default="user", init=False)
    content: str


@dataclass
class AssistantMessage(Message):
    role: str = field(default="assistant", init=False)
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


@dataclass
class ToolMessage(Message):
    role: str = field(default="tool", init=False)
    tool_call_id: str
    content: str
