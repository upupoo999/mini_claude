"""context/turns —— 轮次切分与窗口化（压缩 Layer 1 的基础数据结构）。

Turn 定义：从 UserMessage 开始，到下一条 UserMessage（不含）之前的所有消息。
以轮为单元丢弃，保证上下文一致性（不拆半轮，避免 tool 结果/推理断链）。
system 消息单独保留，不参与轮次。
"""
from __future__ import annotations

from mini_claude.core.messages import Message, SystemMessage, UserMessage


def split_turns(messages: list[Message]) -> tuple[list[Message], list[list[Message]]]:
    """把消息切成 (system 消息列表, turns)。

    每轮 = 一条 UserMessage 及其后直到下一条 UserMessage 前的所有消息。
    孤立消息（无 user 开头，理论上不会出现）归入当前轮。
    """
    system: list[Message] = []
    turns: list[list[Message]] = []
    current: list[Message] | None = None

    for m in messages:
        if isinstance(m, SystemMessage):
            system.append(m)
            continue
        if isinstance(m, UserMessage):
            if current is not None:
                turns.append(current)
            current = [m]
        else:
            if current is None:
                current = [m]  # 防御：孤立非 user 消息
            else:
                current.append(m)

    if current is not None:
        turns.append(current)
    return system, turns


def drop_oldest_turns(
    system: list[Message],
    turns: list[list[Message]],
    keep_recent: int,
) -> tuple[list[Message], list[list[Message]]]:
    """窗口化：保留最近 keep_recent 轮，返回 (kept_messages, dropped_turns)。

    - 硬下限：keep_recent 至少为 1（保证有近期上下文）
    - kept_messages = system + 最近 keep_recent 轮的扁平消息
    - dropped_turns = 最旧轮次（供归档/摘要）
    """
    keep_recent = max(1, int(keep_recent))
    if len(turns) <= keep_recent:
        kept_msgs = list(system) + [m for t in turns for m in t]
        return kept_msgs, []
    dropped = turns[:-keep_recent]
    kept = turns[-keep_recent:]
    kept_msgs = list(system) + [m for t in kept for m in t]
    return kept_msgs, dropped
