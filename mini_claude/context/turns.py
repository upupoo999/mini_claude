"""context/turns —— 轮次切分与窗口化（压缩 L2(b) 的基础数据结构）。

Turn 定义：从 UserMessage 开始，到下一条 UserMessage（不含）之前的所有消息。
以轮为单元丢弃，保证上下文一致性（不拆半轮，避免 tool 结果/推理断链）。

**系统前缀**（W4b-T2）：只有历史**开头连续**的 SystemMessage 才算"不参与轮次"的
系统消息。轮次内的 SystemMessage（例如压缩边界标记）跟随它所在的轮次、保持原位置 ——
旧实现把所有 SystemMessage 收集起来重新拼到最前，会把标记弹到历史开头。

`tool_round_spans`（W4b-T2）：在轮之内再切一层"工具回合"。
一条 `assistant(tool_calls=…)` + 紧跟其后属于它的 `tool` 结果 = 一个工具回合，
压缩时**必须成对删除**（删一半会让 `tool_calls` 与结果不对齐，请求直接报错）。
"""
from __future__ import annotations

from dataclasses import dataclass

from mini_claude.core.messages import Message, SystemMessage, UserMessage
from mini_claude.core.messages import AssistantMessage, ToolMessage


@dataclass(frozen=True)
class ToolRoundSpan:
    """一个工具回合在历史里的下标区间（`end` 不含）。"""

    start: int
    end: int
    pinned: bool = False     # 含 pinned 工具调用（W6 的 todo）→ 永不参与压缩
    complete: bool = False   # 结果齐全 → 才允许删

    @property
    def length(self) -> int:
        return self.end - self.start


def turn_spans(messages: list[Message]) -> tuple[int, list[tuple[int, int]]]:
    """返回 (系统前缀长度, [(start, end), ...])。

    系统前缀 = 开头连续的 SystemMessage；之后每条 UserMessage 开启一轮。
    孤立消息（无 user 开头，理论上不会出现）归入当前轮。
    """
    prefix = 0
    while prefix < len(messages) and isinstance(messages[prefix], SystemMessage):
        prefix += 1

    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i in range(prefix, len(messages)):
        if isinstance(messages[i], UserMessage):
            if start is not None:
                spans.append((start, i))
            start = i
        elif start is None:
            start = i  # 防御：孤立非 user 消息
    if start is not None:
        spans.append((start, len(messages)))
    return prefix, spans


def tool_round_spans(
    messages: list[Message], *, pinned_tools: frozenset[str] = frozenset()
) -> list[ToolRoundSpan]:
    """扫描所有工具回合。

    - 结果按顺序跟在 assistant 后面；遇到"不属于本回合"的消息就停。
    - `complete=False`（缺结果）→ 调用方不得删（配对完整性优先）。
    - `pinned=True` → 调用方不得删（该回合承载着 todo 之类的常驻状态）。
    """
    out: list[ToolRoundSpan] = []
    for i, m in enumerate(messages):
        if not isinstance(m, AssistantMessage) or not m.tool_calls:
            continue
        ids = {tc.id for tc in m.tool_calls}
        found: set[str] = set()
        j = i + 1
        while j < len(messages):
            tm = messages[j]
            if not isinstance(tm, ToolMessage) or tm.tool_call_id not in ids:
                break
            found.add(tm.tool_call_id)
            j += 1
        out.append(ToolRoundSpan(
            start=i,
            end=j,
            pinned=any(tc.name in pinned_tools for tc in m.tool_calls),
            complete=found == ids,
        ))
    return out


def split_turns(messages: list[Message]) -> tuple[list[Message], list[list[Message]]]:
    """把消息切成 (system 消息列表, turns)。

    每轮 = 一条 UserMessage 及其后直到下一条 UserMessage 前的所有消息。
    孤立消息（无 user 开头，理论上不会出现）归入当前轮。
    """
    prefix, spans = turn_spans(messages)
    system = list(messages[:prefix])
    turns = [list(messages[s:e]) for s, e in spans]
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
