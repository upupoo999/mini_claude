"""context/compressor —— 压缩策略（安全阀 + 窗口化）。

分层：
- Layer 0（免费）：截断超长工具结果（跳过 run_shell）+ 剪旧只读（可重建）
- Layer 1（窗口化）：按轮丢弃最旧轮次（完整对话单元，不拆半轮）

原则：
- 只剪「可安全重建」的内容；run_shell（测试输出）永不剪
- 非破坏性由调用方控制：Layer 0 作用于副本；Layer 1 由 assembler 决定是否动 canonical
"""
from __future__ import annotations

from mini_claude.core.messages import AssistantMessage, Message, ToolMessage

from .turns import drop_oldest_turns, split_turns

# 可安全剪掉的只读工具（内容可重新 read_file 获取）
SNIPPABLE_TOOLS = {"read_file", "grep_search", "list_files"}
SNIP_PLACEHOLDER = "[Content snipped - re-read if needed]"
KEEP_RECENT = 3
MAX_TOOL_RESULT_CHARS = 15000


def _tool_name_map(messages: list[Message]) -> dict[str, str]:
    """一次遍历建立 tool_call_id -> tool_name 映射（O(n)）。"""
    mapping: dict[str, str] = {}
    for m in messages:
        if isinstance(m, AssistantMessage) and m.tool_calls:
            for tc in m.tool_calls:
                mapping[tc.id] = tc.name
    return mapping


def truncate_oversized_tool_results(
    messages: list[Message], budget: int = MAX_TOOL_RESULT_CHARS
) -> list[Message]:
    """超长工具结果头尾保留。

    修复：跳过 run_shell（永不剪原则——测试输出不可重建）。
    只对「可安全重建」的只读工具 + 普通工具结果截断。
    """
    name_map = _tool_name_map(messages)
    out: list[Message] = []
    for m in messages:
        if isinstance(m, ToolMessage):
            name = name_map.get(m.tool_call_id)
            if name == "run_shell":          # 永不剪
                out.append(m)
                continue
            if len(m.content) > budget:
                keep = (budget - 60) // 2
                out.append(ToolMessage(
                    tool_call_id=m.tool_call_id,
                    content=m.content[:keep] + "\n\n[... truncated ...]\n\n" + m.content[-keep:],
                ))
                continue
        out.append(m)
    return out


def snip_stale_readonly(
    messages: list[Message], keep_recent: int = KEEP_RECENT
) -> list[Message]:
    """把「最旧的只读文件读取结果」替换为占位符，保留最近 keep_recent 个。

    修复：keep_recent=0 时 candidates[-0:] 是全部（-0==0 陷阱），
    改成显式切片；run_shell 永不剪。
    """
    name_map = _tool_name_map(messages)
    candidates = [
        i for i, m in enumerate(messages)
        if isinstance(m, ToolMessage)
        and name_map.get(m.tool_call_id) in SNIPPABLE_TOOLS
        and m.content != SNIP_PLACEHOLDER
    ]
    if not candidates:
        return list(messages)
    # 显式保留最近 keep_recent 个（keep_recent=0 → 全部剪掉）
    keep_start = max(0, len(candidates) - max(0, keep_recent))
    keep = set(candidates[keep_start:])
    out: list[Message] = []
    for i, m in enumerate(messages):
        if isinstance(m, ToolMessage) and i in candidates and i not in keep:
            out.append(ToolMessage(tool_call_id=m.tool_call_id, content=SNIP_PLACEHOLDER))
        else:
            out.append(m)
    return out


def window_drop(
    messages: list[Message], keep_recent: int = 15
) -> tuple[list[Message], list[list[Message]]]:
    """Layer 1：窗口化。返回 (kept_messages, dropped_turns)。

    以轮为单位丢弃最旧轮次（完整对话单元）；system 保留。
    dropped_turns 供归档/摘要使用。
    """
    system, turns = split_turns(messages)
    return drop_oldest_turns(system, turns, keep_recent)


def compress(messages: list[Message]) -> list[Message]:
    """组合压缩策略（Layer 0 安全阀，作用于副本）。"""
    out = truncate_oversized_tool_results(messages)
    out = snip_stale_readonly(out)
    return out
