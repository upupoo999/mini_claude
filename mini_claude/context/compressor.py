"""context/compressor —— 压缩策略（内容级清理 + 窗口化）。

分层（W4b 之后的口径）：
- **L1 内容级清理**（`clean_tool_outputs`，免费）：截断超长工具结果（跳过 run_shell）
  + 剪旧只读（可重建）。每个模型调用前无条件跑，结果写回 canonical。
- **L2(b) 窗口化**（`window_drop`）：按轮丢弃最旧轮次（完整对话单元，不拆半轮）。
- L2(a) 工具回合粒度在 `plan.py`（要按水位逐条裁，不是一次性切片）。

原则：
- 只剪「可安全重建」的内容；run_shell（测试输出）永不剪
- L1 必须**幂等**：靠"内容判据"（占位符集合）而不是额外字段，见 `clean_tool_outputs`
"""
from __future__ import annotations

from mini_claude.core.messages import AssistantMessage, Message, ToolMessage

from .turns import drop_oldest_turns, split_turns

# 可安全剪掉的只读工具（内容可重新 read_file 获取）
SNIPPABLE_TOOLS = {"read_file", "grep_search", "list_files"}

#: 被剪掉内容的只读结果替换成的占位符。
#: 文案要求：**陈述句**。旧文案 `[Content snipped - re-read if needed]` 是祈使句，
#: 等于在邀请模型重读 —— 2026-09-14 的真机场景里模型确实反复重读了同一批文件（W4b）。
SNIP_PLACEHOLDER = "[old tool output cleared by the harness]"

#: 历史上出现过的占位符文案。清理是幂等的，旧值必须同样被识别为"已清理"，
#: 否则老会话恢复后会被反复重写（W4b 需求 §9.2）。
KNOWN_PLACEHOLDERS = frozenset({SNIP_PLACEHOLDER, "[Content snipped - re-read if needed]"})

#: 默认保留最近 N 个可剪结果；与 `RunConfig.keep_recent_tool_results` 一致（有防漂移测试）
KEEP_RECENT = 5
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
    messages: list[Message],
    keep_recent: int = KEEP_RECENT,
    protect_from: int | None = None,
) -> list[Message]:
    """把「最旧的只读文件读取结果」替换为占位符，保留最近 keep_recent 个。

    修复：keep_recent=0 时 candidates[-0:] 是全部（-0==0 陷阱），
    改成显式切片；run_shell 永不剪。

    `protect_from`（B16）：下标 ≥ 它的结果属于**当前用户轮**，是"活的工作记忆"，
    永不剪。理由见 `clean_tool_outputs`。

    幂等：已清理过的内容命中 `KNOWN_PLACEHOLDERS`，不会再被选中
    （不新增字段 → 不动会话文件 schema）。
    """
    name_map = _tool_name_map(messages)
    candidates = [
        i for i, m in enumerate(messages)
        if (protect_from is None or i < protect_from)
        and isinstance(m, ToolMessage)
        and name_map.get(m.tool_call_id) in SNIPPABLE_TOOLS
        and m.content not in KNOWN_PLACEHOLDERS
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


def clean_tool_outputs(
    messages: list[Message],
    *,
    keep_recent: int = KEEP_RECENT,
    budget: int = MAX_TOOL_RESULT_CHARS,
    protect_from: int | None = None,
) -> tuple[list[Message], bool]:
    """L1：内容级清理。返回 (新列表, 是否有变化)。纯函数，不改入参。

    顺序固定：先截断超长结果，再剪旧只读结果。
    **幂等**的两个来源：
    - 截断后长度必然 `< budget`（`budget - 37`），下一轮不再命中；
    - 剪过的内容命中 `KNOWN_PLACEHOLDERS`，下一轮不再被选中。

    **`protect_from`（B16，2026-09-14 真机发现）**：下标 ≥ 它的结果属于当前用户轮，
    不参与"剪旧只读"。一个用户轮内可能有几十次工具调用，若按条数只留最近 5 个，
    模型会看到**自己刚读过的文件变成占位符**，于是重读 → 又挤掉一批 → 再抹 → 再重读。
    实测「读 `src/` 并总结」：36 次调用 / 23 个唯一目标，31/36 个结果被清空。
    即 harness 亲手制造了它本该消除的重复读取。
    所以：**轮内的体积控制交给 L2(a)（按水位、可配摘要），L1 只回收历史轮的素材。**

    **不改消息条数、不动 `tool_call_id` 配对** —— 因此不影响 `append_count` /
    `revision` / 真实 usage 基线（W4b 设计 §3.1）。
    """
    out = truncate_oversized_tool_results(messages, budget=budget)
    out = snip_stale_readonly(out, keep_recent=keep_recent, protect_from=protect_from)
    return out, out != messages


def compress(messages: list[Message]) -> list[Message]:
    """组合压缩策略（作用于副本；保留给旧调用方 / 测试）。"""
    out, _ = clean_tool_outputs(messages)
    return out
