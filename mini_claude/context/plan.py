"""context/plan —— 结构化裁剪的"计划"（W4b-T2）。

拆成"先算计划、再应用"两步，是为了让这一步可以**纯函数**地测：
`plan_compaction()` 不碰历史、不 await、不写盘、不调模型；
`apply_compaction()` 只做切片 + 算出边界标记该插在哪。

层级（需求 §5.2 / §5.3）：
- **L2(a) 工具回合**：`assistant(tool_calls)` + 它全部 `tool` 结果，成对删；
  跳过 `pinned`（W6 的 todo）与结果不全的回合。
- **L2(b) 用户轮**：L2(a) 之后仍超水位时，丢最旧的整轮（保留最近 N 轮）；
  含 `pinned` 回合的轮整轮保留（B17）—— pinned 的语义是"这个回合承载常驻状态"，
  轮级裁剪同样受它约束，不能靠"位置窗口"绕过。

判据（B+K，需求 §9.1）：从最旧的候选回合开始逐条删，直到
`usage - freed <= target_tokens`，或候选耗尽（保底是最近 K 个回合）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from mini_claude.core.messages import Message, SystemMessage, ToolMessage

from .compressor import KNOWN_PLACEHOLDERS
from .token_estimator import TokenEstimator
from .turns import ToolRoundSpan, tool_round_spans, turn_spans


@dataclass(frozen=True)
class CompactionPlan:
    """要删的下标集合，以及给归档 / 日志用的统计。"""

    removed: tuple[int, ...] = ()      # 原始历史的下标（升序）
    dropped_tool_rounds: int = 0       # 实际删掉的工具回合数（不含被整轮删除覆盖的）
    dropped_turns: int = 0             # 实际删掉的整轮数
    freed_tokens: int = 0              # 估算释放量
    removed_turn_spans: tuple[tuple[int, int], ...] = ()   # 被删整轮的区间（摘要输入用）

    @property
    def is_empty(self) -> bool:
        return not self.removed


def _round_is_emptied(messages: list[Message], span: ToolRoundSpan) -> bool:
    """这条工具回合的结果是否**全部**已被 L1 清成占位符（= 只剩骨架）。

    只看结果不看调用：`assistant(tool_calls)` 本身是"模型想做什么"的记录，
    但结果没了它就没有信息量 —— 而且成对删除要求它们一起走。
    """
    results = [
        m for m in messages[span.start:span.end] if isinstance(m, ToolMessage)
    ]
    return bool(results) and all(
        m.content.strip() in KNOWN_PLACEHOLDERS for m in results
    )


def plan_compaction(
    messages: list[Message],
    *,
    usage_tokens: int,
    target_tokens: int,
    keep_recent_tool_rounds: int,
    keep_recent_turns: int,
    estimator: TokenEstimator,
    pinned_tools: frozenset[str] = frozenset(),
    allow_tool_rounds: bool = True,
    force_turns: bool = False,
    emptied_rounds_only: bool = False,
) -> CompactionPlan:
    """算出"删哪些下标"。删不到东西时返回空计划（调用方据此跳过归档 / 记账）。

    `force_turns=True`：不管 token 水位，只要轮数多于 `keep_recent_turns` 就丢旧轮。
    用于"轮数超限"和手动 `/compact` 这两条**不靠 token** 的触发路径 —— 否则一个
    由轮数触发的压缩会因为没有越过 token 水位而什么都不做。

    `emptied_rounds_only=True`（手动 `/compact` 的"尽力"档，W6-T8）：
    ① L2(a) 同样不看 token 水位；② **额外**允许丢"最近 K 个窗口之内、但结果已被 L1
    清成占位符"的工具回合 —— 那些回合只剩骨架（一条 assistant(tool_calls) + 占位符），
    丢了不损失任何真实内容。为什么值得：短会话里窗口内全是这种空壳，不放开的话
    `/compact` 永远"没东西可压"，用户以为命令坏了（需求 §5.6）。
    """
    _, spans = turn_spans(messages)
    rounds = tool_round_spans(messages, pinned_tools=pinned_tools)

    removed_rounds: set[int] = set()
    freed = 0

    # ── L2(a)：工具回合，从最旧开始删到水位 ──
    if allow_tool_rounds and (usage_tokens > target_tokens or emptied_rounds_only):
        keep = max(0, int(keep_recent_tool_rounds))
        if keep > 0:
            # 受保护的是"最近 keep 个回合"（按位置算，含 pinned / 不完整的回合）
            protected_from = (
                rounds[len(rounds) - keep].start if len(rounds) > keep else 0
            )
        else:
            protected_from = len(messages)   # 0 = 不保底，全部可删

        for r in rounds:
            if not emptied_rounds_only and usage_tokens - freed <= target_tokens:
                break
            # 配对完整性优先于任何水位：缺结果的回合一律不动（否则历史会自相矛盾）
            if not r.complete or r.pinned:
                continue
            inside_window = r.start >= protected_from
            if inside_window and not (
                emptied_rounds_only and _round_is_emptied(messages, r)
            ):
                continue
            freed += estimator.estimate_messages(messages[r.start:r.end])
            removed_rounds.update(range(r.start, r.end))

    # ── L2(b)：还超水位 → 丢最旧的整轮 ──
    removed_turn_indexes: set[int] = set()
    dropped_spans: list[tuple[int, int]] = []
    dropped_turns = 0
    if usage_tokens - freed > target_tokens or force_turns:
        keep_turns = max(1, int(keep_recent_turns))
        if len(spans) > keep_turns:
            kept_from = spans[len(spans) - keep_turns][0]
            # B17：pinned 回合所在的轮整轮保留。轮级裁剪原先只看"位置窗口"，
            # 会把 `todo_write` 所在的旧轮整个丢掉 —— L2(a) 的 `r.pinned` 判定管不到这里。
            # 为什么连整轮一起保留、而不是只留那个回合：轮是压缩的最小单位（不拆半轮），
            # 只留回合会让它脱离用户轮（`turn_spans` 会把孤儿并进下一轮），历史不再轮次对齐。
            # 代价：多次 `todo_write` 会让多个旧轮免疫 L2(b)；那些轮里**可丢的**非 pinned
            # 回合仍由 L2(a) 清理，留在历史里的只是"轮首 user + pinned 回合"这点骨架。
            pinned_turn_starts = {r.start for r in rounds if r.pinned}
            for start, end in spans:
                if start >= kept_from:
                    break
                if any(i in pinned_turn_starts for i in range(start, end)):
                    continue
                dropped_spans.append((start, end))
                removed_turn_indexes.update(range(start, end))
            dropped_turns = len(dropped_spans)
            # 只把"新删的"计入释放量（L2(a) 已算过的不重复计）
            fresh = [i for i in sorted(removed_turn_indexes) if i not in removed_rounds]
            freed += estimator.estimate_messages([messages[i] for i in fresh])

    removed = removed_rounds | removed_turn_indexes
    if not removed:
        return CompactionPlan()

    dropped_tool_rounds = sum(
        1 for r in rounds
        if r.complete and not r.pinned
        and all(i in removed for i in range(r.start, r.end))
        and not any(i in removed_turn_indexes for i in range(r.start, r.end))
    )
    return CompactionPlan(
        removed=tuple(sorted(removed)),
        dropped_tool_rounds=dropped_tool_rounds,
        dropped_turns=dropped_turns,
        freed_tokens=freed,
        removed_turn_spans=tuple(dropped_spans),
    )


def apply_compaction(
    messages: list[Message], plan: CompactionPlan
) -> tuple[list[Message], int]:
    """返回 (kept, cut_at)。

    `cut_at` = 最靠前的那个删除点在 kept 里的位置 —— 边界标记插在这里，
    这样"压缩前 / 压缩后"在历史里就有一条明确的分界线（W4b-T4）。
    """
    if plan.is_empty:
        return list(messages), 0
    removed = set(plan.removed)
    first = plan.removed[0]
    kept = [m for i, m in enumerate(messages) if i not in removed]
    cut_at = sum(1 for i in range(first) if i not in removed)
    return kept, cut_at


def boundary_message(
    *,
    trigger: str,
    dropped_tool_rounds: int,
    dropped_turns: int,
    archive_seq: int,
) -> SystemMessage:
    """压缩边界标记：留在历史里说明"这里发生过一次压缩"（W4b-T4）。

    为什么用 `SystemMessage`：不新增 role → 会话文件 schema 不变，`/resume` 自动带回来，
    `message_to_dict` / `message_from_dict` 也不用改（对应 Claude 的
    `SystemCompactBoundaryMessage`，但这里零 schema 代价）。

    文案要求：**陈述句、不含任何指令**。"请重读"这类祈使句会被模型当成请求，
    真机里正是它诱导了反复重读（见 `compressor.SNIP_PLACEHOLDER` 的注释）。
    """
    stamp = time.strftime("%H:%M:%S")
    return SystemMessage(content=(
        f"[compacted at {stamp} · trigger={trigger} · "
        f"dropped {dropped_tool_rounds} tool rounds / {dropped_turns} turns · "
        f"snapshot #{archive_seq}]"
    ))
