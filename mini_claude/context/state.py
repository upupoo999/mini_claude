"""context/state —— 会话级压缩状态（W4-T4）。

为什么需要它：压缩计数（累计轮数 / 上次压缩点）原本挂在 `ContextAssembler` 上，
而 assembler 是**进程内单例**、会话却会切换（REPL 的 `/resume`、新会话）——
`/resume` 到另一个会话后计数会串。真实 usage 基线同理：它属于"一段对话"，
不属于"一个进程"。

放这里而不是 `session/`：本类型是上下文管理器的运行状态，不是会话历史本身；
`session` 只把它当作**不透明对象**存取（`session.state = ...`），因此
`context` 与 `session` 之间不需要互相 import（B3）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from mini_claude.core.protocols import ContextItem

#: 冷却基线初值：远小于任何累计轮数，等价于"从未压缩过"
_NEVER = -(10 ** 9)


@dataclass
class CompressionState:
    """一段对话的压缩状态。

    两组内容：
    - **压缩计数**：轮数统计与冷却（决定何时触发压缩）
    - **usage 基线**：最近一次模型返回的真实 `prompt_tokens` + 当时的历史标记，
      用于把"上下文到底多大"从纯估算变成"真实值 + 增量估算"（W4-T5）

    `pending_injections`：压缩后待注入项（由 `CompressObserver` 填，下一轮注入一次，W4-T6）。
    """

    # ── 压缩计数 ──
    turn_base: int = 0            # 上次统计时历史里的活跃轮数
    accumulated: int = 0          # 累计活跃轮数（按变化量累加，历史被替换时重置）
    last_compress_at: int = _NEVER  # 上次压缩时的累计轮数（冷却判断用）

    # ── 真实 usage 基线 ──
    baseline_tokens: int | None = None  # 最近一次真实 prompt_tokens；None = 无基线
    baseline_mark: int = 0              # 测量点：当时的历史长度（切片用）
    baseline_revision: int = 0          # 测量点：当时的历史版本（整体替换会 +1）
    seen_revision: int = 0              # 状态已同步到的历史版本（用于发现"历史被换掉"）

    # ── 压缩后待注入 ──
    pending_injections: list[ContextItem] = field(default_factory=list)

    # ── 每用户轮只做一次结构性压缩（W4b-T3）──
    # 为什么需要：force 档不受冷却约束，而"上下文本来就超窗"时每多一次工具调用
    # 都会再次触发；没有这道闸就会反复归档 / 反复摘要。L1（内容级清理）不受它影响。
    turn_compress_done: bool = False

    # ── 判定可观测（W4-T5：诊断 / 测试 / 将来的 /stats）──
    last_judge_tokens: int = 0        # 本轮判定用的 token 数
    last_judge_basis: str = "estimate"  # 判定依据：baseline（真值）或 estimate
    last_injection_tokens: int = 0    # 上一轮注入量（基线里已含，增量要减掉）

    # ── usage 基线 ──
    def note_usage(self, prompt_tokens: int, *, mark: int, revision: int) -> None:
        """记录一次真实 usage：`mark` = 当时历史长度，`revision` = 当时历史版本。"""
        self.baseline_tokens = int(prompt_tokens)
        self.baseline_mark = int(mark)
        self.baseline_revision = int(revision)

    def is_baseline_valid(self, *, revision: int) -> bool:
        """基线是否仍可用：历史被整体替换过（revision 变了）就不能再用。"""
        return self.baseline_tokens is not None and self.baseline_revision == revision

    def adopt_usage(self, prompt_tokens: int, *, mark: int, revision: int) -> None:
        """从落盘 metadata 恢复基线（`/resume`）。

        与 `note_usage` 的区别：连 `seen_revision` 一起对齐到 `revision`。
        否则紧接着的第一次 `assemble` 会发现"版本对不上"而把基线刚建就重置掉。
        """
        self.note_usage(prompt_tokens, mark=mark, revision=revision)
        self.seen_revision = revision

    def invalidate_baseline(self) -> None:
        self.baseline_tokens = None

    # ── 生命周期 ──
    def reset_for_history_change(self) -> None:
        """历史被整体替换（`/restore`、中断回退、`/resume` 到另一个会话）后调用。

        基线必须失效：它测的是**被替换掉的那段历史**，继续用会低估上下文。
        计数一并重置，让下一次 assemble 从新历史重新推导（等价于旧的 `reset_state()`）。
        """
        self.turn_base = 0
        self.accumulated = 0
        self.last_compress_at = _NEVER
        self.turn_compress_done = False
        self.invalidate_baseline()

    def sync_revision(self, revision: int) -> bool:
        """把状态同步到当前历史版本；发现历史被整体替换 → 重置并返回 True。"""
        if revision == self.seen_revision:
            return False
        self.reset_for_history_change()
        self.seen_revision = revision
        return True
