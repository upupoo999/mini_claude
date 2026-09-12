"""ContextAssembler —— 每回合组装「模型看到什么」+ 分级压缩。

流程：
  ① 注入：ContextSource.collect()（CLAUDE.md / memory 等）→ system 后
  ② 分级压缩（基于 canonical history，可能就地更新 canonical）：
     安全区   token < 0.6 且轮次未超            → 不动
     预警区   token 0.6~0.8                      → Layer 0 裁剪（只改副本，免费）
     触发区   token ≥0.8 或活跃轮次≥120         → Layer 1：归档快照 + 窗口化 + 摘要（可选）
     强制区   token >0.95 或累计轮次≥250        → Layer 2：更激进（留3轮）+ 重置累计
  ③ 冷却：压缩后 compress_cooldown 轮内不触发（强制区除外）
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable

from mini_claude.config.run import RunConfig
from mini_claude.core.messages import Message, SystemMessage
from mini_claude.core.protocols import ContextSource

from .archiver import CompactArchiver
from .compressor import compress, window_drop
from .token_estimator import TokenEstimator
from .turns import split_turns

# 摘要器签名：输入被压缩的轮次（list[list[Message]]），返回摘要文本
Summarizer = Callable[[list[list[Message]]], Awaitable[str]]


class ContextAssembler:
    def __init__(
        self,
        max_window: int | None = None,
        threshold: float | None = None,
        estimator: TokenEstimator | None = None,
        config: RunConfig | None = None,
        archiver: CompactArchiver | None = None,
        summarizer: Summarizer | None = None,
        namespace: str = "session",
    ):
        self._config = config or RunConfig()
        # 兼容旧参数：显式 max_window/threshold 覆盖 config
        self._max_window = max_window or self._config.max_context_window
        self._threshold = threshold or self._config.compress_threshold
        self._estimator = estimator or TokenEstimator()
        self._sources: list[ContextSource] = []
        self._archiver = archiver or CompactArchiver()
        self._summarizer = summarizer
        self._namespace = namespace

        # 轮次状态（会话级：活跃基线 + 累计 + 冷却）
        self._turn_base = 0
        self._accumulated = 0
        self._last_compress_at = -10**9

    # ── ContextSource 注入 ────────────────────────────────────

    def add_source(self, source: ContextSource) -> None:
        self._sources.append(source)

    @property
    def archiver(self) -> CompactArchiver:
        return self._archiver

    @property
    def namespace(self) -> str:
        return self._namespace

    def set_namespace(self, name: str) -> None:
        """切换归档命名空间（= 会话 id）。

        由 loop 在绑定会话时调用：assembler 是进程内单例，而会话会切换
        （`/resume`、新会话），归档必须跟着会话走，否则跨会话串档（W4-T1）。
        """
        if name:
            self._namespace = name

    async def force_compress(
        self, history: list[Message], keep_recent: int | None = None
    ) -> list[Message]:
        """手动 /compact：走同一分级压缩，但保留更少轮（keep_recent_manual）+ 重置累计。"""
        keep = keep_recent or self._config.keep_recent_manual
        return await self._do_compress(history, keep_recent=keep, trigger="manual")

    def reset_state(self) -> None:
        """重置压缩计数（新会话 / restore 后调用）。"""
        self._turn_base = 0
        self._accumulated = 0
        self._last_compress_at = -10**9

    # ── 主入口 ────────────────────────────────────────────────

    async def assemble(self, history: list[Message], task: str = "") -> list[Message]:
        # ① 分级压缩（可能就地更新 canonical history；摘要 await）
        msgs = await self._maybe_compress(history)

        # ② 注入 ContextSource（CLAUDE.md / memory）
        if self._sources:
            items = []
            for src in self._sources:
                items.extend(await src.collect(task, history))
            if items:
                msgs = self._inject(msgs, items)
        return msgs

    # ── 分级压缩 ──────────────────────────────────────────────

    async def _maybe_compress(self, history: list[Message]) -> list[Message]:
        system, turns = split_turns(history)
        active = len(turns)
        # 累计轮次更新（活跃轮数变化量；历史被替换/回滚时基线跟随）
        if active > self._turn_base:
            self._accumulated += active - self._turn_base
        self._turn_base = active

        est = self._estimator.estimate_messages(history)
        ratio = est / self._max_window if self._max_window else 0

        cfg = self._config
        cooldown_ok = (self._accumulated - self._last_compress_at) >= cfg.compress_cooldown

        if ratio > cfg.compress_force_threshold or self._accumulated >= cfg.compress_force_turns:
            return await self._do_compress(history, keep_recent=cfg.keep_recent_force,
                                           trigger="force")
        if cooldown_ok and (ratio >= self._threshold or active >= cfg.compress_turns):
            return await self._do_compress(history, keep_recent=cfg.keep_recent_turns,
                                           trigger="trigger")
        if ratio >= cfg.compress_warn_ratio:
            # 预警区：Layer 0 裁剪（只改副本，canonical 不动）
            return compress(history)
        return history

    async def _do_compress(
        self, history: list[Message], *, keep_recent: int, trigger: str
    ) -> list[Message]:
        """Layer 1/2：归档快照 → 窗口化 → 摘要（可选）→ 就地更新 canonical。"""
        seq = self._archiver.latest_seq(self._namespace) + 1
        self._archiver.snapshot(self._namespace, history, trigger=trigger, seq=seq)

        kept, dropped = window_drop(history, keep_recent=keep_recent)
        if dropped and self._summarizer is not None:
            summary = await self._summarizer(dropped)
            if summary:
                kept = self._inject_summary(kept, summary)

        # 就地更新 canonical（真丢：旧轮只存在于归档）
        history[:] = kept

        # 重置状态：累计 = 保留轮数，冷却基线
        _, turns = split_turns(kept)
        self._turn_base = len(turns)
        self._accumulated = len(turns)
        self._last_compress_at = self._accumulated
        return kept

    @staticmethod
    def _inject_summary(msgs: list[Message], summary: str) -> list[Message]:
        head = (
            f"\n\n# Conversation summary (previous turns)\n{summary}"
        )
        if msgs and isinstance(msgs[0], SystemMessage):
            return [SystemMessage(content=msgs[0].content + head)] + msgs[1:]
        return [SystemMessage(content=head.strip())] + msgs

    @staticmethod
    def _inject(history: list[Message], items) -> list[Message]:
        """把注入项追加到 system 消息后面（skill 提示属于指令层）。"""
        if not history or not isinstance(history[0], SystemMessage):
            return history
        extra = "\n\n".join(item.text for item in items)
        head = [SystemMessage(content=history[0].content + "\n\n" + extra)]
        return head + history[1:]
