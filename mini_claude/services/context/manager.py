from __future__ import annotations

from typing import Any

from .compressor import Compressor
from .stats import ContextStats
from .token_estimator import TokenEstimator
from ...context import get_context_window as _get_context_window


class ContextManager:
    """模型感知的上下文窗口管理器。

    职责：token 估算、阈值监控、压缩触发、统计收集。
    不负责：实际的 API 调用（委托给 Compressor）。

    用法:
        ctx = ContextManager(model)
        ctx.init_compressor(use_openai=True)   # QueryEngine.__init__ 中调用
        ctx.estimate(messages)                  # token 估算
        ctx.should_compact(n)                   # 是否需 compact
        ctx.run_compression_pipeline(msgs, ...) # tier 1-3
        await ctx.compact(msgs, client)         # tier 4
    """

    # ─── Ladder threshold (MiniCode strategy) ─────────────────
    _BASE_THRESHOLD = 0.95
    _LADDER_STEP = 0.10
    _FLOOR = 0.65
    _MAX_FAIL_STREAK = 3

    def __init__(self, model: str, max_window: int | None = None):
        self.model = model
        self.estimator = TokenEstimator(model)
        self.stats = ContextStats()
        raw_window = max_window or _get_context_window(model)
        self.max_window = raw_window
        self.effective_window = int(raw_window * 0.95)
        self._compressor: Compressor | None = None
        self._compaction_level = 0   # 每次 compact 后 +1, 阈值逐级下降
        self._compact_fail_streak = 0  # compact 后仍超阈值次数

    def init_compressor(self, use_openai: bool) -> None:
        """在知道后端类型后初始化 compressor。

        QueryEngine.__init__ 中创建 ContextManager 后立刻调用。
        """
        self._compressor = Compressor(use_openai)
        self._compressor.set_stats_collector(self.stats)

    @property
    def compressor(self) -> Compressor:
        if self._compressor is None:
            raise RuntimeError("Call init_compressor(use_openai) first")
        return self._compressor

    # ─── 便捷方法 ─────────────────────────────────

    def estimate(self, messages: list[dict[str, Any]]) -> int:
        return self.estimator.estimate_messages(messages)

    def should_compact(self, last_input_token_count: int) -> bool:
        # Circuit breaker: 连续 3 次 compact 后仍超阈值 → 停止
        if self._compact_fail_streak >= self._MAX_FAIL_STREAK:
            return False
        threshold = max(self._FLOOR, self._BASE_THRESHOLD - self._compaction_level * self._LADDER_STEP)
        return last_input_token_count > self.effective_window * threshold

    def run_compression_pipeline(
        self,
        messages: list[dict[str, Any]],
        last_input_token_count: int,
        last_api_call_time: float,
    ) -> None:
        self.compressor.run_pipeline(
            messages, last_input_token_count,
            self.effective_window, last_api_call_time,
        )

    async def compact(
        self, messages: list[dict[str, Any]], client: Any,
    ) -> list[dict[str, Any]]:
        self._compaction_level += 1
        result = await self.compressor.summarize(messages, self.model, client)
        return result