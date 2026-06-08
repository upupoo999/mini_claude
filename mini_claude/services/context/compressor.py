from __future__ import annotations

from ..compact.compact import run_compression_pipeline, compact_conversation
from .stats import ContextStats


class Compressor:
    """4 层压缩编排器。

    包装现有 services/compact/compact.py 中的纯函数，
    提供统一的类接口 + 统计回调。
    """

    def __init__(self, use_openai: bool):
        self.use_openai = use_openai
        self._stats: "ContextStats | None" = None  # 由 ContextManager 注入

    def set_stats_collector(self, stats: "ContextStats") -> None:
        self._stats = stats

    def run_pipeline(
        self,
        messages: list[dict],
        last_input_token_count: int,
        effective_window: int,
        last_api_call_time: float,
    ) -> None:
        """运行 tier 1-3 压缩管道（原地修改 messages）。"""
        # 委托给现有纯函数，但加上统计
        before = _count_total_chars(messages)
        run_compression_pipeline(
            messages=messages,
            use_openai=self.use_openai,
            last_input_token_count=last_input_token_count,
            effective_window=effective_window,
            last_api_call_time=last_api_call_time,
        )
        after = _count_total_chars(messages)
        if self._stats and after < before:
            self._stats.estimated_tokens_saved += (before - after) // 4

    async def summarize(
        self,
        messages: list[dict],
        model: str,
        client,  # AsyncAnthropic | AsyncOpenAI
    ) -> list[dict]:
        """Tier 4: 摘要压缩。返回新的消息列表。"""
        before = _count_total_chars(messages)
        result = await compact_conversation(
            messages=messages,
            use_openai=self.use_openai,
            model=model,
            summary_client=client,
        )
        if self._stats:
            self._stats.record_compact(before, _count_total_chars(result))
        return result

    def should_compact(
        self,
        last_input_token_count: int,
        effective_window: int,
        threshold: float = 0.95,
    ) -> bool:
        """检查是否需要触发 tier 4 摘要压缩。"""
        return last_input_token_count > effective_window * threshold


def _count_total_chars(messages: list[dict]) -> int:
    """粗略统计消息总字符数（用于压缩前后对比）。"""
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text") or block.get("content") or ""
                    if isinstance(text, str):
                        total += len(text)
    return total