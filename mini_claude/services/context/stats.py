from dataclasses import dataclass

@dataclass
class ContextStats:
    """上下文窗口使用统计。"""
    peak_input_tokens: int = 0        # 单次 API 调用最大 input token
    total_compact_count: int = 0      # tier 4 触发次数
    total_snip_count: int = 0         # tier 2 剪切次数
    total_budget_truncations: int = 0 # tier 1 截断次数
    estimated_tokens_saved: int = 0   # 累计节省 token 数（估算）
    last_compact_at: float = 0.0      # 上次 compact 时间戳

    def record_compact(self, before: int, after: int) -> None:
        self.total_compact_count += 1
        self.estimated_tokens_saved += max(0, before - after)
        import time
        self.last_compact_at = time.time()