"""RunConfig —— 一次运行的动态约束。

类比「工单」：这次任务给多少预算、多少轮、多长超时。每次运行不同。
benchmark 场景正好用上：每个 Polyglot 题目 = 一个 Run，用 RunConfig 控成本。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RunConfig:
    max_turns: int = 50              # 单次运行最大 agentic 轮数（防死循环）
    max_tokens: int | None = None    # 总 token 上限（input + output）
    # 单个 Run（一次用户请求）的墙钟上限：默认 30 分钟。
    # None = 不限；审批等待不计入（见 runtime/loop.py 的 _DeadlineGuard）。
    # 依据：仓库内 SWE 评测单测 900s/1200s、eval/runner 120s —— 1800s 足够宽松又能防挂死。
    timeout_s: float | None = 1800.0
    trace: bool = True               # 是否记录事件流（JSONL）

    # ── 上下文压缩配置（1M 窗口，分级触发）──
    max_context_window: int = 1_000_000        # 模型上下文窗口（token）
    compress_threshold: float = 0.8            # 触发区：token 占比 ≥ 0.8
    compress_force_threshold: float = 0.95     # 强制区：token 占比 > 0.95
    compress_warn_ratio: float = 0.6           # 预警区：token 占比 ≥ 0.6（Layer 0）
    compress_turns: int = 120                  # 触发区：活跃轮次 ≥ 120
    compress_force_turns: int = 250            # 强制区：累计轮次 ≥ 250
    keep_recent_turns: int = 15                # 自动压缩保留最近轮数
    keep_recent_manual: int = 8                # /compact 保留最近轮数
    keep_recent_force: int = 3                 # 强制压缩保留最近轮数
    keep_recent_tool_results: int = 5          # L1：保留最近 N 个可剪工具结果（W4b）
    keep_recent_tool_rounds: int = 5           # L2(a)：保留最近 N 个工具回合（W4b）
    compress_cooldown: int = 10                # 压缩后冷却轮数（防频繁压缩）

    # ── 模型调用重试（W5）──
    # 只对"可重试的错误"（网络 / 超时 / 5xx / 429）生效；鉴权、参数错误立即失败。
    retry_attempts: int = 2                    # 额外重试次数（0 = 不重试，回滚开关）
    retry_max_elapsed_s: float = 60.0          # 一次模型调用内累计等待上限（秒；0 = 不等待）

    # ── 压缩档位（W6-T8）──
    #: 档位名（占比从小到大）。UI 与文档都用这一套说法，避免"预警区/安全区"各叫各的。
    COMPRESSION_LEVELS = ("safe", "warn", "trigger", "force")
    #: 档位 → 面向用户的名字（`/status` 用）。与阈值同处一个类，
    #: 加档位时不会漏掉某处文案。
    COMPRESSION_LEVEL_LABELS = {
        "safe": "安全", "warn": "预警", "trigger": "触发", "force": "强制",
    }

    def compression_level(self, ratio: float) -> str:
        """占比 → 档位名（`safe` / `warn` / `trigger` / `force`）。

        阈值与名字放在同一个类里：UI 只需要说"现在在哪个档"，
        不该自己再写一遍 `>= 0.6` 这类判断（两处判断迟早会漂移）。
        """
        if ratio > self.compress_force_threshold:
            return "force"
        if ratio >= self.compress_threshold:
            return "trigger"
        if ratio >= self.compress_warn_ratio:
            return "warn"
        return "safe"

    # 决策：不做 USD 计价（各模型价格不同不可信），只统计 token + 轮数
