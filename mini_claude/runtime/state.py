"""runtime/state —— 运行期状态迁移。

core/run.py 定义 Run「是什么」，这里管理「怎么变」+ 运行期计数。
"""
from __future__ import annotations

import json
import time
from typing import Any

from mini_claude.core.run import Run, RunStatus

MAX_DENIALS = 3  # 同一调用被拒超过此次数 → 判定死循环


def _denial_key(tool_name: str, args: dict[str, Any]) -> str:
    """同一调用的键：工具名 + 排序后的参数（参数不同视为不同调用）。"""
    return f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"


class RunState:
    def __init__(self, run: Run):
        self.run = run
        self.turns = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.denials: dict[str, int] = {}

    # ── 状态迁移 ────────────────────────────────────────────

    def mark_running(self) -> None:
        self.run.status = RunStatus.RUNNING
        self.run.started_at = time.time()

    def mark_completed(self) -> None:
        self.run.status = RunStatus.COMPLETED
        self.run.finished_at = time.time()

    def mark_failed(self, error: str) -> None:
        self.run.status = RunStatus.FAILED
        self.run.finished_at = time.time()

    def mark_aborted(self) -> None:
        self.run.status = RunStatus.ABORTED
        self.run.finished_at = time.time()

    # ── 计数 ────────────────────────────────────────────────

    def record_tokens(self, prompt: int, completion: int) -> None:
        self.total_input_tokens += prompt
        self.total_output_tokens += completion

    def record_denial(self, tool_name: str, args: dict[str, Any]) -> int:
        """记录一次拒绝，返回该调用累计被拒次数（与 DenialTracker 协议一致）。"""
        key = _denial_key(tool_name, args)
        self.denials[key] = self.denials.get(key, 0) + 1
        return self.denials[key]

    def denial_reached_limit(self, tool_name: str, args: dict[str, Any]) -> bool:
        """该调用累计被拒是否已达上限。"""
        return self.denials.get(_denial_key(tool_name, args), 0) >= MAX_DENIALS
