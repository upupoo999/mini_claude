"""Run 生命周期 —— 一次任务的「身份 + 状态」。

注意边界：
- core/run.py 只定义 Run「是什么」（类型 + 状态枚举）
- 状态如何迁移（何时从 RUNNING 变 COMPLETED）由 runtime/state.py 负责（Day 4）
- Run 不持有事件列表，事件流向 recorder，避免 Run 越来越重
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class RunStatus(Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


@dataclass
class Run:
    run_id: str
    task: str                    # 任务指令（benchmark 里 = 一道 Polyglot 题）
    cwd: Path                    # 任务工作目录（修掉 bash 没有 cwd 的坑）
    status: RunStatus = RunStatus.CREATED
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
