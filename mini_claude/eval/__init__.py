"""eval —— Aider Polyglot 基准评估（复用现有 harness，headless 跑）。

- scenarios: 扫描 polyglot-benchmark 任务（<lang>/exercises/practice/<task>/）
- runner:    单任务 = 临时副本 → headless agent 改代码 → 跑测试 → pass/fail
- metrics:   汇总 pass_rate_1 / 用时 / tokens（对齐 aider 报告口径）
- 安全：在 Docker 容器内运行（任务代码不可信），可选 --sandbox bwrap 双层
"""
from __future__ import annotations

from .scenarios import TaskInfo, discover_tasks, task_prompt
from .runner import TaskResult, run_task
from .metrics import summarize

__all__ = ["TaskInfo", "TaskResult", "discover_tasks", "task_prompt", "run_task", "summarize"]
