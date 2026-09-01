"""execution/base —— 执行层协议（L1 沙盒分层核心）。

分层（对齐 Codex / Claude Code 的"策略层 + 执行层"解耦）：
    L0 策略层    tools/permissions.py  能不能做（allow/ask/deny + 模式）
    L1 执行层    execution/             怎么跑（超时/进程组/环境/输出上限）
    L2 隔离层    execution/bwrap.py     跑在哪（bwrap 进程隔离，后续实现）

bash 工具不再直接碰 subprocess，只依赖 ExecutionEnv —— 换后端（本地 / bwrap /
docker）对上层透明。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ExecResult:
    ok: bool
    output: str
    returncode: int = 0
    timed_out: bool = False


@runtime_checkable
class ExecutionEnv(Protocol):
    """执行后端契约。LocalExecEnv / BwrapExecEnv 都是它的实现。"""

    async def run(
        self,
        command: str,
        cwd: str,
        timeout: float = 30.0,
    ) -> ExecResult:
        ...
