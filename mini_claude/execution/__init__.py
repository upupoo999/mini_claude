"""execution —— 执行层（L1 软沙盒 / L2 硬沙盒的宿主）。

- base.py:   ExecResult + ExecutionEnv 协议
- local.py:  LocalExecEnv（本机执行 + 超时/进程组 kill/env 白名单/输出上限）
- bwrap.py:  （后续 L2）bwrap 进程隔离
"""
from __future__ import annotations

from .base import ExecResult, ExecutionEnv
from .bwrap import BwrapExecEnv
from .local import LocalExecEnv, sanitize_env

__all__ = [
    "ExecResult", "ExecutionEnv", "LocalExecEnv", "BwrapExecEnv", "sanitize_env",
]
