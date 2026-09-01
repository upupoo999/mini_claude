"""路径解析助手：所有文件工具都相对 Run 的工作目录（ctx.cwd）解析，不再相对进程目录。

v2：新增工作区边界硬检查（执行层物理约束，不依赖权限层）——
权限层决定"要不要确认"，执行层决定"能不能做"（bypassPermissions 也拦不住）。
"""
from __future__ import annotations

import os
from pathlib import Path

from mini_claude.core.protocols import ToolContext


def resolve(path: str, ctx: ToolContext) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(ctx.cwd) / p


def is_within_workspace(path: str | Path, ctx: ToolContext) -> bool:
    """resolve 后判断是否在工作区内（跟随软链，防逃逸）。"""
    try:
        resolved = Path(path).resolve()
        ws = Path(ctx.cwd).resolve()
        return str(resolved) == str(ws) or str(resolved).startswith(str(ws) + os.sep)
    except OSError:
        return False


def ensure_within_workspace(path: Path, ctx: ToolContext) -> None:
    """写类工具硬边界：越界直接抛错（防 bypassPermissions 写坏宿主）。"""
    if not is_within_workspace(path, ctx):
        raise ValueError(
            f"拒绝写入工作区外路径: {path}（write/edit 只允许写 {ctx.cwd} 内）"
        )
