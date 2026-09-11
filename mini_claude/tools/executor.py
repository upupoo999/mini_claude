"""ToolExecutor —— 工具执行入口。

职责：前置检查（读前检查）→ 查找工具 → 执行（含超时兜底）→ 结果规范化（截断）。
出错返回带 is_error 的 ToolResult，不抛异常（模型能读到错误自己调整）；
唯一的例外是 `asyncio.CancelledError`（取消必须穿透，见 W3-T4）。
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from mini_claude.core.protocols import ToolContext, ToolResult

from .checkpoint import CheckpointManager
from .registry import ToolRegistry

MAX_RESULT_CHARS = 50000


def _truncate_result(result: str) -> str:
    """超长结果保留头尾，中间截断。"""
    if len(result) <= MAX_RESULT_CHARS:
        return result
    keep_each = (MAX_RESULT_CHARS - 60) // 2
    return (
        result[:keep_each]
        + f"\n\n[... truncated {len(result) - keep_each * 2} chars ...]\n\n"
        + result[-keep_each:]
    )


class FileStateTracker:
    """读前检查：记录文件 mtime，防止改「没读过」或「已被外部修改」的文件。"""

    def __init__(self) -> None:
        self._mtime: dict[str, float] = {}

    def _abs(self, path: str, base: str) -> str:
        """与工具 resolve() 一致：相对路径基于工作区 base 解析，而不是进程 cwd。"""
        p = Path(path)
        if p.is_absolute():
            return str(p.resolve())
        return str((Path(base) / p).resolve())

    def note_read(self, path: str, base: str) -> None:
        try:
            self._mtime[self._abs(path, base)] = os.path.getmtime(self._abs(path, base))
        except OSError:
            pass

    def note_written(self, path: str, base: str) -> None:
        try:
            self._mtime[self._abs(path, base)] = os.path.getmtime(self._abs(path, base))
        except OSError:
            pass

    def check(self, name: str, path: str, base: str) -> str | None:
        """返回错误消息；通过则返回 None。"""
        abs_path = self._abs(path, base)
        if not os.path.exists(abs_path):
            return None  # 新文件不需要先读
        verb = "writing" if name == "write_file" else "editing"
        if abs_path not in self._mtime:
            return (
                f"Error: You must read this file before {verb}. "
                f"Use read_file first to see its current contents."
            )
        if os.path.getmtime(abs_path) != self._mtime[abs_path]:
            return (
                f"Warning: {path} was modified externally since your last read. "
                f"Please read_file again before {verb}."
            )
        return None


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        file_state: FileStateTracker | None = None,
        checkpoints: CheckpointManager | None = None,
    ) -> None:
        self._registry = registry
        self._file_state = file_state or FileStateTracker()
        self._checkpoints = checkpoints

    async def execute(
        self,
        name: str,
        args: dict,
        ctx: ToolContext,
    ) -> ToolResult:
        # ① 读前检查（write/edit 专用）
        if name in ("write_file", "edit_file"):
            path = args.get("file_path", "")
            if path:
                err = self._file_state.check(name, path, ctx.cwd)
                if err:
                    return ToolResult(ok=False, is_error=True, output=err)

        # ② 检查点备份（读前检查通过后再记录旧内容，支持 /undo 回滚）
        if name in ("write_file", "edit_file"):
            path = args.get("file_path", "")
            if path and self._checkpoints is not None:
                self._checkpoints.checkpoint(ctx.cwd, path, name)

        # ③ 查找工具
        tool = self._registry.get(name)
        if tool is None:
            return ToolResult(ok=False, is_error=True, output=f"Unknown tool: {name}")

        # ③ 执行（工具级超时兜底：能力元数据声明，None = 不设限）
        caps = getattr(tool, "capabilities", None)
        timeout_s = getattr(caps, "timeout_s", None)
        try:
            result = await asyncio.wait_for(tool.run(args, ctx), timeout=timeout_s)
        except asyncio.TimeoutError:
            # 注意：3.11+ 里 asyncio.TimeoutError 就是内置 TimeoutError（Exception 子类），
            # 必须排在 except Exception 之前，否则会被吞成不可读的 ToolError
            # 能力超时是硬上限：模型通过 args 加大 timeout 也不能越过它（避免挂死）。
            return ToolResult(
                ok=False, is_error=True,
                output=(
                    f"Tool '{name}' timed out after {timeout_s:g}s "
                    "(tool limit). Try a different approach."
                ),
            )
        except Exception as e:
            return ToolResult(
                ok=False, is_error=True,
                output=f"ToolError: {type(e).__name__}: {e}\n\nPlease adjust your approach.",
            )

        # ④ 更新 mtime（读/写/编辑成功后）
        if result.ok:
            if name == "read_file":
                if args.get("file_path"):
                    self._file_state.note_read(args["file_path"], ctx.cwd)
            elif name in ("write_file", "edit_file"):
                if args.get("file_path"):
                    self._file_state.note_written(args["file_path"], ctx.cwd)

        # ⑤ 结果规范化：截断
        return ToolResult(
            ok=result.ok,
            output=_truncate_result(result.output),
            is_error=result.is_error,
        )
