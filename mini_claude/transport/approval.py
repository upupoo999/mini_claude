"""ApprovalHandler 实现 —— 处理权限决策里的 ask。

- CLIApprovalHandler：交互式弹窗（y/n）
- AutoApproveHandler：自动放行（benchmark / --yolo 兜底）
- AutoDenyHandler：自动拒绝（测试）
"""
from __future__ import annotations

import sys
import threading
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from mini_claude.core.protocols import PermissionDecision, Tool

_console = Console(highlight=False)


class TerminalInterrupt:
    """协调 ESC/Ctrl+C 监听（raw 模式）与 input() 交互。

    关键：读线程和 input() 不能同时读 stdin（会互相抢字节，导致 y 被吞）。
    所以 set_raw() = 开 raw + 启动读线程；unset_raw() = 停读线程 + 恢复 cooked。
    input() 期间必须 unset_raw()，输完再 set_raw()。
    单例：REPL 的 watcher 与审批弹窗共享同一份终端状态。
    """

    def __init__(self) -> None:
        self._fd = sys.stdin.fileno()
        self._saved = None
        self._raw = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cancel = None

    # ── 供 REPL watcher 使用 ──────────────────────────────

    def watch(self, cancel) -> None:
        """注册取消回调并开始监听（每轮 run 开始时）。"""
        self._cancel = cancel
        self.set_raw()

    def unwatch(self) -> None:
        self.unset_raw()
        self._cancel = None

    # ── raw/cooked 切换 ───────────────────────────────────

    def set_raw(self) -> None:
        if not sys.stdin.isatty():
            return
        if self._thread is not None and self._thread.is_alive():
            return   # 已在监听
        try:
            import termios
            import tty
            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            self._raw = True
        except Exception:
            self._raw = False
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def unset_raw(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        if self._raw and self._saved is not None:
            try:
                import termios
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            except Exception:
                pass
            self._raw = False

    def _read_loop(self) -> None:
        import os
        import select
        while not self._stop.is_set():
            try:
                r, _, _ = select.select([self._fd], [], [], 0.1)
            except (OSError, ValueError):
                break
            if not r:
                continue
            try:
                ch = os.read(self._fd, 1)
            except OSError:
                break
            if ch in (b"\x1b", b"\x03") and self._cancel is not None:
                try:
                    self._cancel()
                except Exception:
                    pass
                break


terminal_interrupt = TerminalInterrupt()


def _action_preview(name: str, args: dict[str, Any]) -> str:
    """从参数提取"将要执行什么"的简短描述（弹窗直接展示，不用再按 ?）。"""
    if name == "run_shell":
        return args.get("command", "")
    for key in ("file_path", "path", "directory"):
        if key in args:
            return f"{key}: {args[key]}"
    if args:
        return str(args)
    return ""


class CLIApprovalHandler:
    def __init__(self, screen=None) -> None:
        self.last_note: str = ""   # deny 时用户补充的说明（loop 读取发给模型）
        # Screen（可选）：有它才能做到两件事 —— 输出走**唯一写入者**，
        # 以及在 input() 期间把 Live 收掉（见 ask() 的注释）。
        self._screen = screen

    async def ask(self, decision: PermissionDecision, tool: Tool, args: dict[str, Any]) -> bool:
        reason = decision.reason or f"{tool.name} requires approval"
        body = Text()
        body.append(f"⚠ {reason}", style="yellow")
        preview = _action_preview(tool.name, args)
        if preview:
            body.append(f"\n将要执行: ", style="cyan")
            body.append(preview, style="bold")
        # 审批面板走 Screen（唯一写入者）：自己开一个 Console 会绕过 Live 的重绘钩子。
        # `input()` 之前必须把 Live 停掉 —— 提示行与 tty 回声会顶偏 Live 的区域，
        # 之后每次刷新都把上一帧提交进回滚区（面板摘要重复 N 次，2026-09-21 真机复现）。
        out = self._screen.print if self._screen is not None else _console.print
        if self._screen is not None:
            self._screen.pause()
        out(Panel(body, border_style="yellow"))
        terminal_interrupt.unset_raw()   # 恢复 cooked，否则 input() 在 raw 模式下会卡
        try:
            while True:
                answer = input("  Allow? (y/n, ? for 完整参数): ").strip().lower()
                if answer == "?":
                    out(f"    [dim]tool: {tool.name}[/dim]")
                    out(f"    [dim]args: {args}[/dim]")
                    continue
                if answer in ("y", "yes"):
                    return True
                if answer in ("n", "no", ""):
                    try:
                        note = input("  补充说明（可选，回车跳过，将发给模型）: ").strip()
                    except (EOFError, KeyboardInterrupt):
                        note = ""
                    self.last_note = note
                    return False
        except (EOFError, KeyboardInterrupt):
            return False
        finally:
            terminal_interrupt.set_raw()   # 重新 raw（让 ESC 继续可中断）
            if self._screen is not None:
                self._screen.resume()      # 把在途内容（等待行等）重新画回终端（只画一份）


class AutoApproveHandler:
    """自动放行（benchmark / headless）。"""

    async def ask(self, decision: PermissionDecision, tool: Tool, args: dict[str, Any]) -> bool:
        return True


class AutoDenyHandler:
    async def ask(self, decision: PermissionDecision, tool: Tool, args: dict[str, Any]) -> bool:
        return False
