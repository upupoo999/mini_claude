"""Presenter —— 把事件渲染成用户可读的输出（event_sink 的角色）。

loop 每步 emit 事件，Presenter 作为 event_sink 接收并渲染。
RichPresenter：交互式 CLI（rich 彩色输出，对齐 Claude Code / Codex 观感）
NullPresenter：headless（benchmark / CI）
"""
from __future__ import annotations

import sys
import time
from typing import Any, Protocol

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from mini_claude.core.protocols import Delta
from mini_claude.core.run import RunStatus
from mini_claude.core.errors import CATEGORY_LABELS
from mini_claude.core.events import (
    Event,
    ModelCallCompleted,
    ModelCallRetried,
    RunCompleted,
    RunStarted,
    ToolCallCompleted,
    ToolCallStarted,
)

# 工具图标 + 友好名（对齐 Claude Code 的 Read/Edit/Bash 命名）
_ICONS = {
    "run_shell": "💻", "read_file": "📖", "write_file": "✏️", "edit_file": "🔧",
    "list_files": "📁", "grep_search": "🔍",
    "read_skill": "🎓", "write_memory": "🧠",
}
_FRIENDLY = {
    "run_shell": "Bash", "read_file": "Read", "write_file": "Write",
    "edit_file": "Edit", "grep_search": "Grep", "list_files": "List",
    "read_skill": "Skill",
    "write_memory": "Memory",
}


def _friendly_name(name: str) -> str:
    if name.startswith("mcp__"):
        parts = name.split("__")
        return f"MCP:{parts[1]}" if len(parts) > 2 else "MCP"
    return _FRIENDLY.get(name, name)


def _brief(args: dict) -> str:
    """从参数提取简短标识，如 Read (a.py) / Bash (pytest -q) / Skill (docx)。"""
    for key in ("file_path", "command", "pattern", "path", "name", "task", "query"):
        if key in args:
            v = str(args[key])
            return f" ({v[:60]}{'...' if len(v) > 60 else ''})"
    return ""


def _preview(result: str, max_lines: int = 10, max_chars: int = 300) -> str:
    """结果预览：按行截（保留行号），超过 max_lines 显示行数提示；单行超长再按字符兜底。"""
    lines = result.splitlines()
    if len(lines) > max_lines:
        shown = "\n".join(lines[:max_lines])
        return f"{shown}\n  ... ({len(lines)} lines total, truncated)"
    if len(result) > max_chars:
        return result[:max_chars] + " ..."
    return result


def _retry_text(event: ModelCallRetried) -> str:
    """重试行：`⟳ 限流(429)，4.2s 后重试（第 2/3 次）`。

    "第 N/M 次"按**总尝试次数**说（首发算第 1 次），用户数得清还剩几次机会。
    """
    label = CATEGORY_LABELS.get(event.category, event.category)
    if event.status_code is not None:
        label += f"({event.status_code})"
    return (
        f"{label}，{event.delay_s:.1f}s 后重试"
        f"（第 {event.attempt + 1}/{event.max_attempts + 1} 次）"
    )


class Presenter(Protocol):
    def __call__(self, event: Event) -> None: ...


class MultiSink:
    """事件扇出：同一事件同时发给多个 sink（如 Presenter + Recorder）。"""

    def __init__(self, *sinks) -> None:
        self._sinks = sinks

    def __call__(self, event) -> None:
        for s in self._sinks:
            s(event)


class NullPresenter:
    """headless：丢弃所有事件（benchmark / CI 用）。"""

    def __call__(self, event: Event) -> None:
        pass


class RichPresenter:
    def __init__(self, streaming: bool = False, show_results: bool = False) -> None:
        self._console = Console(highlight=False)
        # L2 真流式：streaming=True 时 content 已由 render_delta 逐字显示，
        # 事件里不再重复打印（ModelCallCompleted 跳过 content）
        self._streaming = streaming
        # 工具结果默认折叠（对齐 Codex：只留工具行，过程不刷屏）；
        # /verbose 可展开。失败结果始终显示错误摘要。
        self._show_results = show_results
        # call_id → 工具开始时间（算耗时，对齐 Codex 的 elapsed 显示）
        self._starts: dict[str, float] = {}
        # call_id → 参数标识（完成行能对上发起；事件不带 args，避免事件膨胀）
        self._briefs: dict[str, str] = {}
        self._tty = sys.stdout.isatty()
        # L2 流式（仅 TTY）：Live 逐 delta 显示原始文本，结束时替换为 Markdown
        self._live: Live | None = None
        self._buffer = ""
        self._last_render = 0.0
        self._last_len = 0

    def render_banner(self, model: str, cwd: str, mode: str) -> None:
        """会话开头 banner：模型 / 目录 / 权限模式。"""
        self._console.print(
            Panel(
                f"[bold]Mini Claude[/bold]   [dim]model={model} · {cwd}[/dim]\n"
                f"[cyan]mode: {mode}[/cyan]",
                border_style="cyan",
            )
        )

    def render_delta(self, delta: Delta) -> None:
        """L2 真流式：TTY 下 Live 逐 delta 显示「原始文本」，结束时换成 Markdown。

        关键：Live.update() 的 refresh 默认 False（不重渲染），必须传 refresh=True，
        否则所有内容只在 stop() 时一次性输出（之前"瞬时输出"的根因）。
        非 TTY：纯逐字写 stdout。
        """
        if not delta.text:
            return
        if not self._tty:
            sys.stdout.write(delta.text)
            sys.stdout.flush()
            return
        if self._live is None:
            self._live = Live(
                "", console=self._console, auto_refresh=False,
                # crop 是安全网：正常情况下 _render_window() 已经把内容裁到屏幕内，
                # 万一某一行被 Rich 折行撑高，crop 保证它不会溢出到回滚区（B13）
                vertical_overflow="crop",
            )
            self._live.start()
        self._buffer += delta.text
        # 自适应节流：短回答每 delta 刷新（平滑）；长回答 200ms/500 字符才刷新（防 O(n^2) 拖慢）
        long_output = len(self._buffer) > 1000
        now = time.monotonic()
        if (not long_output
                or now - self._last_render >= 0.2
                or len(self._buffer) - self._last_len >= 500):
            self._live.update(Text(self._render_window()), refresh=True)   # refresh=True 关键
            self._last_render = now
            self._last_len = len(self._buffer)

    def _render_window(self) -> str:
        """只把 buffer 的**最后 N 行**交给 Live（B13 修复）。

        `vertical_overflow="visible"` 时，一旦内容高过终端，Rich 就无法擦除已经滚出
        可视区的行 → 每一帧都把半成品推进回滚区。离线复现（12 行终端 / 40 行回答）：
        同一行在回滚区出现 **30 次**，共 465 行垃圾。

        改 `crop` 能止住污染，但画面会**冻在开头**，看不到新文字（实测流式第 16 帧时
        屏上仍是第 0–11 行）。所以只喂最后 N 行：renderable 永远 ≤ 屏幕高度，
        既不污染，又能看到最新内容。
        """
        height = max(3, self._console.size.height - 1)
        lines = self._buffer.splitlines()
        if len(lines) <= height:
            return self._buffer
        return "\n".join(lines[-height:])

    def _stop_stream(self) -> None:
        """流结束：把已显示区域替换为 rich Markdown 渲染，然后停 Live。"""
        if self._live is not None:
            if self._buffer:
                self._live.update(Markdown(self._buffer), refresh=True)
            self._live.stop()
            self._live = None
        self._buffer = ""
        self._last_render = 0.0
        self._last_len = 0

    def __call__(self, event: Event) -> None:
        if isinstance(event, RunStarted):
            # 不回声 task：REPL 里输入已由用户自己打出；Claude Code 不回显
            pass
        elif isinstance(event, ModelCallCompleted):
            # streaming 模式：content 已由 render_delta 逐字显示，跳过避免重复
            if self._streaming:
                self._stop_stream()
            elif event.content:
                self._console.print(Markdown(event.content))
        elif isinstance(event, ModelCallRetried):
            self._stop_stream()   # 与工具行同一防御：别让 Live 与提示行打架
            self._console.print(f"  [yellow]⟳[/yellow] [yellow]{_retry_text(event)}[/yellow]")
        elif isinstance(event, ToolCallStarted):
            self._stop_stream()   # 防御：工具卡片前确保流已收尾
            self._starts[event.call_id] = event.timestamp
            self._briefs[event.call_id] = _brief(event.args)
            icon = _ICONS.get(event.name, "🔨")
            friendly = _friendly_name(event.name)
            label = f"{icon} {friendly}{_brief(event.args)}"
            self._console.print(f"  [bold yellow]{label}[/bold yellow]")
        elif isinstance(event, ToolCallCompleted):
            icon = _ICONS.get(event.name, "🔨")
            friendly = _friendly_name(event.name)
            brief = self._briefs.pop(event.call_id, "")
            elapsed = event.timestamp - self._starts.pop(event.call_id, event.timestamp)
            mark = "✓" if event.ok else "✗"
            color = "green" if event.ok else "red"
            head = f"{icon} {friendly}{brief} {mark}{_fmt_elapsed(elapsed)}"
            self._console.print(f"  [{color}]{head.strip()}[/{color}]")
            if not event.ok:
                self._console.print(_result_panel("    " + _preview(event.result.strip()), "red"))  # 失败必显示
            elif self._show_results:
                self._console.print(_result_panel("    " + _preview(event.result.strip()), "dim"))  # 默认折叠
        elif isinstance(event, RunCompleted):
            self._stop_stream()
            self._render_completed(event.status, event.error)

    def set_verbose(self, on: bool) -> None:
        """/verbose：展开/折叠工具结果。"""
        self._show_results = on

    def _render_completed(self, status: RunStatus, error: str | None = None) -> None:
        """收尾行：aborted / failed 带上原因（原因文案可能含 [ ]，用 Text 防 MarkupError）。"""
        value = status.value
        color = {"completed": "green", "aborted": "yellow", "failed": "red"}.get(value, "white")
        line = Text(f"■ {value}", style=f"bold {color}")
        if error:
            line.append(f" — {error}", style=color)
        self._console.print()
        self._console.print(line)


def _result_panel(text: str, color: str) -> Text:
    """工具结果：紧凑缩进文本（不套边框，观感更干净，对齐 Claude Code）。

    用 Text：结果可能含 [ ] 等方括号，防 MarkupError。
    """
    return Text(text, style=color)

# 启动 logo 的渐变色（每行一个颜色，营造渐变感）
_LOGO_COLORS = ["#00d4ff", "#4fc3f7", "#8f6fff", "#d500f9"]


def render_logo(console: Console, tagline: str = "") -> None:
    """启动大 logo：pyfiglet 渲染 + 渐变着色；未安装则回退小标题。"""
    try:
        from pyfiglet import Figlet
        fig = Figlet(font="slant")
        art = fig.renderText("Mini Claude").rstrip("\n")
        lines = art.splitlines()
        for i, line in enumerate(lines):
            console.print(Text(line, style=_LOGO_COLORS[i % len(_LOGO_COLORS)] + " bold"))
    except Exception:
        console.print(Text("Mini Claude", style="bold cyan"))
    if tagline:
        console.print(Text(tagline, style="dim"))



def _fmt_elapsed(seconds: float) -> str:
    return f"  ({seconds:.1f}s)" if seconds >= 0.05 else ""
