"""Presenter —— 把事件渲染成用户可读的输出（event_sink 的角色）。

loop 每步 emit 事件，Presenter 作为 event_sink 接收并渲染。
RichPresenter：交互式 CLI（rich 彩色输出，对齐 Claude Code / Codex 观感）
NullPresenter：headless（benchmark / CI）

分工（W6-T1 起）：**所有终端写入走 `transport/screen.Screen`**（唯一入口），
Presenter 只负责"事件 → 显示"的翻译与语义状态（谁开始了、耗时多久、折没折叠）。
"""
from __future__ import annotations

from typing import Any, Protocol

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from mini_claude.core.protocols import Delta
from mini_claude.core.run import RunStatus
from mini_claude.core.errors import CATEGORY_LABELS
from mini_claude.core.todos import TODO_TOOL_NAME, TodoFormatError, parse_todos
from mini_claude.transport.screen import Screen
from mini_claude.core.events import (
    ContextCompressed,
    ContextCompressStarted,
    Event,
    ModelCallCompleted,
    ModelCallRetried,
    ModelCallStarted,
    RunCompleted,
    RunStarted,
    TodosUpdated,
    ToolCallCompleted,
    ToolCallStarted,
)

# 工具图标 + 友好名（对齐 Claude Code 的 Read/Edit/Bash 命名）
_ICONS = {
    "run_shell": "💻", "read_file": "📖", "write_file": "✏️", "edit_file": "🔧",
    "list_files": "📁", "grep_search": "🔍",
    "read_skill": "🎓", "write_memory": "🧠",
    TODO_TOOL_NAME: "☑",
}
_FRIENDLY = {
    "run_shell": "Bash", "read_file": "Read", "write_file": "Write",
    "edit_file": "Edit", "grep_search": "Grep", "list_files": "List",
    "read_skill": "Skill",
    "write_memory": "Memory",
    TODO_TOOL_NAME: "Todo",
}


def _friendly_name(name: str) -> str:
    if name.startswith("mcp__"):
        parts = name.split("__")
        return f"MCP:{parts[1]}" if len(parts) > 2 else "MCP"
    return _FRIENDLY.get(name, name)


def _brief(args: dict) -> str:
    """从参数提取简短标识，如 Read (a.py) / Bash (pytest -q) / Skill (docx)。"""
    if "todos" in args:
        return _todo_brief(args)
    for key in ("file_path", "command", "pattern", "path", "name", "task", "query"):
        if key in args:
            v = str(args[key])
            return f" ({v[:60]}{'...' if len(v) > 60 else ''})"
    return ""


def _todo_brief(args: dict) -> str:
    """todo_write 的标识：进度摘要 `(2/4)`。

    只用**参数**里的信息 —— 工具行在调用发起时就画了，那一刻还没有结果。
    参数不合法就不猜（真实进度以工具结果为准，失败会另外显示错误）。
    """
    items = args.get("todos")
    if not isinstance(items, list):
        return ""
    if not items:
        return " (cleared)"
    try:
        todos = parse_todos(items)
    except TodoFormatError:
        return ""
    done = sum(1 for t in todos if t.status == "completed")
    return f" ({done}/{len(todos)})"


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


def fmt_tokens(n: int) -> str:
    """token 数 → 紧凑写法（`850` / `1.6k` / `18.2k`）。

    与 `/status` 的占用行共用（口径必须一样：两处显示同一个数却写不同格式最容易被当成 bug）。
    """
    n = int(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}m"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def compress_line(event: ContextCompressed) -> Text:
    """压缩结果行：`⧉ 压缩上下文：移除 3 个工具回合 / 12 条消息（约 -1.6k tokens）`。

    只报**真的发生了什么**：为 0 的部分不出现（"移除 0 条消息"是噪音）。
    用 `Text` 而不是 markup 字符串：数字是算出来的，将来加内容不该担心方括号被吃掉。
    """
    parts = []
    if event.removed_tool_rounds:
        parts.append(f"{event.removed_tool_rounds} 个工具回合")
    if event.removed_messages:
        parts.append(f"{event.removed_messages} 条消息")
    if event.warning and not (event.removed_messages or event.removed_tool_rounds):
        # 没删也没摘：这次压缩被跳过了（例如归档写不出去 —— 不能丢没有备份的历史）
        line = Text("⧉ 压缩跳过：", style="dim")
        line.append(event.warning, style="yellow")
        return line
    title = "手动压缩上下文" if event.kind == "manual" else "压缩上下文"
    line = Text(f"⧉ {title}：移除 ", style="dim")
    line.append(" / ".join(parts) or "部分内容", style="cyan")
    if event.freed_tokens:
        line.append(f"（约 -{fmt_tokens(event.freed_tokens)} tokens）", style="dim")
    if event.summary_used:
        line.append(" + 摘要", style="dim")
    if event.warning:
        line.append(f" · ⚠ {event.warning}", style="yellow")
    return line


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
    def __init__(
        self,
        streaming: bool = False,
        show_results: bool = False,
        *,
        screen: Screen | None = None,
    ) -> None:
        # 终端写入的唯一入口（W6-T1）：Live、流式窗口、逐字输出都归它管
        self._screen = screen or Screen()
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
        # call_id → 执行中的提示文案（并行工具同时跑时才需要；见 ToolCallStarted）
        self._running: dict[str, str] = {}

    @property
    def _console(self) -> Console:
        """兼容入口：拿到底层 console（测试里 mock.patch.object 用得上）。"""
        return self._screen.console

    def render_banner(self, model: str, cwd: str, mode: str) -> None:
        """会话开头 banner：模型 / 目录 / 权限模式。"""
        self._screen.print(
            Panel(
                f"[bold]Mini Claude[/bold]   [dim]model={model} · {cwd}[/dim]\n"
                f"[cyan]mode: {mode}[/cyan]",
                border_style="cyan",
            )
        )

    def render_delta(self, delta: Delta) -> None:
        """L2 真流式：交互模式下 Live 逐 delta 显示「原始文本」，结束时换成 Markdown。

        渲染细节（节流、窗口、Live 生命周期）全在 Screen 里；非 TTY 由 Screen
        退化为逐字写 stdout。
        """
        self._screen.push_stream(delta.text)

    def _stop_stream(self) -> None:
        """流结束：把已显示区域换成 Markdown，然后收起 Live（Screen 负责细节）。"""
        text = self._screen.stream_text
        self._screen.end_stream(Markdown(text) if text else None)

    def __call__(self, event: Event) -> None:
        if isinstance(event, RunStarted):
            # 不回声 task：REPL 里输入已由用户自己打出；Claude Code 不回显
            pass
        elif isinstance(event, ModelCallStarted):
            # 模型调用的静默期：给一行会自己擦掉的 spinner，用户能区分
            # "在等模型"和"卡死了"（W6-T2）。首个 delta 或结束时自动让位。
            self._screen.set_busy("等待模型…")
        elif isinstance(event, ModelCallCompleted):
            self._screen.set_busy(None)
            # streaming 模式：content 已由 render_delta 逐字显示，跳过避免重复
            if self._streaming:
                self._stop_stream()
            elif event.content:
                self._screen.print(Markdown(event.content))
        elif isinstance(event, ModelCallRetried):
            self._stop_stream()   # 与工具行同一防御：别让 Live 与提示行打架
            # 但等待提示要留着：退避期间确实还在等，用户该看得见
            self._screen.print(f"  [yellow]⟳[/yellow] [yellow]{_retry_text(event)}[/yellow]")
        elif isinstance(event, ToolCallStarted):
            self._stop_stream()   # 防御：工具卡片前确保流已收尾
            self._starts[event.call_id] = event.timestamp
            self._briefs[event.call_id] = _brief(event.args)
            icon = _ICONS.get(event.name, "🔨")
            friendly = _friendly_name(event.name)
            label = f"{icon} {friendly}{_brief(event.args)}"
            self._screen.print(f"  [bold yellow]{label}[/bold yellow]")
            # 工具执行期同样是"没输出但在做事"的静默期（一个 run_shell 可以跑几分钟）。
            # 提示行与工具卡片分工：卡片进回滚区当记录，提示行原地刷新报"还在跑、跑了多久"。
            # 并行工具（concurrency_safe，loop 用 gather）用表记账：谁跑完都可能不是全部跑完。
            self._running[event.call_id] = f"{friendly} 执行中…"
            self._screen.set_busy(self._running[event.call_id])
        elif isinstance(event, ToolCallCompleted):
            # 先收提示行再打完成行：不然完成行会印在提示行下面（观感错位）。
            # 还有工具在跑就换成它的文案；都跑完才清（清完必须不留痕）。
            self._running.pop(event.call_id, None)
            self._screen.set_busy(next(reversed(self._running.values())) if self._running else None)
            icon = _ICONS.get(event.name, "🔨")
            friendly = _friendly_name(event.name)
            brief = self._briefs.pop(event.call_id, "")
            elapsed = event.timestamp - self._starts.pop(event.call_id, event.timestamp)
            mark = "✓" if event.ok else "✗"
            color = "green" if event.ok else "red"
            head = f"{icon} {friendly}{brief} {mark}{_fmt_elapsed(elapsed)}"
            self._screen.print(f"  [{color}]{head.strip()}[/{color}]")
            if not event.ok:
                self._screen.print(_result_panel("    " + _preview(event.result.strip()), "red"))  # 失败必显示
            elif self._show_results:
                self._screen.print(_result_panel("    " + _preview(event.result.strip()), "dim"))  # 默认折叠
        elif isinstance(event, ContextCompressStarted):
            # 压缩里唯一会等几秒的步骤（调模型写摘要）：此时屏幕必须有反馈，
            # 否则敲完 `/compact` 的观感就是"命令没反应"（W6-T8 需求 §5.5）。
            self._screen.set_busy("正在压缩上下文…")
        elif isinstance(event, ContextCompressed):
            self._screen.set_busy(None)
            self._screen.print(compress_line(event))
        elif isinstance(event, TodosUpdated):
            # 常驻面板（W6-T7）：运行期间显示，和流式窗口/等待提示同处一个 Live
            self._screen.set_todos(event.todos)
        elif isinstance(event, RunCompleted):
            self._screen.set_busy(None)   # 任何收尾路径都不留残影
            self._running.clear()         # 中断在工具中途：不会有完成事件来销账
            self._stop_stream()
            # 面板只活在 Run 期间：Run 一结束就该把终端让回 prompt_toolkit
            # （否则那个 Live 会一直挂在那儿，和下一轮的输入行抢屏幕）。
            # 空闲期的待办显示由底部状态栏承担（entrypoints/ui.py）。
            self._screen.set_todos(())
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
        self._screen.print()
        self._screen.print(line)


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
