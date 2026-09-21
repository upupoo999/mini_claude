"""entrypoints/ui —— REPL 的呈现层（banner / 输入栏 / 计划指引 / 共享 console）。

为什么单独一个模块（W6-T4）：主循环该只管"读一行 → 跑一轮 → 循环"，而"屏幕长什么样"
（logo、状态栏、计划指引）跟循环逻辑没有任何耦合 —— 放一起只会让 repl.py 越长越乱，
而 W6 后面还要往这两边都加东西。

依赖方向：`ui ← commands`、`ui ← repl`，本模块**不引用**它们（不制造环）。
`prompt_toolkit` 的探测也收在这里：装没装它决定"用哪个输入法"，输入相关的判断放一起。
"""
from __future__ import annotations

import html
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from mini_claude.core.todos import panel_rows
from mini_claude.entrypoints.plan import PlanState
from mini_claude.transport.presenter import render_logo

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import InMemoryHistory

    HAS_PROMPT_TOOLKIT = True
except ImportError:  # pragma: no cover
    HAS_PROMPT_TOOLKIT = False
    try:
        import readline  # noqa: F401  Linux 下让 input() 走 GNU readline
    except ImportError:
        pass

#: 全 REPL 共用同一个 Console：commands / repl 都 import 这一个实例（不是各建一个），
#: 所以测试里 patch 它能一次静音整个 REPL，也不会出现两个 console 互相插队。
_console = Console()


def stdin_is_tty() -> bool:
    """stdin 是不是交互终端。抽成函数是为了可测（sys.stdin 是 C 对象，没法 patch 方法）。"""
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def fmt_ts(ts: int) -> str:
    """时间戳 → 可读时间（含日期，/resume 跨天会话也能区分）。"""
    return time.strftime("%m-%d %H:%M:%S", time.localtime(ts))


def load_failure_reason(status: str) -> str:
    """会话读不出来的原因（面向用户，区分损坏与版本不兼容）。"""
    return {
        "corrupt": "文件损坏（JSON 解析失败或结构不对）",
        "unsupported_version": "由更新版本的 mini-claude 写出，本版本读不了",
    }.get(status, "加载失败")


def render_banner(model: str, mode: str) -> None:
    """会话开头：大 logo（pyfiglet，未装则回退）+ 信息面板。"""
    render_logo(_console, tagline="A lightweight coding agent — type /help for commands")
    _console.print(Panel(
        f"[bold cyan]Mini Claude[/bold cyan]  [dim]model={model} · {Path.cwd()}[/dim]\n"
        f"[cyan]mode: {mode}[/cyan] — type 'exit' to quit",
        border_style="cyan",
    ))


def toolbar_text(loop, plan: PlanState, *, default_mode: str, default_model: str) -> str:
    """底部常驻状态栏的文案（prompt_toolkit 的 HTML 片段）。

    两段（多行 toolbar 由 prompt_toolkit 自己支持，`Window(height=Dimension(min=1))`）：

    1. **待办块**（有才显示）：`☑ 1/3 completed · Running tests` + 待办行
    2. **状态行**：`<b>mode</b> [PLAN] | model 1234 tok`

    待办**只在这里显示**（2026-09-21 决定）：空闲时终端归 prompt_toolkit 管，
    挂着的 Live 会跟输入行互相抢屏（Live 活动期间 Rich 会把 `sys.stdout` 换成自己的
    代理，prompt_toolkit 的每次重绘都会被当成 Rich 的输出）；Run 期间则不让待办
    占用 Live（流式正文 + 等待提示已经够用，多一块待办只会挤压正文、还要多一处
    和 `input()` 抢终端的地方）。数据源始终是 `loop.todo_board`，读的时候是活的，
    所以 `/todos clear`、`/resume` 换会话都不需要额外推送。
    """
    lines = [row for row, _ in _todo_panel_rows(loop)]
    lines.append(_status_line(loop, plan, default_mode=default_mode, default_model=default_model))
    return "\n".join(lines)


def _status_line(loop, plan: PlanState, *, default_mode: str, default_model: str) -> str:
    policy = getattr(loop, "_policy", None)
    mode = getattr(policy, "_mode", default_mode) if policy else default_mode
    ledger = getattr(loop, "stats_ledger", None)
    tok = ""
    if ledger is not None:
        tok = f" {ledger.summary()['total_tokens']} tok"
    plan_txt = " [PLAN]" if plan.is_active else ""
    return f"<b>{mode}</b>{plan_txt} | {default_model}{tok}"


def _todo_panel_rows(loop) -> list[tuple[str, str]]:
    """当前会话的待办块行（没有板子 / 板子为空 → 空列表）。

    这段文案走 HTML，所以要**转义**：待办内容是模型写的，里面出现 `<` 的几率不低，
    不转义会被 prompt_toolkit 当成标签解析（轻则丢字，重则报错）。
    截断到几行：状态栏是常驻的，不能让它把屏幕吃光。
    """
    board = getattr(loop, "todo_board", None)
    if board is None or board.is_empty():
        return []
    return [
        (html.escape(text, quote=False), style)
        for text, style in panel_rows(board.todos, max_lines=TOOLBAR_TODO_LINES)
    ]


#: 状态栏里最多显示几行待办（+1 行摘要 +1 行状态）。再长就该用 `/todos` 看全量了。
TOOLBAR_TODO_LINES = 4


def make_prompt_session(loop, plan: PlanState, *, commands, default_mode: str, default_model: str):
    """建 PromptSession（Tab 补全 + 底部状态栏）；没装 prompt_toolkit 时返回 None。"""
    if not HAS_PROMPT_TOOLKIT:  # pragma: no cover
        return None
    from prompt_toolkit.completion import FuzzyCompleter, WordCompleter
    from prompt_toolkit.formatted_text import HTML

    def _toolbar():
        return HTML(toolbar_text(
            loop, plan, default_mode=default_mode, default_model=default_model,
        ))

    return PromptSession(
        history=InMemoryHistory(),
        completer=FuzzyCompleter(WordCompleter(list(commands), ignore_case=True)),
        bottom_toolbar=_toolbar,   # 底部常驻状态栏（mode/token/plan）
    )


def print_plan_guide(plan: PlanState) -> None:
    """plan 模式一轮结束后固定显示操作指引（不依赖模型输出）。"""
    if not plan.path:
        return
    exists = Path(plan.path).exists()
    title = "📋 Plan written" if exists else "📋 Plan mode（文件尚未写入）"
    _console.print(f"\n[bold cyan]{title}: {plan.path}[/bold cyan]")
    if exists:
        try:
            _console.print(Text(Path(plan.path).read_text()))   # 完整计划，供内联审阅
        except OSError:
            pass
    _console.print("[dim]  /execute 执行 | /revise <反馈> 修改 | 编辑上面的文件 | /cancel 取消[/dim]")
