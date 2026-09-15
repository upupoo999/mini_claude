"""entrypoints/repl —— 交互式 REPL。

用 prompt_toolkit 处理输入（修复裸 input() 退格/方向键/CJK 编辑错乱 + 历史）。
无 prompt_toolkit 时回退 input() + readline（Linux 下也能正常编辑）。
"""
from __future__ import annotations

import asyncio
import difflib
import re
import sys
import threading
import time
import uuid
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from mini_claude.core.errors import ModelCallError
from mini_claude.core.messages import SystemMessage, UserMessage
from mini_claude.config.run import RunConfig
from mini_claude.transport.approval import terminal_interrupt
from mini_claude.transport.presenter import RichPresenter, render_logo
from mini_claude.entrypoints.plan import PlanState
from mini_claude.core.run import Run
from mini_claude.runtime.loop import RunAborted
from mini_claude.session.manager import SessionManager
from mini_claude.session.store import list_sessions, load_session_data, save_session

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import InMemoryHistory

    _HAS_PT = True
except ImportError:  # pragma: no cover
    _HAS_PT = False
    try:
        import readline  # noqa: F401  Linux 下让 input() 走 GNU readline
    except ImportError:
        pass

_console = Console()

# / 命令清单（Tab 补全 + /help 用）
_COMMANDS = [
    "/help", "/compact", "/history", "/restore", "/undo", "/stats", "/status",
    "/resume", "/mcp", "/skill", "/verbose", "/mode", "/plan", "/execute",
    "/revise", "/cancel", "/plan-path", "/exit", "exit",
]

def _print_help() -> None:
    """ /help —— 分类 + 对齐的命令说明（Claude Code 风格）。"""
    sections = [
        ("Session", [
            ("/resume", "列出项目会话（按时间倒排 + 首条消息），输入序号进入；--resume 无参=最近"),
            ("/exit", "退出 REPL（等价：直接输入 exit / Ctrl+C）"),
        ]),
        ("Context", [
            ("/compact", "手动压缩上下文：保留最近轮 + 归档快照"),
            ("/history", "列出压缩归档（配合 /restore 回滚）"),
            ("/restore <seq>", "回滚到指定归档点（seq 见 /history）"),
        ]),
        ("Tools", [
            ("/undo [N]", "列出文件修改检查点；N=回滚最近第 N 条，q 取消"),
        ]),
        ("Stats", [
            ("/stats", "本次启动 token 消耗"),
            ("/status", "当前状态：模式 / 会话 id / 模型 / MCP / 技能"),
            ("/verbose", "切换工具结果展开/折叠（默认折叠，对齐 Codex）"),
            ("/mode [mode]", "查看/切换权限模式：default / acceptEdits / bypassPermissions / dontAsk"),
        ]),
        ("MCP", [
            ("/mcp [server]", "查看已连接 MCP server；/mcp <server> 看工具详情"),
        ]),
        ("Skills", [
            ("/skill [name]", "查看可用技能；/skill <name> 看 SKILL.md 全文"),
        ]),
        ("Plan", [
            ("/plan <任务>", "进入 plan 模式：只读探索 + 写计划文件"),
            ("/execute", "执行已批准的计划"),
            ("/revise <反馈>", "按反馈修订计划"),
            ("/cancel", "取消当前 plan"),
            ("/plan-path", "显示计划文件路径"),
        ]),
    ]
    table = Table(box=box.SIMPLE_HEAD, show_header=False, pad_edge=False, expand=False)
    for title, cmds in sections:
        table.add_row(f"[bold cyan]{title}[/bold cyan]", "")
        for cmd, desc in cmds:
            table.add_row(f"  [green]{cmd}[/green]", f"[dim]{desc}[/dim]")
    _console.print(Panel(
        table,
        title="[bold]Commands[/bold]",
        border_style="cyan",
        subtitle="[dim]/ 命令支持 Tab 补全 · exit 退出[/dim]",
    ))


def _suggest_command(line: str) -> str:
    """给拼错的 /命令 猜一个最接近的候选；猜不到返回空串。"""
    word = line.split()[0].lstrip("/")
    if Path("/" + word).exists():   # /tmp、/home … 是真实路径，别硬凑一个命令
        return ""
    pool = [c.lstrip("/") for c in _COMMANDS]
    matches = difflib.get_close_matches(word, pool, n=1, cutoff=0.6)
    if matches and matches[0] != word:
        return f"（你是不是想输入 /{matches[0]}？）"
    return ""


def _stdin_is_tty() -> bool:
    """stdin 是不是交互终端。抽成函数是为了可测（sys.stdin 是 C 对象，没法 patch 方法）。"""
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _looks_like_command(line: str) -> bool:
    """这一行是不是「想敲命令但敲错了」→ 本地拒绝，别拿去调模型。

    两种形态都算：
      - `/foo`（无空格）：一定是命令意图
      - `/foo bar`（有空格）：只有 `foo` 像命令名、且 `/foo` 不是真实路径时才算 ——
        否则 `/tmp 是什么`、`/home/u/x 看一下` 这类本来就是发给模型的话
        （实测：`/model default` 原来会被当普通消息发出去，白烧 token）
    """
    if re.match(r"^/[a-zA-Z][\w-]*$", line):
        return True
    m = re.match(r"^/([a-zA-Z][\w-]*)\s+\S", line)
    if not m:
        return False
    return not Path("/" + m.group(1)).exists()


def _fmt_ts(ts: int) -> str:
    """时间戳 → 可读时间（含日期，/resume 跨天会话也能区分）。"""
    return time.strftime("%m-%d %H:%M:%S", time.localtime(ts))


async def handle_repl_command(loop, session, line: str) -> bool:
    """处理 / 开头的命令：/compact /history /restore <seq>。返回 True 表示已消费。"""
    asm = getattr(loop, "_assembler", None)
    line = line.strip()
    if line == "/compact":
        if session is None:
            _console.print("[yellow]先聊一轮再 /compact[/yellow]")
            return True
        if asm is None:
            _console.print("[yellow]no context assembler[/yellow]")
            return True
        before = len(asm.archiver.list_archives(asm.namespace))
        await asm.force_compress(session.history)
        # W4b：没删到东西就不会归档 —— 别对用户谎报"已压缩"
        if len(asm.archiver.list_archives(asm.namespace)) > before:
            _console.print("[dim]compressed (kept recent turns + archived snapshot)[/dim]")
        else:
            _console.print("[dim]nothing to compact[/dim]")
        return True
    if line == "/history":
        if asm is None:
            _console.print("[yellow]no context assembler[/yellow]")
            return True
        archives = asm.archiver.list_archives(asm.namespace)
        if not archives:
            _console.print("[dim]no archives yet[/dim]")
            return True
        for a in archives:
            _console.print(
                f"  [cyan][{a.get('seq')}][/cyan] {a.get('trigger','?')} | "
                f"{a.get('turns_count','?')}轮/{a.get('message_count','?')}条 | "
                '首="' + str(a.get('first_user','')) + '" | 末="' + str(a.get('last_user','')) + '"'
            )
        return True
    if line.startswith("/restore"):
        parts = line.split()
        if len(parts) < 2 or not parts[1].isdigit():
            _console.print("[yellow]usage: /restore <seq>[/yellow]")
            return True
        if session is None:
            _console.print("[yellow]先聊一轮再 /restore[/yellow]")
            return True
        seq = int(parts[1])
        if asm is None:
            _console.print("[yellow]no context assembler[/yellow]")
            return True
        msgs = asm.archiver.load_archive(asm.namespace, seq)
        if msgs is None:
            _console.print(f"[red]archive {seq} not found (see /history)[/red]")
            return True
        session.replace(msgs)
        # 历史被整体替换：压缩状态由 revision 机制自动重置（W4-T4），
        # 但落盘的 usage 基线要显式丢掉，否则下次 /resume 会拿旧测量点当基线。
        session.meta.pop("last_usage", None)
        _console.print(f"[green]restored to archive {seq} ({len(msgs)} messages)[/green]")
        return True
    if line == "/mcp" or line.startswith("/mcp "):
        return _cmd_mcp(loop, line)
    if line == "/undo" or line.startswith("/undo "):
        return _cmd_undo(loop, line)
    if line == "/stats":
        return _cmd_stats(loop)
    if line == "/skill" or line.startswith("/skill "):
        return _cmd_skill(loop, line)
    if line == "/help":
        _print_help()
        return True
    if line == "/verbose":
        return _cmd_verbose(loop)
    if line == "/mode" or line.startswith("/mode "):
        return _cmd_mode(loop, line)
    return False


# 权限模式效果说明（/mode 展示用）
_MODE_DESC = {
    "default": "标准：只读工具自动放行；写文件/编辑/命令需确认（无 allow 规则就 ask）",
    "acceptEdits": "自动接受编辑：写文件/编辑自动放行；run_shell 仍按默认确认",
    "bypassPermissions": "绕过权限：所有工具自动放行（显式 deny 规则仍生效）",
    "dontAsk": "不询问：未预批准的（含无 allow 规则）直接拒绝",
    "plan": "规划模式：只读探索 + 只能写 plan 文件（请用 /plan 进入，不放 /mode 切换）",
}


def _cmd_mode(loop, line: str) -> bool:
    """ /mode —— 运行中查看/切换权限模式（等效 --yolo / --accept-edits 等）。"""
    policy = getattr(loop, "_policy", None)
    if policy is None:
        _console.print("[yellow]no permission policy[/yellow]")
        return True
    parts = line.split()
    if len(parts) == 1:
        cur = getattr(policy, "_mode", "?")
        _console.print(f"  当前模式: [cyan]{cur}[/cyan]")
        _console.print(f"    [dim]{_MODE_DESC.get(cur, '')}[/dim]")
        _console.print("[dim]  可切换: default / acceptEdits / bypassPermissions / dontAsk（plan 用 /plan）[/dim]")
        return True
    mode = parts[1]
    switchable = ("default", "acceptEdits", "bypassPermissions", "dontAsk")
    if mode not in switchable:
        if mode == "plan":
            _console.print("[yellow]plan 模式请用 /plan <任务> 进入（需同时设置 plan 文件）[/yellow]")
        else:
            _console.print(f"[yellow]无效模式 '{mode}'（可选: {', '.join(switchable)}）[/yellow]")
        return True
    policy.set_mode(mode)
    _console.print(f"[green]权限模式已切换: {mode}[/green]")
    _console.print(f"    [dim]{_MODE_DESC[mode]}[/dim]")
    return True


def _cmd_verbose(loop) -> bool:
    """/verbose —— 切换工具结果展开/折叠。"""
    sink = getattr(loop, "_event_sink", None)
    if sink is None:
        _console.print("[yellow]no presenter[/yellow]")
        return True
    sinks = getattr(sink, "_sinks", None) or [sink]
    toggled = None
    for s in sinks:
        if isinstance(s, RichPresenter):
            on = not s._show_results
            s.set_verbose(on)
            toggled = on
    if toggled is None:
        _console.print("[yellow]no RichPresenter[/yellow]")
        return True
    _console.print(f"[dim]工具结果：{'展开' if toggled else '折叠'}[/dim]")
    return True


def _cmd_status(loop, session, plan, session_id: str = "?") -> None:
    """/status —— 当前状态：模式 / plan / 会话 / MCP / 技能 / 统计。"""
    policy = getattr(loop, "_policy", None)
    mode = getattr(policy, "_mode", "?") if policy else "?"
    plan_txt = plan.path if plan.is_active else "[dim]inactive[/dim]"
    n_msgs = len(session.history) if session is not None else 0

    mcp = getattr(loop, "mcp_manager", None)
    mcp_txt = f"{len(mcp._connections)} server(s)" if mcp and mcp._connections else "[dim]none[/dim]"
    skills = getattr(loop, "skill_library", None)
    skills_txt = f"{len(skills.list())} skill(s)" if skills else "[dim]n/a[/dim]"

    ledger = getattr(loop, "stats_ledger", None)
    if ledger is not None:
        s = ledger.summary()
        stats_txt = f"{s['calls']} call(s) / {s['total_tokens']} tokens"
    else:
        stats_txt = "[dim]n/a[/dim]"

    _console.print("[bold cyan]Status[/bold cyan]")
    _console.print(f"  mode      {mode}")
    _console.print(f"  plan      {plan_txt}")
    _console.print(f"  session   [cyan]{session_id}[/cyan] ({n_msgs} messages)")
    _console.print(f"  mcp       {mcp_txt}")
    _console.print(f"  skills    {skills_txt}")
    _console.print(f"  tokens    {stats_txt}")


def _load_failure_reason(status: str) -> str:
    """会话读不出来的原因（面向用户，区分损坏与版本不兼容）。"""
    return {
        "corrupt": "文件损坏（JSON 解析失败或结构不对）",
        "unsupported_version": "由更新版本的 mini-claude 写出，本版本读不了",
    }.get(status, "加载失败")


def _cmd_resume(line: str, system_prompt: str):
    """ /resume —— 列出项目会话（按上次打开时间倒排），输入序号进入。

    返回 (新 session_id, 新 session)；取消返回 None。
    """
    cwd = str(Path.cwd())
    sessions = list_sessions(cwd)
    if not sessions:
        _console.print("[dim]no saved sessions yet[/dim]")
        _console.print("[dim]  （聊几轮后会自动保存；之后 /resume 可恢复）[/dim]")
        return None

    _console.print(f"[bold cyan]Sessions ({len(sessions)})[/bold cyan]")
    for i, s in enumerate(sessions, 1):
        when = _fmt_ts(int(s.get("updated_at") or 0))
        first = (s.get("first_user") or "").replace("\n", " ")
        n = s.get("n_turns", 0)
        _console.print(f"  [cyan][{i}][/cyan] {when}  {n} 轮  [dim]{first[:60]}[/dim]")

    chosen: int | None = None
    parts = line.split()
    if len(parts) > 1 and parts[1].isdigit():
        chosen = int(parts[1])
    if chosen is None:
        try:
            ans = input("输入序号进入会话，或 q 取消：").strip().lower()
        except (EOFError, KeyboardInterrupt):
            _console.print("[dim]cancelled[/dim]")
            return None
        if ans in ("q", "cancel", ""):
            _console.print("[dim]cancelled[/dim]")
            return None
        if not ans.isdigit():
            _console.print("[yellow]无效输入，已取消[/yellow]")
            return None
        chosen = int(ans)
    if not (1 <= chosen <= len(sessions)):
        _console.print(f"[red]无效序号 {chosen}[/red]")
        return None

    sid = sessions[chosen - 1]["id"]
    data = load_session_data(sid, cwd)
    if data is None or not data.ok:
        reason = "文件不存在" if data is None else _load_failure_reason(data.status)
        _console.print(f"[red]session '{sid}' 无法加载：{reason}[/red]")
        return None
    new_session = SessionManager("", session_id=sid, meta=data.meta)
    new_session.restore(data.messages)
    if new_session.history and isinstance(new_session.history[0], SystemMessage):
        new_session.history[0] = SystemMessage(content=system_prompt)
    turns = sum(1 for m in data.messages if isinstance(m, UserMessage))
    _console.print(f"[green]✓ 已进入会话 {sid} ({turns} 轮)[/green]")
    return (sid, new_session)




def _cmd_mcp(loop, line: str) -> bool:
    """ /mcp —— 只读查看已连接的 MCP server 和工具。"""
    registry = getattr(loop, "_registry", None)
    if registry is None:
        _console.print("[yellow]no tool registry[/yellow]")
        return True
    tools = [t for t in registry.iter_tools() if t.name.startswith("mcp__")]
    if not tools:
        _console.print("[dim]no MCP servers connected[/dim]")
        _console.print("[dim]  add servers in .mini_claude/mcp.json and restart[/dim]")
        return True
    by_server: dict[str, list] = {}
    for t in tools:
        parts = t.name.split("__")
        server = parts[1] if len(parts) > 2 else "?"
        by_server.setdefault(server, []).append(t)
    parts = line.split()
    if len(parts) == 1:
        _console.print(f"[bold cyan]MCP servers ({len(by_server)} connected)[/bold cyan]")
        for server, ts in sorted(by_server.items()):
            _console.print(f"  [cyan]{server}[/cyan] ({len(ts)} tool{'s' if len(ts) != 1 else ''})")
        _console.print("[dim]  /mcp <server> 查看工具详情[/dim]")
        return True
    server = parts[1]
    ts = by_server.get(server)
    if not ts:
        _console.print(f"[red]server '{server}' not connected[/red]")
        return True
    _console.print(f"[bold cyan]{server} — {len(ts)} tool(s)[/bold cyan]")
    for t in ts:
        _console.print(f"  [cyan]{t.name}[/cyan]")
        desc = (t.description or "").strip()
        if desc:
            _console.print(Text(desc, style="dim"))   # 全文，不解析 markup
    return True


def _cmd_undo(loop, line: str) -> bool:
    """ /undo —— 文件修改回滚（checkpoint）。"""
    manager = getattr(loop, "checkpoint_manager", None)
    if manager is None:
        _console.print("[yellow]checkpoint manager not available[/yellow]")
        return True
    cwd = str(Path.cwd())
    entries = manager.list(cwd)
    if not entries:
        _console.print("[dim]no checkpoints yet (write/edit 会创建)[/dim]")
        return True
    d = manager.dir_for(cwd)
    _console.print(f"[bold cyan]Recent changes[/bold cyan]  (dir: {d})")
    for i, e in enumerate(entries, 1):
        bak = e.get("backup") or "(new file)"
        _console.print(
            f"  [cyan][{i}][/cyan] {e['file']}  "
            f"({e.get('tool','?')} {_fmt_ts(e.get('ts', 0))})  → {bak}"
        )
    parts = line.split()
    n: int | None = None
    if len(parts) > 1 and parts[1].isdigit():
        n = int(parts[1])
    else:
        try:
            ans = input("输入编号回滚，或输入 q 取消：").strip().lower()
        except (EOFError, KeyboardInterrupt):
            _console.print("[dim]cancelled[/dim]")
            return True
        if ans in ("q", "cancel", "quit", ""):
            _console.print("[dim]cancelled[/dim]")
            return True
        if not ans.isdigit():
            _console.print("[yellow]无效输入，已取消[/yellow]")
            return True
        n = int(ans)
    target = manager.undo(cwd, n)
    if target is None:
        _console.print(f"[red]无效编号 {n}[/red]")
        return True
    verb = "deleted" if not target.get("existed") else "restored"
    _console.print(f"[green]✓ {verb}: {target['file']}[/green]")
    return True


def _cmd_stats(loop) -> bool:
    """ /stats —— 本次启动（会话）的 token 消耗汇总。"""
    ledger = getattr(loop, "stats_ledger", None)
    if ledger is None:
        _console.print("[yellow]stats not enabled (CLI 启动时接入)[/yellow]")
        return True
    s = ledger.summary()
    _console.print(f"[bold cyan]Stats[/bold cyan]  ({s['calls']} model call{'s' if s['calls'] != 1 else ''})")
    _console.print(f"  input      {s['prompt_tokens']:>8} tokens")
    out_extra = f"（其中 reasoning {s['reasoning_tokens']}）" if s["reasoning_tokens"] else ""
    _console.print(f"  output     {s['completion_tokens']:>8} tokens{out_extra}")
    _console.print(f"  total      {s['total_tokens']:>8} tokens")
    if s["cached_tokens"]:
        _console.print(f"  cached     {s['cached_tokens']:>8} tokens saved（不计入 total）")
    if s["models"]:
        _console.print("  models     " + ", ".join(f"{m}×{c}" for m, c in s["models"].items()))
    # 重试计数来自 loop（进程内累计）：0 也打出来 —— 用户才分得清"没重试"和"没接线"
    retries = getattr(loop, "retry_count", 0)
    _console.print(f"  retries    {retries:>8} 次（模型调用自动重试）")
    return True


def _cmd_skill(loop, line: str) -> bool:
    """ /skill —— 只读查看可用技能。"""
    library = getattr(loop, "skill_library", None)
    if library is None:
        _console.print("[yellow]skill library not available[/yellow]")
        return True
    skills = library.list()
    if not skills:
        _console.print("[dim]no skills found[/dim]")
        _console.print("[dim]  put skills in .mini_claude/skills/<name>/SKILL.md or ~/.mini_claude/skills/[/dim]")
        return True
    parts = line.split()
    if len(parts) == 1:
        _console.print(f"[bold cyan]Skills ({len(skills)})[/bold cyan]")
        for s in skills:
            desc = (s.description or "").replace("\n", " ").strip()
            _console.print(f"  [cyan]{s.name}[/cyan] ({s.source})")
            if desc:
                _console.print(f"      [dim]{desc[:120]}[/dim]")
        _console.print("[dim]  /skill <name> 查看全文[/dim]")
        return True
    name = parts[1]
    content = library.read(name)
    if content is None:
        _console.print(f"[red]unknown skill '{name}'[/red]")
        return True
    _console.print(f"[bold cyan]{name} — SKILL.md[/bold cyan]")
    _console.print(Text(content))   # 全文，不解析 markup（SKILL.md 可能含 [ ] 等）
    return True


class _InterruptWatcher:
    """运行期间监听 ESC / Ctrl+C，取消当前 run（通过共享 terminal_interrupt）。

    terminal_interrupt 保证：input() 期间停读线程，避免抢字节；无 TTY 时自动降级。
    """

    def __init__(self, task, loop) -> None:
        self._task = task
        self._loop = loop

    def start(self) -> None:
        terminal_interrupt.watch(
            lambda: self._loop.call_soon_threadsafe(self._task.cancel)
        )

    def stop(self) -> None:
        terminal_interrupt.unwatch()


async def run_repl(
    loop,
    system_prompt: str,
    session_id: str = "repl",
    resume: bool = False,
    show_trace: bool = False,
    run_config: RunConfig | None = None,
) -> None:
    model = getattr(loop, "model_name", "?")
    mode = getattr(loop, "permission_mode", "?")
    # 大 logo（pyfiglet，未装则回退）+ 信息面板
    render_logo(_console, tagline="A lightweight coding agent — type /help for commands")
    _console.print(Panel(
        f"[bold cyan]Mini Claude[/bold cyan]  [dim]model={model} · {Path.cwd()}[/dim]\n"
        f"[cyan]mode: {mode}[/cyan] — type 'exit' to quit",
        border_style="cyan",
    ))

    ps = None
    if _HAS_PT:
        from prompt_toolkit.completion import FuzzyCompleter, WordCompleter
        from prompt_toolkit.formatted_text import HTML

        def _toolbar() -> HTML:
            policy = getattr(loop, "_policy", None)
            cur_mode = getattr(policy, "_mode", mode) if policy else mode
            ledger = getattr(loop, "stats_ledger", None)
            tok = ""
            if ledger is not None:
                tok = f" {ledger.summary()['total_tokens']} tok"
            plan_txt = " [PLAN]" if plan.is_active else ""
            return HTML(f"<b>{cur_mode}</b>{plan_txt} | {model}{tok}")

        completer = FuzzyCompleter(WordCompleter(_COMMANDS, ignore_case=True))
        ps = PromptSession(
            history=InMemoryHistory(),
            completer=completer,
            bottom_toolbar=_toolbar,   # 底部常驻状态栏（mode/token/plan）
        )
    session = None  # 跨轮复用：多轮对话保持记忆
    plan = PlanState(system_prompt)   # plan 状态机（入口层控制）

    def _apply_prompt(prompt: str) -> None:
        """更新 session 的 system 消息为当前 prompt（loop.run 复用 session 时不会自动改）。"""
        if session and session.history and isinstance(session.history[0], SystemMessage):
            session.history[0] = SystemMessage(content=prompt)

    def _set_policy(mode: str, plan_file: str | None) -> None:
        policy = getattr(loop, "_policy", None)
        if policy is not None:
            policy.set_mode(mode)
            policy.set_plan_file(plan_file)

    def _print_plan_guide() -> None:
        if plan.path:
            exists = Path(plan.path).exists()
            title = "📋 Plan written" if exists else "📋 Plan mode（文件尚未写入）"
            _console.print(f"\n[bold cyan]{title}: {plan.path}[/bold cyan]")
            if exists:
                try:
                    _console.print(Text(Path(plan.path).read_text()))   # 完整计划，供内联审阅
                except OSError:
                    pass
            _console.print("[dim]  /execute 执行 | /revise <反馈> 修改 | 编辑上面的文件 | /cancel 取消[/dim]")

    # resume：从磁盘恢复历史（--resume 无 id → 最近一个会话）
    if resume:
        if not session_id:
            sessions = list_sessions(str(Path.cwd()))
            if sessions:
                session_id = sessions[0]["id"]
            else:
                _console.print("[dim]no saved sessions, starting fresh.[/dim]")
        data = load_session_data(session_id, str(Path.cwd())) if session_id else None
        if data is not None and data.ok:
            session = SessionManager("", session_id=session_id, meta=data.meta)
            session.restore(data.messages)
            if session.history and isinstance(session.history[0], SystemMessage):
                session.history[0] = SystemMessage(content=system_prompt)
            turns = sum(1 for m in data.messages if isinstance(m, UserMessage))
            _console.print(f"[dim]Resumed session '{session_id}' ({turns} 轮)[/dim]")
        elif data is not None:
            _console.print(
                f"[red]session '{session_id}' 无法加载：{_load_failure_reason(data.status)}[/red]"
            )
        elif session_id:
            _console.print(f"[dim]No saved session '{session_id}', starting fresh.[/dim]")

    while True:
        prompt_text = "[PLAN] > " if plan.is_active else "> "
        try:
            if _HAS_PT:
                line = (await ps.prompt_async(prompt_text)).strip()
            else:
                line = input(prompt_text).strip()
        except EOFError:
            # Ctrl+D 不再退出（退出统一用 Ctrl+C / /exit）。
            # 例外：stdin 不是终端（管道 / 重定向）时 EOF 代表输入真的没了，必须结束，
            # 否则会变成空转的死循环。
            if not _stdin_is_tty():
                break
            _console.print("[dim](Ctrl+D 不退出；退出用 Ctrl+C 或 /exit)[/dim]")
            continue
        except KeyboardInterrupt:
            # Ctrl+C：一次即退出会话（对齐 Codex）。
            # 注意：运行中的 Ctrl+C 不是这条路径 —— 那边由 _InterruptWatcher 中断当前 Run。
            print()
            break

        # 空回车 = 什么都没输入 → 重新提示（不能当成退出：实测很容易误触就把会话关了）
        if not line:
            continue
        if line in ("exit", "/exit"):
            break

        # ── plan 命令（需要触发 run 的：/plan /revise /execute）──
        if line == "/plan" or line.startswith("/plan "):
            task = line[5:].strip() or "Explore and write a plan"
            _apply_prompt(plan.enter())
            _set_policy("plan", plan.path)
            _console.print(f"[yellow]📋 Plan mode. Plan file: {plan.path}[/yellow]")
            _console.print("[dim]  （可手动编辑此文件，然后 /execute）[/dim]")
            line = task
        elif line == "/execute":
            if not plan.is_active:
                _console.print("[yellow]⚠ 当前不在 plan 模式。用 /plan 任务 开始。[/yellow]")
                continue
            plan_path = plan.path
            _apply_prompt(plan.execute())
            _set_policy("default", None)
            _console.print(f"[green]▶ 执行计划: {plan_path}[/green]")
            line = "按已批准的计划执行"
        elif line.startswith("/revise"):
            if not plan.is_active:
                _console.print("[yellow]⚠ 当前不在 plan 模式。[/yellow]")
                continue
            feedback = line[7:].strip() or "请修订计划"
            _apply_prompt(plan.revise(feedback))
            _console.print(f"[yellow]↻ 修订计划: {feedback}[/yellow]")
            line = "根据反馈修订计划"
        elif line == "/cancel":
            if not plan.is_active:
                _console.print("[yellow]⚠ 没有活跃的 plan。[/yellow]")
                continue
            _apply_prompt(plan.cancel())
            _set_policy("default", None)
            _console.print("[dim]已取消 plan，回到普通模式。[/dim]")
            continue
        elif line == "/plan-path":
            _console.print(plan.path or "[yellow]no active plan[/yellow]")
            continue
        elif line == "/status":
            _cmd_status(loop, session, plan, session_id)
            continue
        elif line == "/resume" or line.startswith("/resume "):
            picked = _cmd_resume(line, system_prompt)
            if picked is not None:
                session_id, session = picked
            continue

        # ── 其他 / 命令（help/mcp/skill/stats/undo/compact/history/restore/verbose）──
        # 不再要求 session 非空：/help 等命令无需会话，未聊时也能用
        if line.startswith("/"):
            if await handle_repl_command(loop, session, line):
                continue
            # 未知 / 命令（形如 /xxx）本地拒绝，不发给模型（防拼错 /execute → 模型误执行）
            if _looks_like_command(line):
                cmd = line.split()[0]
                _console.print(
                    f"[yellow]未知命令: {cmd}{_suggest_command(line)}（/help 查看全部命令）[/yellow]"
                )
                continue
            # 其他（如 "/tmp 是什么"）照常发给模型

        run = Run(run_id=uuid.uuid4().hex[:12], task=line, cwd=Path.cwd())
        # REPL 每轮用默认预算（--max-turns 只对一次性 CLI 生效）
        # 会话显式创建（带 session_id）：归档命名空间 = 会话 id，跨会话不串档（W4-T1）。
        # 之前的写法依赖 loop 的 session_factory，会话拿不到 session_id。
        if session is None:
            session = SessionManager(system_prompt, session_id=session_id)
        prev_history = list(session.history) if session is not None else None
        task = asyncio.create_task(loop.run(
            run, line, plan.current_prompt, session=session,
            # 每轮沿用启动时解析好的配置（[agent] / [context]）；CLI 开关不作用于 REPL
            run_config=run_config or RunConfig(),

        ))
        watcher = _InterruptWatcher(task, asyncio.get_running_loop()) if sys.stdin.isatty() else None
        try:
            if watcher is not None:
                watcher.start()
            await task
        except asyncio.CancelledError:
            # ESC / Ctrl+C：中断当前响应，回退到输入前状态，回到提示符（不退出）
            _console.print("\n[dim]⏹ 已中断（回退到输入前状态）[/dim]")
            if session is not None and prev_history is not None:
                session.replace(prev_history)
                session.meta.pop("last_usage", None)
            continue
        except RunAborted as e:
            # 保护性中止（轮数/ token 预算、运行级超时）：不是错误，回提示符。
            # 历史已由 loop._repair_history 补齐配对 → 下面照常落盘，下一轮可接着聊。
            _console.print(f"[dim]⏹ 本次运行已中止：{e}（历史已保留，可直接接着说下一步）[/dim]")
        except ModelCallError:
            # 模型调用失败（重试耗尽 / 不可重试的配置错）：loop 已把 Run 标成 FAILED、
            # Presenter 也渲染了原因文案，这里只负责"REPL 不退出"。
            # 历史配对已补齐（loop._repair_history）→ 用户可以直接说下一句。
            _console.print("[dim]⚠ 本次请求失败（历史已保留，可直接重试或换个说法）[/dim]")
        finally:
            if watcher is not None:
                watcher.stop()
        session = loop.session  # 下一轮接着用
        save_session(
            session_id, session.history, cwd=str(Path.cwd()), metadata=session.meta
        )
        if show_trace:
            _console.print(f"[dim]trace: {run.run_id}[/dim]")
        # plan 模式 run 结束后固定显示操作指引（不依赖模型输出）
        if plan.is_active:
            _print_plan_guide()
