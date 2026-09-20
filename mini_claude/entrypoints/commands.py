"""entrypoints/commands —— 斜杠命令：清单 / 帮助 / 分派 / 各命令实现。

为什么单独一个模块（W6-T4）：这些命令的输入只有"loop + session + 一行文本"，
跟 REPL 的输入循环、plan 状态机都没耦合，塞在主循环里只会互相干扰节奏。
唯一留在 `repl.py` 的是 plan 那几个命令（`/plan` `/execute` `/revise` `/cancel`
`/plan-path`）—— 它们改的是循环内部的 plan 状态并直接 `continue`，搬出来得先把
一堆可变状态打包成 context，那属于行为外改动，T4 不做（见 design §T4 记录）。

新增命令就三步：写 `cmd_xxx` → 挂进 `COMMANDS`（Tab 补全 + /help）→ 在
`handle_repl_command` 里加一行分派。
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path

from rich import box
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from mini_claude.core.messages import SystemMessage, UserMessage
from mini_claude.core.todos import user_turns
from mini_claude.core.todos import last_todos_in, render_panel, summarize
from mini_claude.session.manager import SessionManager
from mini_claude.session.store import list_sessions, load_session_data
from mini_claude.config.run import RunConfig
from mini_claude.transport.presenter import RichPresenter, fmt_tokens
from mini_claude.entrypoints.ui import _console, fmt_ts, load_failure_reason, push_todos

COMMANDS = [
    "/help", "/compact", "/history", "/restore", "/undo", "/stats", "/status",
    "/resume", "/mcp", "/skill", "/todos", "/verbose", "/mode", "/plan",
    "/execute", "/revise", "/cancel", "/plan-path", "/exit", "exit",
]


def print_help() -> None:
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
            ("/todos", "查看当前待办（模型用 todo_write 记的进度）"),
            ("/todos clear", "清空待办面板（只影响显示，不动模型上下文）"),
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


def suggest_command(line: str) -> str:
    """给拼错的 /命令 猜一个最接近的候选；猜不到返回空串。"""
    word = line.split()[0].lstrip("/")
    if Path("/" + word).exists():   # /tmp、/home … 是真实路径，别硬凑一个命令
        return ""
    pool = [c.lstrip("/") for c in COMMANDS]
    matches = difflib.get_close_matches(word, pool, n=1, cutoff=0.6)
    if matches and matches[0] != word:
        return f"（你是不是想输入 /{matches[0]}？）"
    return ""


def looks_like_command(line: str) -> bool:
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


#: 归档的 trigger → 面向用户的来源。三档在归档里要分得开（排查用），
#: 但在屏幕上只需要回答"是用户要的还是系统自己做的"。
_TRIGGER_LABELS = {"manual": "手动", "trigger": "自动", "force": "自动·强制区"}


def _trigger_label(trigger: str | None) -> str:
    return _TRIGGER_LABELS.get(trigger or "", trigger or "?")


def usage_numbers(asm) -> str:
    """`18.2k / 32.8k（56%）` —— assembler 最近一次判定的上下文占用。

    数字来自**判定同源**的那份估算（真实 usage 基线 + 增量，或纯字符估算），
    所以它与"刚才为什么触发压缩"永远一致（两处各算一次是 bug 的温床）。
    """
    snap = asm.usage_snapshot()
    window = fmt_tokens(snap["window"]) if snap["window"] else "?"
    return f"{fmt_tokens(snap['tokens'])} / {window}（{snap['ratio']:.0%}）"


def usage_text(asm) -> str:
    """`/status` 的占用格：数字 + 档位 + 口径；还没判定过就说清"还没有数"。

    口径**必须标明是估算**（需求 §5.5）：这里的数字是字符估算或"真实基线 + 增量"，
    都不是 tokenizer 真值，写成精确值会让人以为能对账。
    """
    snap = asm.usage_snapshot()
    if not snap["judged"]:
        return "[dim]尚未判定（下一轮模型调用后建立）[/dim]"
    level = RunConfig.COMPRESSION_LEVEL_LABELS.get(snap["level"], snap["level"])
    basis = "真实基线 + 增量" if snap["basis"] == "baseline" else "字符估算"
    return f"{usage_numbers(asm)} · {level}档 · {basis}"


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
        # 确保这个会话自己的压缩状态：不在 Run 里手动压缩也走会话状态，
        # 否则会落到 assembler 的默认实例（进程级单例）→ 计的是别的会话的账。
        # 注意这里**不碰** `turn_compress_done` —— 那是 `_maybe_compress`（自动路径）的
        # 每轮门闸，`force_compress` 根本不查它（W6-T8 实测确认，见测试）。
        ensure = getattr(loop, "ensure_session_state", None)
        if ensure is not None:
            ensure(session)
        state = getattr(session, "state", None)
        before = len(asm.archiver.list_archives(asm.namespace))
        await asm.force_compress(session.history, state=state)
        if len(asm.archiver.list_archives(asm.namespace)) == before:
            # 没删到东西就不会归档（W4b）。说清"为什么没压"而不是 nothing to compact：
            # 保留数是保底，没有可丢的内容是正常结果，不是命令失效。
            snap = asm.usage_snapshot()
            used = f" · 当前占用 {usage_numbers(asm)}" if snap["judged"] else ""
            _console.print(
                f"[dim]无需压缩：没有可丢的内容（保留最近 {snap['keep_recent_manual']} 轮 / "
                f"{snap['keep_recent_tool_rounds']} 个工具回合）{used}[/dim]"
            )
        # 真压了：结果行由 ContextCompressed 事件渲染（presenter），这里不重复播报 ——
        # 同一件事有两个来源时，数字迟早会对不上（W6-T8）。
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
                f"  [cyan][{a.get('seq')}][/cyan] {_trigger_label(a.get('trigger'))} | "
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
        # 历史被整体替换 → 待办面板也要跟着回到那个时点（否则显示的是"未来"的状态）
        board = getattr(loop, "todo_board", None)
        if board is not None:
            board.rebuild(last_todos_in(msgs))
        # 历史被整体替换：压缩状态由 revision 机制自动重置（W4-T4），
        # 但落盘的 usage 基线要显式丢掉，否则下次 /resume 会拿旧测量点当基线。
        session.meta.pop("last_usage", None)
        _console.print(f"[green]restored to archive {seq} ({len(msgs)} messages)[/green]")
        return True
    if line == "/todos" or line.startswith("/todos "):
        return cmd_todos(loop, line)
    if line == "/mcp" or line.startswith("/mcp "):
        return cmd_mcp(loop, line)
    if line == "/undo" or line.startswith("/undo "):
        return cmd_undo(loop, line)
    if line == "/stats":
        return cmd_stats(loop)
    if line == "/skill" or line.startswith("/skill "):
        return cmd_skill(loop, line)
    if line == "/help":
        print_help()
        return True
    if line == "/verbose":
        return cmd_verbose(loop)
    if line == "/mode" or line.startswith("/mode "):
        return cmd_mode(loop, line)
    return False


# 权限模式效果说明（/mode 展示用）
_MODE_DESC = {
    "default": "标准：只读工具自动放行；写文件/编辑/命令需确认（无 allow 规则就 ask）",
    "acceptEdits": "自动接受编辑：写文件/编辑自动放行；run_shell 仍按默认确认",
    "bypassPermissions": "绕过权限：所有工具自动放行（显式 deny 规则仍生效）",
    "dontAsk": "不询问：未预批准的（含无 allow 规则）直接拒绝",
    "plan": "规划模式：只读探索 + 只能写 plan 文件（请用 /plan 进入，不放 /mode 切换）",
}


def cmd_mode(loop, line: str) -> bool:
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


def cmd_verbose(loop) -> bool:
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


def cmd_status(loop, session, plan, session_id: str = "?") -> None:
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

    asm = getattr(loop, "_assembler", None)
    context_txt = usage_text(asm) if asm is not None else "[dim]n/a[/dim]"

    _console.print("[bold cyan]Status[/bold cyan]")
    _console.print(f"  mode      {mode}")
    _console.print(f"  plan      {plan_txt}")
    _console.print(f"  session   [cyan]{session_id}[/cyan] ({n_msgs} messages)")
    _console.print(f"  mcp       {mcp_txt}")
    _console.print(f"  skills    {skills_txt}")
    _console.print(f"  tokens    {stats_txt}")
    _console.print(f"  context   {context_txt}")


def cmd_resume(line: str, system_prompt: str):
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
        when = fmt_ts(int(s.get("updated_at") or 0))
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
        reason = "文件不存在" if data is None else load_failure_reason(data.status)
        _console.print(f"[red]session '{sid}' 无法加载：{reason}[/red]")
        return None
    new_session = SessionManager("", session_id=sid, meta=data.meta)
    new_session.restore(data.messages)
    if new_session.history and isinstance(new_session.history[0], SystemMessage):
        new_session.history[0] = SystemMessage(content=system_prompt)
    turns = user_turns(data.messages)
    _console.print(f"[green]✓ 已进入会话 {sid} ({turns} 轮)[/green]")
    return (sid, new_session)


def cmd_todos(loop, line: str) -> bool:
    """ /todos [clear] —— 查看 / 清空待办面板。

    `clear` 只清**显示**：待办的真相在会话历史里（模型自己看到的状态没变），
    所以清完模型也不会"重新规划"——想让它重来就对它说清楚。
    """
    board = getattr(loop, "todo_board", None)
    if board is None:
        _console.print("[yellow]todos not available[/yellow]")
        return True
    if line.split()[1:2] == ["clear"]:
        if board.clear():
            push_todos(loop, ())       # 常驻面板跟着清（否则屏幕上还留着已清空的待办）
            _console.print("[dim]待办面板已清空（模型上下文里的记录不动）[/dim]")
        else:
            _console.print("[dim]没有待办可清[/dim]")
        return True
    todos = board.todos
    if not todos:
        _console.print("[dim]no todos yet[/dim]")
        _console.print("[dim]  任务有 3 步以上时，模型会用 todo_write 记进度[/dim]")
        return True
    _console.print(f"[bold cyan]Todos[/bold cyan]  [dim]{summarize(todos)}[/dim]")
    for row in render_panel(todos, max_lines=None):   # 用户显式要看 → 不截断
        # 用 Text：`[x] / [ ]` 会被 Rich 当 markup 吞掉（实测打印出来只剩空格）
        _console.print(Text(f"  {row}"))
    return True


def cmd_mcp(loop, line: str) -> bool:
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


def cmd_undo(loop, line: str) -> bool:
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
            f"({e.get('tool','?')} {fmt_ts(e.get('ts', 0))})  → {bak}"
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


def cmd_stats(loop) -> bool:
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


def cmd_skill(loop, line: str) -> bool:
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
