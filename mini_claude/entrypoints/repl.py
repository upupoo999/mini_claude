"""entrypoints/repl —— 交互式 REPL 主循环。

用 prompt_toolkit 处理输入（修复裸 input() 退格/方向键/CJK 编辑错乱 + 历史）。
无 prompt_toolkit 时回退 input() + readline（Linux 下也能正常编辑）。

分家（W6-T4）：屏幕长什么样在 `entrypoints/ui.py`，斜杠命令在 `entrypoints/commands.py`；
这里只管"读一行 → 跑一轮 → 循环"。唯一留在本模块的命令是 plan 那几个 —— 它们改的是
循环内部的 plan 状态（`/execute` 之后还要把 task 换成"按已批准的计划执行"再跑一轮），
属于控制流而不是纯命令。
"""
from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

from mini_claude.core.errors import ModelCallError
from mini_claude.core.messages import SystemMessage, UserMessage
from mini_claude.core.todos import user_turns
from mini_claude.config.run import RunConfig
from mini_claude.transport.approval import terminal_interrupt
from mini_claude.core.todos import last_todos_in
from mini_claude.entrypoints.plan import PlanState
from mini_claude.core.run import Run
from mini_claude.runtime.loop import RunAborted
from mini_claude.session.manager import SessionManager
from mini_claude.session.store import list_sessions, load_session_data, save_session
from mini_claude.entrypoints.commands import (
    COMMANDS,
    cmd_resume,
    cmd_status,
    handle_repl_command,
    looks_like_command,
    suggest_command,
)
# 下面三个按**本模块的名字**暴露：既有测试用 `mock.patch.object(repl, "_HAS_PT")` /
# `repl._stdin_is_tty` / `repl._console` 打桩，改名会让打桩静默失效（不是报错）。
# `_console` 与 ui / commands 是同一个 Console 实例，patch 它的 `print` 三边一起静音。
from mini_claude.entrypoints.ui import (
    HAS_PROMPT_TOOLKIT as _HAS_PT,
    _console,
    load_failure_reason,
    make_prompt_session,
    print_plan_guide,
    push_todos,
    render_banner,
    stdin_is_tty as _stdin_is_tty,
)


def sync_todo_board(loop, session) -> None:
    """换会话 / 回滚归档之后，把待办面板对齐到该会话的历史。

    面板是**投影**（真相在历史的 `todo_write` 结果里，见 `core/todos.py`）。
    不重建的话，`/resume` 切到另一个会话时会继续显示上一个会话的待办 ——
    比空着更糟（用户会以为那是当前会话的状态）。

    重建完要**推给屏幕**：这条路径没有 `TodosUpdated` 事件（不是模型写的待办），
    不推的话底部状态栏会一直显示上一个会话的进度。
    """
    board = getattr(loop, "todo_board", None)
    if board is None or session is None:
        return
    board.rebuild(last_todos_in(session.history))
    push_todos(loop, board.todos)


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


def sync_archive_namespace(loop, session) -> None:
    """换会话（`--resume` / `/resume`）后，把 assembler 的归档命名空间对齐到新会话。

    `loop.run` 每轮也会对齐一次，但 `/history` / `/restore` / `/compact` 三个命令
    是在**没有 Run 的时候**读写归档的：`/resume` 之后立刻敲 `/history`，看到的是
    上一个会话的档；敲 `/compact`，新会话的快照会写进别人的目录（W4-T1 那类串档）。
    与 `sync_todo_board` 同一个位置、同一个理由：换会话 → 把会话视图对齐一遍。
    """
    asm = getattr(loop, "_assembler", None)
    set_namespace = getattr(asm, "set_namespace", None)
    sid = getattr(session, "session_id", "")
    if set_namespace is not None and sid:
        set_namespace(sid)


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
    render_banner(model, mode)      # 大 logo + 信息面板（ui 管长什么样）

    session = None  # 跨轮复用：多轮对话保持记忆
    plan = PlanState(system_prompt)   # plan 状态机（入口层控制）
    # 输入法二选一：prompt_toolkit（Tab 补全 + 状态栏）或 input() 回退。
    # `_HAS_PT` 判断在本模块（测试的打桩点），ui 只负责"怎么建"。
    ps = make_prompt_session(
        loop, plan, commands=COMMANDS, default_mode=mode, default_model=model,
    ) if _HAS_PT else None

    def _apply_prompt(prompt: str) -> None:
        """更新 session 的 system 消息为当前 prompt（loop.run 复用 session 时不会自动改）。"""
        if session and session.history and isinstance(session.history[0], SystemMessage):
            session.history[0] = SystemMessage(content=prompt)

    def _set_policy(mode: str, plan_file: str | None) -> None:
        policy = getattr(loop, "_policy", None)
        if policy is not None:
            policy.set_mode(mode)
            policy.set_plan_file(plan_file)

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
            sync_todo_board(loop, session)
            sync_archive_namespace(loop, session)
            turns = user_turns(data.messages)
            _console.print(f"[dim]Resumed session '{session_id}' ({turns} 轮)[/dim]")
        elif data is not None:
            _console.print(
                f"[red]session '{session_id}' 无法加载：{load_failure_reason(data.status)}[/red]"
            )
        elif session_id:
            _console.print(f"[dim]No saved session '{session_id}', starting fresh.[/dim]")

    while True:
        prompt_text = "[PLAN] > " if plan.is_active else "> "
        try:
            if ps is not None:
                line = (await ps.prompt_async(prompt_text)).strip()
            else:
                # 没装 prompt_toolkit（或测试打桩关掉）时退回 input() + readline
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
            cmd_status(loop, session, plan, session_id)
            continue
        elif line == "/resume" or line.startswith("/resume "):
            picked = cmd_resume(line, system_prompt)
            if picked is not None:
                session_id, session = picked
                sync_todo_board(loop, session)
                sync_archive_namespace(loop, session)
            continue

        # ── 其他 / 命令（help/mcp/skill/stats/undo/compact/history/restore/verbose）──
        # 不再要求 session 非空：/help 等命令无需会话，未聊时也能用
        if line.startswith("/"):
            if await handle_repl_command(loop, session, line):
                continue
            # 未知 / 命令（形如 /xxx）本地拒绝，不发给模型（防拼错 /execute → 模型误执行）
            if looks_like_command(line):
                cmd = line.split()[0]
                _console.print(
                    f"[yellow]未知命令: {cmd}{suggest_command(line)}（/help 查看全部命令）[/yellow]"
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
            print_plan_guide(plan)
