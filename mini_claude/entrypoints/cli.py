"""entrypoints/cli —— 新 harness 的 CLI 入口（旧 QueryEngine 已退役）。"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import asyncio
import sys
import time
import uuid
from pathlib import Path

from rich.console import Console
from rich.text import Text

from mini_claude.bootstrap.agent_factory import attach_mcp_tools, create_agent
from mini_claude.execution import BwrapExecEnv
from mini_claude.bootstrap.settings import load_permission_rules
from mini_claude.bootstrap.system_prompt import (
    build_system_prompt,
    planning_sections,
    plan_mode_section,
)
from mini_claude.entrypoints.plan import generate_plan_path
from mini_claude.entrypoints.ui import _console   # 与 REPL 共用一个 Console（见下方 Screen）
from mini_claude.observability.recorder import JsonlRecorder
from mini_claude.observability.stats import StatsHook, StatsLedger
from mini_claude.core.events import EVENT_SCHEMA_VERSION, LEGACY_SCHEMA_VERSION
from mini_claude.observability.tracing import (
    TrajectoryVersionError,
    render_trajectory_from_file,
)
from mini_claude.session.store import list_sessions
from mini_claude.runtime.hooks import ProtectDotenvHook, RunSummaryHook
from mini_claude.config.agent import AgentConfig
from mini_claude.config.loader import ConfigError, load_app_config, migration_hint
from mini_claude.config.migrate import migrate_legacy_root
from mini_claude.runtime.loop import RunAborted
from mini_claude.config.paths import StoragePaths, write_private
from mini_claude.config.run import RunConfig
from mini_claude.config.specs import AppConfig, render_config_template
from mini_claude.core.run import Run
from mini_claude.transport.approval import AutoApproveHandler, CLIApprovalHandler
from mini_claude.tools.mcp import discover_mcp_config, load_mcp_config
from mini_claude.transport.presenter import MultiSink, RichPresenter
from mini_claude.transport.screen import Screen

from .repl import run_repl

DEFAULT_TOOLS = ["read_file", "write_file", "edit_file", "run_shell", "grep_search", "list_files", "write_memory", "read_skill", "todo_write"]

HELP = """\
Usage: mini-claude [options] [prompt]

Options:
  --yolo, -y            Bypass permission prompts (deny rules still apply)
  --plan                Plan mode: read-only, write a plan file
  --accept-edits        Auto-approve file edits
  --dont-ask            Auto-deny confirmations (CI)
  --resume [ID]         Resume a REPL session (default id: "repl")
  --max-turns N         Max agentic turns (default: [agent].max_turns, 50)
  --timeout SECONDS     Wall-clock limit for one run (0 = unlimited, default: 1800)
                        (--max-turns / --timeout 只作用于一次性任务；REPL 用配置文件的值)
  --record              Write run traces (runs/ JSONL + index) — benchmark/eval use
  --trace [RUN_ID]      Render a recorded run; omit RUN_ID to list recent runs
  --sandbox bwrap       Hard sandbox run_shell via bubblewrap (falls back with warning)
  config [--edit]       Print the config file path; --edit opens it in $EDITOR
  -h, --help            Show this help

Examples:
  mini-claude "fix the bug"
  mini-claude --yolo "run tests and fix failures"

Settings come from ~/.mini_claude/config.toml — model / [agent] / [context]
(see `mini-claude config`); 一次性任务的 CLI 参数覆盖配置文件，配置文件覆盖程序默认值。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mini-claude", add_help=False)
    parser.add_argument("prompt", nargs="*", help="One-shot prompt (omit to start REPL)")
    parser.add_argument("--yolo", "-y", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Plan mode: read-only")
    parser.add_argument("--accept-edits", action="store_true")
    parser.add_argument("--dont-ask", action="store_true")
    parser.add_argument("--resume", nargs="?", const="", default=None,
                        help="Resume a REPL session; optional id, or most recent if empty")
    parser.add_argument("--max-turns", type=int, default=None,
                        help="Max agentic turns (default: [agent].max_turns, 50)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Wall-clock limit for one run in seconds (0 = unlimited; default: 1800)")
    parser.add_argument("--record", action="store_true", help="record run traces")
    parser.add_argument(
        "--trace", nargs="?", const="", default=None,
        help="render recorded run; no RUN_ID = list recent runs",
    )
    parser.add_argument("--sandbox", choices=["bwrap"], default=None, help="hard sandbox for run_shell")
    parser.add_argument("--edit", action="store_true",
                        help="with `config`: create the template if missing and open $EDITOR")


    parser.add_argument("--help", "-h", action="store_true")
    return parser.parse_args()


#: `mini-claude config` 的用法（错了就照这个提示）
CONFIG_USAGE = "用法：mini-claude config [--edit]"


def run_config_command(
    *,
    edit: bool = False,
    paths: StoragePaths | None = None,
    console=None,
    editor: str | None = None,
) -> int:
    """`mini-claude config [--edit]`：配置的访问入口（结清 B12）。

    - 不带 `--edit`：打印配置文件路径；文件还不存在时连模板一起打印
    - 带 `--edit`：文件不存在就先按模板创建（0600），再用 `$EDITOR` 打开
    - 没设 `$EDITOR`（或编辑器起不来）→ 打印路径 + 提示，**退出码 0**：这不是错误

    返回退出码；不抛异常（配置缺失本身正是这个命令要解决的问题）。
    """
    out = console or Console()
    path = (paths or StoragePaths()).config_file()

    if not edit:
        out.print(f"配置文件：{path}")
        if not path.is_file():
            out.print(
                "[dim]尚未创建。下面是带注释的模板：[/dim]\n"
                + render_config_template()
                + "\n[dim]`mini-claude config --edit` 可创建并直接打开。[/dim]"
            )
        return 0

    if not path.is_file():
        try:
            write_private(path, render_config_template())
        except OSError as e:
            out.print(f"[red]无法创建配置文件 {path}：{e}[/red]")
            return 1
        out.print(f"[dim]已按模板创建：{path}[/dim]")

    command = editor if editor is not None else os.environ.get("EDITOR", "")
    try:
        parts = shlex.split(command) if command else []
    except ValueError:      # 引号不配对之类的编辑器命令
        parts = []
    if not parts:
        out.print(
            f"[yellow]未设置 $EDITOR[/yellow]，请自行打开：\n  {path}\n"
            "[dim]（例如 `nano ~/.mini_claude/config.toml`；改完重启 mini-claude 生效）[/dim]"
        )
        return 0
    try:
        code = subprocess.call(parts + [str(path)])
    except OSError as e:
        out.print(f"[yellow]无法启动编辑器 {command!r}：{e}[/yellow]\n配置文件：{path}")
        return 0
    if code != 0:
        out.print(f"[yellow]编辑器退出码 {code}[/yellow]（配置文件：{path}）")
    else:
        out.print(f"[dim]配置文件：{path}（改完重启 mini-claude 生效）[/dim]")
    return 0


def resolve_permission_mode(args: argparse.Namespace, app: AppConfig | None = None) -> str:
    """权限模式：CLI 开关 > 配置文件 `[agent].permission_mode` > default。"""
    if args.plan:
        return "plan"
    if args.yolo:
        return "bypassPermissions"
    if args.accept_edits:
        return "acceptEdits"
    if args.dont_ask:
        return "dontAsk"
    if app is not None:
        return app.agent.permission_mode
    return "default"


def build_approval(mode: str, screen=None):
    """审批处理器：交互模式把 Screen 传进去（面板与审批共用唯一写入者，见 approval.ask）。"""
    if mode in ("default", "acceptEdits"):
        return CLIApprovalHandler(screen=screen)
    return AutoApproveHandler()


def build_config(
    args: argparse.Namespace, app: AppConfig
) -> tuple[AgentConfig, str | None]:
    """把 `AppConfig` + CLI 开关组装成 `AgentConfig`（CLI 优先于配置）。

    缺省值链条：CLI 开关 > `[agent]` > 程序默认。
    """
    plan_path = None
    # 工具清单先算：提示词里的引导段要跟着它走（有 todo_write 才提待办）。
    tools = list(app.agent.tools or DEFAULT_TOOLS)
    # `[agent] system_prompt` 配置了就用配置的（用户接管提示词，我们不再拼接）。
    system_prompt = app.agent.system_prompt or build_system_prompt(
        extra_sections=planning_sections(tools)
    )
    if args.plan:
        plan_path = generate_plan_path()
        system_prompt = system_prompt + plan_mode_section(plan_path)
    return (
        AgentConfig(
            model=app.model,
            system_prompt=system_prompt,
            tools=tools,
            permission_mode=resolve_permission_mode(args, app),
        ),
        plan_path,
    )


#: `[context]` 字段名 → `RunConfig` 字段名（配置文件的叫法更短）
CONTEXT_TO_RUN_CONFIG = {
    "window": "max_context_window",
    "threshold": "compress_threshold",
    "force_threshold": "compress_force_threshold",
    "warn_ratio": "compress_warn_ratio",
    "turns": "compress_turns",
    "force_turns": "compress_force_turns",
    "keep_recent": "keep_recent_turns",
    "keep_recent_manual": "keep_recent_manual",
    "keep_recent_force": "keep_recent_force",
    "keep_recent_tool_results": "keep_recent_tool_results",
    "keep_recent_tool_rounds": "keep_recent_tool_rounds",
    "cooldown": "compress_cooldown",
}

#: `[retry]` 字段名 → `RunConfig` 字段名
RETRY_TO_RUN_CONFIG = {
    "attempts": "retry_attempts",
    "max_elapsed_s": "retry_max_elapsed_s",
}


def run_config_from_specs(app: AppConfig) -> RunConfig:
    """只按配置文件组装 `RunConfig`（REPL 每轮用它）。

    REPL 里不套用 `--max-turns` / `--timeout`（命令行开关只作用于一次性任务，
    否则"启动 REPL 时顺手带的参数"会静默约束整个会话）。
    """
    kwargs = {
        run_field: getattr(app.context, spec_field)
        for spec_field, run_field in CONTEXT_TO_RUN_CONFIG.items()
    }
    kwargs.update({
        run_field: getattr(app.retry, spec_field)
        for spec_field, run_field in RETRY_TO_RUN_CONFIG.items()
    })
    kwargs["max_turns"] = app.agent.max_turns
    kwargs["timeout_s"] = app.agent.timeout_s
    return RunConfig(**kwargs)


def resolve_run_config(args: argparse.Namespace, app: AppConfig) -> RunConfig:
    """一次性任务的 RunConfig：配置文件的值 + 显式 CLI 参数覆盖。

    `--max-turns` / `--timeout` 只在显式给出时覆盖：
    - 不传        → 用 `[agent]` 的值
    - --timeout 0 → 不限（None）
    - --timeout N → N 秒
    """
    cfg = run_config_from_specs(app)
    if args.max_turns is not None:
        cfg.max_turns = args.max_turns
    timeout = getattr(args, "timeout", None)
    if timeout is not None:
        cfg.timeout_s = None if timeout <= 0 else float(timeout)
    return cfg


def resolve_resume(args) -> tuple[str, bool]:
    """--resume 解析：返回 (session_id, resume_flag)。

    - 无 --resume        → (f"s-<时间戳>", False)  每次启动唯一会话 id（互不覆盖）
    - --resume           → ("", True)             恢复最近一个会话
    - --resume mytask    → ("mytask", True)       恢复并续存到指定 id
    """
    if args.resume is None:
        return (f"s-{time.strftime('%m%d-%H%M%S')}", False)
    return (args.resume, True)


def run_cli() -> None:
    args = parse_args()
    if args.help:
        print(HELP)
        return

    # `config` 是子命令：argparse 会把它当成一次性任务的 prompt，这里短路（B12）。
    # 放在迁移/加载配置之前 —— 配置坏的场景下，用户最需要的正是这个命令。
    if args.prompt[:1] == ["config"]:
        if len(args.prompt) > 1:
            Console().print(f"[yellow]{CONFIG_USAGE}[/yellow]")
            sys.exit(2)
        sys.exit(run_config_command(edit=args.edit))
    if args.edit:
        Console().print(f"[yellow]--edit 只能配合 config 使用。{CONFIG_USAGE}[/yellow]")
        sys.exit(2)

    # 旧全局目录 ~/.mini-claude → ~/.mini_claude：逐项补缺复制（幂等，不删原目录）
    try:
        migrated = migrate_legacy_root()
    except OSError as e:   # 迁移是尽力而为，失败不该挡住启动
        Console().print(f"[yellow]旧目录迁移跳过：{e}[/yellow]")
        migrated = []
    if migrated:
        Console().print(
            f"[dim]已从 ~/.mini-claude 迁移：{', '.join(migrated)}（原目录保留）[/dim]"
        )

    hint = migration_hint()
    if hint:
        Console().print(f"[yellow]{hint}[/yellow]")

    # --trace：只读渲染已记录轨迹，不跑 agent、不连 MCP
    if args.trace is not None:
        rec = JsonlRecorder()
        if not args.trace:
            # --trace 无 id → 列出最近 10 条供选择
            rows = rec.list_recent(10)
            if not rows:
                Console().print("[yellow]还没有轨迹（先 --record 跑一次）[/yellow]")
                sys.exit(1)
            Console().print("[bold cyan]最近轨迹 (--trace <run_id>)[/bold cyan]")
            for r in reversed(rows):
                # 版本比本机新 → 标出来（不然点进去才发现读不了，白跑一趟）
                v = r.get("v", LEGACY_SCHEMA_VERSION)
                newer = "  [yellow](需要更新的 CLI)[/yellow]" if v > EVENT_SCHEMA_VERSION else ""
                Console().print(
                    f"  [cyan]{r.get('run_id')}[/cyan]  {r.get('file','?')}  "
                    f"[dim]{str(r.get('task',''))[:50]}[/dim]{newer}"
                )
            return
        path = rec.path_for(args.trace)
        if not path.is_file():
            Console().print(f"[red]trace {args.trace} not found (先 --record 跑一次，或 --trace 看列表)[/red]")
            sys.exit(1)
        try:
            # Text：轨迹里的 `[run]` / `[traj]` 是报告自己的标记，不是 Rich 的样式标签
            # （当标记交给 Rich 解析的话会被当成未知样式吞掉）
            Console().print(Text(render_trajectory_from_file(path)))
        except TrajectoryVersionError as e:
            Console().print(f"[red]{e}[/red]")
            sys.exit(1)
        return

    try:
        app = load_app_config()
        config, plan_path = build_config(args, app)
    except ConfigError as e:
        # 配置问题是最常见的启动失败：给一句人话，不要甩堆栈（W6-T12）
        Console().print(f"[red]{e.summary}[/red]")
        Console().print(
            "[dim]本次启动已退出（不会用默认值继续跑）。"
            "运行 `mini-claude config` 查看完整模板与修复指引。[/dim]"
        )
        sys.exit(1)
    repl_run_config = run_config_from_specs(app)   # REPL 每轮用（CLI 开关不参与）
    # 终端的**唯一**写入者：Presenter 的 Live 与 REPL 的 print 必须走同一个 Console
    # （W6-T7）。两个 Console 各自持一份 Live 引用的话，一边打印就绕过了另一边的重绘钩子，
    # 屏幕上出现残缺的 Live 区域 —— T2 离线实测记录里记过这个坑。
    screen = Screen(console=_console)
    presenter = RichPresenter(streaming=True, screen=screen)
    # MCP：自动发现 .mini_claude/mcp.json（可选能力，缺失不影响启动）
    mcp_servers = []
    try:
        mcp_cfg = discover_mcp_config(Path.cwd())
        if mcp_cfg:
            mcp_servers = load_mcp_config(mcp_cfg)
            if mcp_servers:
                Console().print(
                    f"[dim]MCP servers: {', '.join(s.name for s in mcp_servers)}[/dim]"
                )
    except Exception as e:
        Console().print(f"[yellow]MCP config ignored: {e}[/yellow]")

    # --sandbox bwrap：L2 硬沙盒（只读根 + 工作区可写 + 断网）
    bash_env = None
    if args.sandbox == "bwrap":
        if BwrapExecEnv.available():
            bash_env = BwrapExecEnv(workspace=Path.cwd())
            Console().print("[dim]run_shell 已启用 bwrap 沙盒（只读根 + 工作区可写 + 断网）[/dim]")
        else:
            Console().print("[yellow]bwrap 未安装，回退本地执行（sudo apt install bubblewrap）[/yellow]")

    stats_ledger = StatsLedger()  # 每次启动新 ledger → 重启刷新 token 统计
    hooks = [
        ProtectDotenvHook(),
        StatsHook(stats_ledger, model=config.model.name),
        # 收尾汇总行（W6-T10）：hook 不 import UI，输出走注入的 notify；
        # 走 screen 的 console 是为了和 `■ completed` 落在同一条通道上（顺序不会被 Live 打乱）。
        RunSummaryHook(
            stats_ledger,
            notify=lambda line: screen.print(f"[dim]  {line}[/dim]"),
        ),
    ]
    # --record：事件同时喂 Presenter + JsonlRecorder（benchmark/eval 用，默认关）
    event_sink = presenter
    if args.record:
        recorder = JsonlRecorder(launch_id=stats_ledger.launch_id)
        event_sink = MultiSink(presenter, recorder)
    loop = create_agent(
        config=config,
        run_config=repl_run_config,
        approval=build_approval(config.permission_mode, screen=screen),
        presenter=event_sink,
        delta_sink=presenter.render_delta,
        rules=load_permission_rules(),
        hooks=hooks,
        plan_file=plan_path,
        mcp_servers=mcp_servers,
        bash_env=bash_env,
    )
    loop.stats_ledger = stats_ledger
    loop.screen = screen      # 待办状态栏的出口（/resume、/todos clear 要用）

    async def _main() -> None:
        # MCP：连接服务器并注册远端工具（失败只警告，不影响 agent 运行）
        if getattr(loop, "mcp_manager", None) is not None:
            await attach_mcp_tools(loop)
        try:
            if args.prompt:
                task = " ".join(args.prompt)
                run = Run(run_id=uuid.uuid4().hex[:12], task=task, cwd=Path.cwd())
                # --max-turns 只对一次性 CLI 生效（REPL 每轮用默认预算）
                await loop.run(
                    run, task, config.system_prompt,
                    run_config=resolve_run_config(args, app),
                )
                if args.record:
                    Console().print(f"[dim]trace: {run.run_id}[/dim]")
            else:
                session_id, resume_flag = resolve_resume(args)
                await run_repl(
                    loop, config.system_prompt,
                    session_id=session_id, resume=resume_flag,
                    show_trace=args.record, run_config=repl_run_config,
                )
        finally:
            mgr = getattr(loop, "mcp_manager", None)
            if mgr is not None:
                await mgr.close()
            s = stats_ledger.summary()
            if s["calls"]:
                Console().print(
                    f"[dim]本次会话: {s['calls']} 次调用 | "
                    f"in {s['prompt_tokens']} / out {s['completion_tokens']} / "
                    f"total {s['total_tokens']} tokens[/dim]"
                )

    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        Console().print("\n[dim]Bye.[/dim]")
    except RunAborted:
        # 保护性中止（预算/超时）：Presenter 已经打了 "■ aborted — 原因"，
        # 这不是崩溃，别再用 "Error:" 甩一行；退出码 1 让脚本能区分"没跑完"。
        sys.exit(1)
    except Exception as e:
        Console().print(f"\n[red]Error: {e}[/red]")
        sys.exit(1)
