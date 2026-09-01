"""runtime/subagent —— 子 agent（只读探索，上下文隔离）。

机制：复用 AgentLoop 作为子 Run —— 独立 session + 只读工具集 + 独立预算。
主 agent 通过 delegate_task 委托；子 agent 结果以文本回传（视为不可信工具结果）。

只读约束用「权限规则」实现（不是新工具）：
    dontAsk 模式 + run_shell 读命令前缀 allow 规则；read 类工具 read_only 自动放行，
    其余（write/edit/危险 shell）一律 deny。
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Awaitable, Callable

from mini_claude.config.run import RunConfig
from mini_claude.core.events import Event, ModelCallCompleted
from mini_claude.core.protocols import ModelProvider
from mini_claude.observability.stats import StatsHook, StatsLedger
from mini_claude.runtime.hooks import HookDispatcher
from mini_claude.core.run import Run
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, PermissionRule
from mini_claude.tools.registry import ToolRegistry
from mini_claude.transport.approval import AutoApproveHandler

SUBAGENT_MAX_TURNS = 15   # 探索型子 agent 预算（5 太紧，容易超轮次失败）
SUBAGENT_TOOLS = ["read_file", "grep_search", "list_files", "read_skill", "run_shell"]
# run_shell 只放行这些只读命令前缀（allow 规则），其余 deny
READONLY_SHELL_PREFIXES = [
    "ls", "cat", "head", "tail", "find", "grep", "pwd", "echo", "which", "wc",
]

SUBAGENT_SYSTEM_PROMPT = """\
You are a focused read-only exploration subagent.
Your job: investigate the task and return a concise report.
Rules:
- You may only read files / search / list / run read-only commands (ls, cat, head, find, grep, pwd).
- You CANNOT edit files, run mutating commands, or install anything.
- Be efficient: request several independent reads in one turn (they run in parallel);
  do not re-read files; stop once you have enough to report.
- Do not ask the user; do what you can and report findings.
- End with a short "## Report" section summarizing what you found.
"""

# 委托回调：async (task, cwd, on_progress) -> str
SubAgentRunner = Callable[
    [str, str, Callable[[int, int], None] | None], Awaitable[str]
]


def _read_only_rules() -> list[PermissionRule]:
    rules: list[PermissionRule] = []
    for c in READONLY_SHELL_PREFIXES:
        rules.append(PermissionRule("run_shell", "allow", f"{c} *"))
        rules.append(PermissionRule("run_shell", "allow", c))
    return rules


def _caps(registry: ToolRegistry) -> dict:
    return {name: t.capabilities for name, t in registry._tools.items()}


class _ProgressSink:
    """子 agent 事件 → 进度计数（每完成一轮模型调用回调一次）。"""

    def __init__(
        self,
        total: int,
        on_progress: Callable[[int, int], None] | None,
    ) -> None:
        self._n = 0
        self._total = total
        self._cb = on_progress

    def __call__(self, event: Event) -> None:
        if isinstance(event, ModelCallCompleted):
            self._n += 1
            if self._cb is not None:
                self._cb(self._n, self._total)


async def run_subagent(
    model: ModelProvider,
    task: str,
    cwd: str,
    max_turns: int = SUBAGENT_MAX_TURNS,
    on_progress: Callable[[int, int], None] | None = None,
    ledger: StatsLedger | None = None,
    model_name: str = "?",
) -> str:
    """跑一个只读探索子 agent，返回最终报告文本。

    ledger 传入时，子 agent 的每次模型调用也记账（source=subagent），
    /stats 会显示子 agent 的消耗。
    """
    registry = ToolRegistry()
    register_builtin_tools(registry)
    executor = ToolExecutor(registry)
    policy = DefaultPermissionPolicy(
        mode="dontAsk",
        rules=_read_only_rules(),
        capabilities=_caps(registry),
    )
    session = SessionManager(SUBAGENT_SYSTEM_PROMPT)   # 独立上下文
    run = Run(run_id=f"sub-{uuid.uuid4().hex[:8]}", task=task, cwd=Path(cwd))
    hooks = HookDispatcher()
    if ledger is not None:
        hooks = HookDispatcher([StatsHook(ledger, model_name, source="subagent")])
    loop = AgentLoop(
        model=model,
        registry=registry,
        executor=executor,
        policy=policy,
        approval=AutoApproveHandler(),          # dontAsk 模式下 ask 不会出现
        tool_names=SUBAGENT_TOOLS,
        run_config=RunConfig(max_turns=max_turns),  # 独立预算
        event_sink=_ProgressSink(max_turns, on_progress),
        assembler=None,                          # 纯隔离：只喂 task
        hooks=hooks,
    )
    final = await loop.run(run, task, SUBAGENT_SYSTEM_PROMPT, session=session)
    return final.content or "(no report)"
