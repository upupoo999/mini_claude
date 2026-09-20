"""runtime/hooks —— Hook 调度器（对齐 Claude Agent SDK 的 PreToolUse/PostToolUse 风格）。

接口定义在 core/protocols.py；这里提供：
- BaseHook：空实现基类（子类只覆写需要的钩子）
- HookMatcher：给某个 hook 挂一个 matcher（按工具名过滤，官方同款规则）
- HookDispatcher：按注册顺序调度，支持「决策聚合 + 参数管道」

调度面向 `Hook` 协议（不是 BaseHook）：用 getattr 取控制点方法，取不到就视为空实现，
所以「只实现 after_model_call 的 StatsHook」这种对象也完全合规；若某个对象一个已知
控制点都没有，打一次 warning（多半是接错线了）。

Matcher 匹配规则（照抄官方）：
- 仅含 [A-Za-z0-9_\\- ,|] 的 matcher → 精确字符串集合，| 或 , 分隔
- "*" / 空 / None → 匹配所有事件
- 含其他字符 → 按无锚点正则（如 "^mcp__" 匹配所有 MCP 工具）

权限语义（与官方一致）：
- 多个匹配的 hook 全部执行；任一返回 deny → 硬拦截（最严格生效）
- hook 返回 allow 不跳过权限策略；策略在「改写后的参数」上继续评估

异常语义（W6-T10）：
- **hook 抛异常不中断 Run**。某个 hook 炸了只 warning + 跳过它，其余 hook 照常执行，
  当前步骤照原样继续。扩展点的 bug 不该毁掉用户的任务（之前会一路冒到
  `loop.run()` 的 `except Exception`，整轮变 FAILED）。
- before_tool_call 里抛异常的 hook 既不算 allow 也不算 deny —— 它等于不存在。

内置 hook：
- `ProtectDotenvHook`（before_tool_call）：软保护，禁止写 .env 系列文件
- `RunSummaryHook`（after_tool_call + on_run_end）：Run 结束的一行汇总
更细的语义/时机/参数见 docs/modules.md 的「Hooks 控制点」表。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mini_claude.core.messages import Message
from mini_claude.core.protocols import (
    Hook,
    HookToolDecision,
    ModelResponse,
    Tool,
    ToolContext,
    ToolResult,
)
from mini_claude.core.run import Run, RunStatus

logger = logging.getLogger(__name__)

# 纯字符集合（精确匹配）：字母数字 _ - 空格 , |
_EXACT_CHARS = re.compile(r"^[A-Za-z0-9_\- ,|]*$")

# Hook 协议里的全部控制点方法名（用于容错调度与「接错线」检查）。
_HOOK_METHODS = (
    "on_user_prompt",
    "before_model_call",
    "after_model_call",
    "before_tool_call",
    "after_tool_call",
    "on_run_end",
)


def _hook_method(hook: object, name: str):
    """取 hook 上的某个控制点方法；不存在（或不可调用）→ None（视为空实现）。"""
    fn = getattr(hook, name, None)
    return fn if callable(fn) else None


def _hook_failed(hook: object, name: str, exc: BaseException) -> None:
    """某个 hook 在控制点里抛异常 → warning + 跳过它，不中断 Run（W6-T10）。"""
    logger.warning(
        "hook %s.%s 抛异常，已跳过（不中断 Run）：%s",
        type(hook).__name__, name, exc, exc_info=True,
    )


def _warn_if_not_hook(hook: object) -> None:
    """一个已知控制点都没有 → 多半是接错线，warning 但不中断。"""
    if not any(_hook_method(hook, name) for name in _HOOK_METHODS):
        logger.warning(
            "hook %s 没有任何已知控制点方法（%s），已按空实现处理",
            type(hook).__name__, "/".join(_HOOK_METHODS),
        )


class BaseHook:
    """空实现基类。子类覆写需要的钩子即可。"""

    async def on_user_prompt(self, task: str) -> str | None:
        return None

    async def before_model_call(
        self, messages: list[Message], tools: list[Tool] | None
    ) -> None:
        pass

    async def after_model_call(
        self, messages: list[Message], response: ModelResponse
    ) -> None:
        pass

    async def before_tool_call(
        self, tool: Tool, args: dict[str, Any], ctx: ToolContext
    ) -> HookToolDecision | None:
        return None

    async def after_tool_call(
        self, tool: Tool, args: dict[str, Any], result: ToolResult, ctx: ToolContext
    ) -> None:
        pass

    async def on_run_end(self, run: Run, status: RunStatus) -> None:
        pass


class ProtectDotenvHook(BaseHook):
    """内置软保护：禁止写 .env 系列文件（.env / .env.local / .env.prod 等）。

    - 对齐官方 protect_env_files 示例：比权限 ask 更硬，直接拒绝、不进审批
    - 所有权限模式生效（包括 --yolo），因为 hook 在权限评估之前
    - 定位：软注入。真正的执行沙箱落地后，用沙箱替换掉这个 hook
    """
    async def before_tool_call(
        self, tool: Tool, args: dict[str, Any], ctx: ToolContext
    ) -> HookToolDecision | None:
        path = args.get("file_path") or args.get("path") or ""
        name = Path(path).name
        if tool.name in ("write_file", "edit_file") and name.startswith(".env"):
            return HookToolDecision(action="deny", reason="Cannot modify .env files (secrets)")
        return None


# 「写操作」判定：文件写入类工具。为什么不用 capabilities —— read_only=False 同时命中
# run_shell（非文件写入）和 write_file/edit_file（文件写入），能力元数据区分不了这两类。
_WRITE_TOOLS = ("write_file", "edit_file")


class RunSummaryHook(BaseHook):
    """内置：Run 结束时给一行汇总（工具次数 / 写操作 / 失败 / token / 用时）。

    为什么是两个控制点配成一对：hook 里唯一能拿到的"本轮工具计数"只能由
    `after_tool_call` 自己攒（事件流对它不可见、loop 也不告诉它）；`on_run_end`
    负责出口与清零。单靠任何一个都拼不出这行 —— 这不是为凑数而拆的。

    - 输出走注入的 `notify` 回调（cli 里绑到 console）：hooks 不 import UI
    - token 数：`ledger` 是"任何有 `load()` 的记账对象"（`StatsLedger`），取的是
      上次 `on_run_end` 之后新增的行 —— 这样得到的是**本轮**用量，不是会话累计
    - 只在有用的时候说话：本轮没有任何工具调用就不打印（纯聊天轮不该多一行噪音）
    """

    def __init__(self, ledger: Any = None, *, notify: Callable[[str], None]):
        self._ledger = ledger
        self._notify = notify
        self._calls = 0
        self._failures = 0
        self._written: set[str] = set()
        self._consumed_rows = 0   # 已经被上一行汇总"结账"掉的记账行数

    async def after_tool_call(
        self, tool: Tool, args: dict[str, Any], result: ToolResult, ctx: ToolContext
    ) -> None:
        self._calls += 1
        if not result.ok:
            self._failures += 1
            return
        if tool.name in _WRITE_TOOLS:
            # 按文件去重：同一个文件改三次是"改 1 个文件"（口径与 `■ completed` 那行的观感一致）
            path = args.get("file_path") or args.get("path")
            self._written.add(str(path) if path else f"{tool.name}#{self._calls}")

    async def on_run_end(self, run: Run, status: RunStatus) -> None:
        calls, failures, written = self._calls, self._failures, len(self._written)
        self._calls = self._failures = 0
        self._written = set()
        tokens = self._take_tokens()
        if calls == 0:
            return
        line = self._format(calls, written, failures, tokens, _elapsed(run))
        try:
            self._notify(line)
        except Exception as e:                      # notify 是外部注入的，同样不能炸掉 Run
            logger.warning("RunSummaryHook.notify 失败：%s", e)

    # ── 内部 ───────────────────────────────────────────────

    def _take_tokens(self) -> int:
        """上次 on_run_end 之后新增的记账行 → total_tokens 之和。记账不可用则 0。"""
        if self._ledger is None:
            return 0
        try:
            rows = self._ledger.load()
        except Exception as e:
            logger.warning("RunSummaryHook 读记账失败，本轮 token 数略过：%s", e)
            return 0
        fresh = rows[self._consumed_rows:]
        self._consumed_rows = len(rows)
        return sum(r.get("total_tokens", 0) for r in fresh)

    @staticmethod
    def _format(calls: int, files: int, failures: int, tokens: int, seconds: float) -> str:
        line = f"{calls} 次工具调用"
        details = []
        if files:
            details.append(f"改 {files} 个文件")
        if failures:
            details.append(f"{failures} 次失败")
        if details:
            line += "（" + " / ".join(details) + "）"
        if tokens > 0:
            line += f" · {_fmt_tokens(tokens)} tok"
        if seconds >= 0.05:
            line += f" · {_fmt_duration(seconds)}"
        return line


def _elapsed(run: Run) -> float:
    if run.started_at is None or run.finished_at is None:
        return 0.0
    return max(0.0, run.finished_at - run.started_at)


def _fmt_tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def _fmt_duration(seconds: float) -> str:
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    return f"{s // 60}m{s % 60:02d}s"


@dataclass
class HookMatcher:
    """把一个 hook 与一个 matcher 绑定。matcher=None 匹配所有。"""
    hook: Hook
    matcher: str | None = None


def _matches(matcher: str | None, name: str) -> bool:
    """官方 matcher 规则：精确集合 / 通配 / 正则。"""
    if matcher is None or matcher == "" or matcher == "*":
        return True
    if _EXACT_CHARS.match(matcher):
        parts = [p.strip() for p in re.split(r"[|,]", matcher) if p.strip()]
        return name in parts
    # 无锚点正则
    return re.search(matcher, name) is not None


class HookDispatcher:
    def __init__(self, hooks: list[Hook | HookMatcher] | None = None):
        self._hooks: list[HookMatcher] = []
        for h in hooks or []:
            if isinstance(h, HookMatcher):
                self._hooks.append(h)
            else:
                self._hooks.append(HookMatcher(hook=h))
        for m in self._hooks:
            _warn_if_not_hook(m.hook)

    def add(self, hook: Hook, matcher: str | None = None) -> None:
        _warn_if_not_hook(hook)
        self._hooks.append(HookMatcher(hook=hook, matcher=matcher))

    @property
    def hooks(self) -> list[HookMatcher]:
        return self._hooks

    # ── 事件分发（模型级：全部执行）────────────────────────

    async def on_user_prompt(self, task: str) -> str | None:
        extras = []
        for m in self._hooks:
            fn = _hook_method(m.hook, "on_user_prompt")
            if fn is None:
                continue
            try:
                extra = await fn(task)
            except Exception as e:
                _hook_failed(m.hook, "on_user_prompt", e)
                continue
            if extra:
                extras.append(extra)
        return "\n\n".join(extras) if extras else None

    async def before_model_call(self, messages, tools) -> None:
        for m in self._hooks:
            fn = _hook_method(m.hook, "before_model_call")
            if fn is None:
                continue
            try:
                await fn(messages, tools)
            except Exception as e:
                _hook_failed(m.hook, "before_model_call", e)

    async def after_model_call(self, messages, response) -> None:
        for m in self._hooks:
            fn = _hook_method(m.hook, "after_model_call")
            if fn is None:
                continue
            try:
                await fn(messages, response)
            except Exception as e:
                _hook_failed(m.hook, "after_model_call", e)

    async def on_run_end(self, run: Run, status: RunStatus) -> None:
        for m in self._hooks:
            fn = _hook_method(m.hook, "on_run_end")
            if fn is None:
                continue
            try:
                await fn(run, status)
            except Exception as e:
                _hook_failed(m.hook, "on_run_end", e)

    # ── 工具级：matcher 过滤 + 决策聚合 ─────────────────────

    async def before_tool_call(
        self, tool: Tool, args: dict[str, Any], ctx: ToolContext
    ) -> HookToolDecision | None:
        """PreToolUse：deny 优先；allow + updated_args 形成参数管道（后改的生效）。"""
        current = dict(args)
        modified = False
        for m in self._hooks:
            if not _matches(m.matcher, tool.name):
                continue
            fn = _hook_method(m.hook, "before_tool_call")
            if fn is None:
                continue
            try:
                d = await fn(tool, current, ctx)
            except Exception as e:
                # 抛异常的 hook 既不算 allow 也不算 deny —— 等于它不存在
                _hook_failed(m.hook, "before_tool_call", e)
                continue
            if d is None:
                continue
            if d.action == "deny":
                return d  # 最严格：任一 deny 直接拦截
            if d.updated_args is not None:
                current = d.updated_args
                modified = True
        if modified:
            return HookToolDecision(action="allow", updated_args=current, reason="hook-modified")
        return None

    async def after_tool_call(
        self, tool: Tool, args: dict[str, Any], result: ToolResult, ctx: ToolContext
    ) -> None:
        for m in self._hooks:
            if not _matches(m.matcher, tool.name):
                continue
            fn = _hook_method(m.hook, "after_tool_call")
            if fn is None:
                continue
            try:
                await fn(tool, args, result, ctx)
            except Exception as e:
                _hook_failed(m.hook, "after_tool_call", e)
