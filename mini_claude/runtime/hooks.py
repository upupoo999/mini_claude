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
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
            extra = await fn(task)
            if extra:
                extras.append(extra)
        return "\n\n".join(extras) if extras else None

    async def before_model_call(self, messages, tools) -> None:
        for m in self._hooks:
            fn = _hook_method(m.hook, "before_model_call")
            if fn is not None:
                await fn(messages, tools)

    async def after_model_call(self, messages, response) -> None:
        for m in self._hooks:
            fn = _hook_method(m.hook, "after_model_call")
            if fn is not None:
                await fn(messages, response)

    async def on_run_end(self, run: Run, status: RunStatus) -> None:
        for m in self._hooks:
            fn = _hook_method(m.hook, "on_run_end")
            if fn is not None:
                await fn(run, status)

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
            d = await fn(tool, current, ctx)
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
            if fn is not None:
                await fn(tool, args, result, ctx)
