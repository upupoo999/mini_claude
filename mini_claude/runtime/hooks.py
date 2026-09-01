"""runtime/hooks —— Hook 调度器（对齐 Claude Agent SDK 的 PreToolUse/PostToolUse 风格）。

接口定义在 core/protocols.py；这里提供：
- BaseHook：空实现基类（子类只覆写需要的钩子）
- HookMatcher：给某个 hook 挂一个 matcher（按工具名过滤，官方同款规则）
- HookDispatcher：按注册顺序调度，支持「决策聚合 + 参数管道」

Matcher 匹配规则（照抄官方）：
- 仅含 [A-Za-z0-9_\\- ,|] 的 matcher → 精确字符串集合，| 或 , 分隔
- "*" / 空 / None → 匹配所有事件
- 含其他字符 → 按无锚点正则（如 "^mcp__" 匹配所有 MCP 工具）

权限语义（与官方一致）：
- 多个匹配的 hook 全部执行；任一返回 deny → 硬拦截（最严格生效）
- hook 返回 allow 不跳过权限策略；策略在「改写后的参数」上继续评估
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mini_claude.core.messages import Message
from mini_claude.core.protocols import (
    HookToolDecision,
    ModelResponse,
    Tool,
    ToolContext,
    ToolResult,
)
from mini_claude.core.run import Run, RunStatus

# 纯字符集合（精确匹配）：字母数字 _ - 空格 , |
_EXACT_CHARS = re.compile(r"^[A-Za-z0-9_\- ,|]*$")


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
    hook: BaseHook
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
    def __init__(self, hooks: list[BaseHook | HookMatcher] | None = None):
        self._hooks: list[HookMatcher] = []
        for h in hooks or []:
            if isinstance(h, HookMatcher):
                self._hooks.append(h)
            else:
                self._hooks.append(HookMatcher(hook=h))

    def add(self, hook: BaseHook, matcher: str | None = None) -> None:
        self._hooks.append(HookMatcher(hook=hook, matcher=matcher))

    @property
    def hooks(self) -> list[HookMatcher]:
        return self._hooks

    # ── 事件分发（模型级：全部执行）────────────────────────

    async def on_user_prompt(self, task: str) -> str | None:
        extras = []
        for m in self._hooks:
            extra = await m.hook.on_user_prompt(task)
            if extra:
                extras.append(extra)
        return "\n\n".join(extras) if extras else None

    async def before_model_call(self, messages, tools) -> None:
        for m in self._hooks:
            await m.hook.before_model_call(messages, tools)

    async def after_model_call(self, messages, response) -> None:
        for m in self._hooks:
            await m.hook.after_model_call(messages, response)

    async def on_run_end(self, run: Run, status: RunStatus) -> None:
        for m in self._hooks:
            await m.hook.on_run_end(run, status)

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
            d = await m.hook.before_tool_call(tool, current, ctx)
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
            await m.hook.after_tool_call(tool, args, result, ctx)
