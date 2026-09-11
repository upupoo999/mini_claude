"""Protocol 契约 —— 模块之间如何协作。

runtime/ 只依赖这里的接口，不依赖具体实现
（不认识 OpenAI、不认识具体工具、不认识文件存储）。
具体实现由 bootstrap/（composition root）注入。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Protocol, runtime_checkable

from .messages import Message, ToolCall
from .run import Run, RunStatus


@dataclass
class ToolResult:
    ok: bool
    output: str
    is_error: bool = False


@dataclass
class ToolContext:
    """工具执行上下文：由 loop 注入，工具只读不修改。"""
    cwd: str
    permissions: Any | None = None
    runtime: dict[str, Any] | None = None


@dataclass(frozen=True)
class PermissionDecision:
    """权限决策三态。策略只做决策，「怎么问人」交给 ApprovalHandler。"""
    action: Literal["allow", "ask", "deny"]
    reason: str | None = None   # 判别理由，便于日志/显示/评估


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    # 可选细分（provider 返回时有值，否则 0）：
    reasoning_tokens: int = 0   # completion 里的思维链 token
    cached_tokens: int = 0      # prompt 缓存命中（展示用，不计入实际消耗）


@dataclass(frozen=True)
class Delta:
    """流式增量：只暴露 UI 需要的文本增量。

    工具调用分片（arguments JSON 碎片）不进回调——loop 攒完整参数，
    UI 不需要看到 JSON 碎片。on_delta 回调必须同步且快。
    """
    text: str | None = None


@dataclass(frozen=True)
class ModelResponse:
    """ModelProvider.complete() 的返回值。"""
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    usage: Usage | None = None


@runtime_checkable
class Tool(Protocol):
    """工具契约。BuiltinTool / MCPToolAdapter 都是它的实现。"""
    name: str
    description: str
    input_schema: dict[str, Any]

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...


class ModelProvider(Protocol):
    """模型供应商契约。OpenAI 是唯一实现；未来可加 Mock / 本地模型。"""
    async def complete(
        self,
        messages: list[Message],
        tools: list[Tool] | None = None,
    ) -> ModelResponse:
        """一次性返回完整响应（benchmark / 测试 / 无 UI 场景用）。"""

    async def stream(
        self,
        messages: list[Message],
        tools: list[Tool] | None = None,
        on_delta: Callable[[Delta], None] | None = None,
    ) -> ModelResponse:
        """流式：每个 content 增量同步回调 on_delta（必须快），返回完整 ModelResponse。

        delta 是旁路（只给 UI 增量渲染），不进 Event 流（Event 只记"完成"一次）。
        """


class PermissionPolicy(Protocol):
    """权限策略契约（原 9 步决策链迁移到这里）。"""
    def check(
        self,
        tool: Tool,
        args: dict[str, Any],
        mode: str | None = None,
        cwd: str | None = None,
    ) -> PermissionDecision:
        """cwd：任务工作目录（工具实际运行的基准），None 时回退进程 cwd。"""


class Hook(Protocol):
    """生命周期钩子契约 —— 在运行路径的固定位置允许干预行为。

    注意边界：Hook 是「控制点」（可以改行为），Event 是「事后事实」（只记录）。
    对齐 Claude Agent SDK：只挑 4 个关键事件点实现——
      PreToolUse(before_tool_call) / PostToolUse(after_tool_call)
      UserPromptSubmit(on_user_prompt) / Stop(on_run_end)
    具体实现可通过继承 BaseHook（runtime/hooks.py）获得空实现。
    """
    async def on_user_prompt(self, task: str) -> str | None:
        """用户提交提示后、进入模型前（UserPromptSubmit）。

        返回额外上下文（如项目规范），拼接进用户消息；返回 None 不注入。
        """

    async def before_model_call(
        self,
        messages: list[Message],
        tools: list[Tool] | None,
    ) -> None:
        """模型调用前：可用于预算检查、上下文注入、限流。"""

    async def after_model_call(
        self,
        messages: list[Message],
        response: ModelResponse,
    ) -> None:
        """模型调用后：可用于记录用量、判断是否需要停止。"""

    async def before_tool_call(
        self,
        tool: Tool,
        args: dict[str, Any],
        ctx: ToolContext,
    ) -> HookToolDecision | None:
        """工具调用前（PreToolUse）。

        返回 HookToolDecision 可拦截/改写；返回 None 表示不表态，继续正常权限流程。
        注意：allow 不会跳过权限策略（策略仍在改写后的参数上评估），deny 是硬拦截。
        """

    async def after_tool_call(
        self,
        tool: Tool,
        args: dict[str, Any],
        result: ToolResult,
        ctx: ToolContext,
    ) -> None:
        """工具调用后（PostToolUse）：审计日志、结果记录。"""

    async def on_run_end(
        self,
        run: Run,
        status: RunStatus,
    ) -> None:
        """一次运行结束（Stop/SessionEnd）：保存会话、清理资源。"""


class ApprovalHandler(Protocol):
    """如何处理 ask 决策（注入实现：CLI 弹窗 / benchmark 自动放行 / CI 自动拒绝）。"""
    async def ask(
        self,
        decision: PermissionDecision,
        tool: Tool,
        args: dict[str, Any],
    ) -> bool: ...


class DenialTracker(Protocol):
    """重复拒绝计数 + 死循环检测。

    语义：同一个 `(tool_name, args)` 组合被拒绝的累计次数达到上限
    （`runtime/state.MAX_DENIALS`，当前 3 次）即判定为原地打转，循环应中止。

    - 键是「工具名 + 序列化后的参数」，参数不同视为不同调用。
    - 本协议只管「计数与判定」；「何时记录」由 loop 在权限层返回拒绝时调用。
    - 实现：`runtime/state.RunState`（由 loop 持有并注入使用）。
    """
    def record_denial(self, tool_name: str, args: dict[str, Any]) -> int:
        """记录一次拒绝，返回该调用累计被拒次数。"""
    def denial_reached_limit(self, tool_name: str, args: dict[str, Any]) -> bool:
        """该调用累计被拒是否已达上限（达到即应中止本轮）。"""


@dataclass(frozen=True)
class ContextItem:
    """上下文注入项（skill 提示 / 记忆等）。kind 用于区分来源。"""
    kind: str
    text: str


class ContextSource(Protocol):
    """上下文来源契约（选取策略）。

    实现：`context/skill_source.SkillSource`（技能列表）、
    `context/memory.MemorySource`（长期记忆）、
    `context/claude_md.ClaudeMdSource`（CLAUDE.md 指令）。
    由 `context/assembler.ContextAssembler.add_source()` 注册，每轮 `collect()` 一次。
    """
    async def collect(self, task: str, history: list[Message]) -> list[ContextItem]: ...


@dataclass(frozen=True)
class HookToolDecision:
    """PreToolUse 式钩子返回：拦截或放行（可带改写后的参数）。

    - action="deny"  → 硬拦截，不进入权限策略、不问人，reason 给模型看
    - action="allow" + updated_args → 用改写后的参数继续（策略在改写后参数上评估）
    - 返回 None → 不表态，继续走正常权限流程
    """
    action: Literal["allow", "deny"]
    reason: str | None = None
    updated_args: dict[str, Any] | None = None



