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


@dataclass(frozen=True)
class CompressEvent:
    """一次真实压缩（Layer 1/2 或手动 /compact）的事实。

    Layer 0（预警区裁剪副本）不算：canonical 没变，不需要观察者补上下文。
    """
    trigger: str          # trigger / force / manual
    dropped_turns: int    # 被压掉的轮数
    kept_turns: int       # 保留的轮数


class CompressObserver(Protocol):
    """压缩后挂点契约：压缩刚发生时有机会**重新注入**上下文。

    为什么需要：压缩会把旧轮次换成摘要，之前注入进 system 的内容
    （比如 todo 快照）可能已经丢了。观察者在压缩后返回 `ContextItem`，
    装配层把它们存进 `state.pending_injections`，**下一轮**注入一次后清空。

    实现：W6 的 todo 快照；由 `ContextAssembler.add_compress_observer()` 注册。
    规则：串行调用；抛错只告警，不影响 Run（压缩已经提交，不能因观察者回滚）。
    """
    async def after_compress(self, event: CompressEvent) -> list[ContextItem]: ...


@dataclass(frozen=True)
class CompressReport:
    """一次**已提交**压缩的结果（给 UI / 轨迹用，W6-T8）。

    字段刻意只放"用户能理解的事实"：移除了多少条消息 / 几个工具回合、估算释放多少 token、
    有没有调模型生成摘要。不含内部下标集合 —— 状态栏要的是"发生了什么"，不是"删了哪几条"。
    """
    kind: str                 # auto | manual
    removed_messages: int     # 移除的消息条数
    removed_tool_rounds: int  # 其中属于工具回合的部分
    freed_tokens: int         # 估算释放的 token（估算，不是真值）
    summary_used: bool        # 是否真的写了摘要（摘要失败 → 只丢不摘）
    #: 降级说明（W6-T12）：摘要失败 / 归档写不出去时给的**一行可读理由**。
    #: 有 warning 且没删任何东西 = 这次压缩被跳过了。
    warning: str | None = None


class CompressReporter(Protocol):
    """压缩过程的上报端口（W6-T8）：让"压缩"这件事在屏幕上可见。

    两个时机而非一个：
    - `started`：**只在即将调模型生成摘要前**触发 —— 那是唯一会等几秒的步骤，
      用户需要看到"在做事"（需求 §5.5 的硬要求：敲完 `/compact` 屏幕不许静止不动）。
      纯裁剪（L1 / L2(a)）不调模型，只走 `finished`。
    - `finished`：压缩已提交后给结果（数字 + 是否摘要）。

    为什么同步方法：上报只做"发事件/置状态"，实现方不该在这里 await 任何东西
    （`assembler` 会在压缩的关键路径上调它，一旦能 await 就等于把 UI 的延迟塞进压缩）。
    实现：`runtime/loop` 的适配器 → 两个事件；由 `create_agent` 注入。
    规则：抛错只告警（与 `CompressObserver` 同款）—— 观测的 bug 不该毁掉压缩。
    """
    def started(self, kind: str, ratio: float | None) -> None: ...
    def finished(self, report: CompressReport) -> None: ...


class ContextSource(Protocol):
    """上下文来源契约（选取策略）。

    实现：`context/skill_source.SkillSource`（技能列表）、
    `context/memory.MemorySource`（长期记忆）、
    `context/claude_md.ClaudeMdSource`（CLAUDE.md 指令）。
    由 `context/assembler.ContextAssembler.add_source()` 注册，每轮 `collect()` 一次。
    """
    async def collect(self, task: str, history: list[Message]) -> list[ContextItem]: ...


#: 长期记忆写入契约：(content, topic, cwd) -> 写入结果摘要。
#: 由 bootstrap 注入 `context.memory.append_memory`；tools 侧只依赖这个签名，
#: 不 import context —— 否则 tools ↔ context 形成 peer 依赖，两边都无法单独测试（W3-T2）。
MemoryWriter = Callable[[str, str | None, str], str]


class SkillCatalog(Protocol):
    """技能目录契约：给出「注入上下文用的技能列表文本」。

    实现：`tools.builtin.skill.SkillLibrary`（结构化满足，不继承）。
    消费者：`context/skill_source.SkillSource` —— context 侧只依赖本协议，
    具体实现由 bootstrap 注入，避免 context → tools 的反向依赖（W3-T2）。
    """
    def as_context_item_text(self) -> str | None: ...


# ── loop 的协作对象（runtime/loop.py 只按这几个协议调用） ────────────────
# 粒度和上面的「角色能力」协议（ModelProvider / Tool / Hook ...）不同：
# 这里描述的是「主循环要求某个协作对象长什么样」，只包含 loop 真正调用的成员。
# 实现类通过结构化满足（不继承），由 bootstrap 注入；新增/删除方法会被
# tests/test_runtime_contracts.py 的契约断言发现。


class ContextProvider(Protocol):
    """上下文组装契约：给出「这一轮真正发给模型的消息」。

    与 `ContextSource` 的区别：`ContextSource` 是**一个来源**（`collect()` 拿注入项），
    `ContextProvider` 是**组装层**（把历史 + 各来源 + 压缩结果合成最终消息列表）。

    实现：`context/assembler.ContextAssembler`；由 bootstrap 注入。
    """
    async def assemble(
        self,
        history: list[Message],
        task: str = "",
        *,
        state: Any | None = None,      # 会话级压缩状态（由 loop 传入；None → 用内部默认）
        revision: int | None = None,   # 历史版本（整体替换会 +1 → 状态需重置）
    ) -> list[Message]: ...


class SessionView(Protocol):
    """主循环对「会话」的最小要求：读历史 + 追加三种消息。

    只含 loop 真正调用的成员；`replace` / `restore` / `rollback` / `snapshot`
    由 entrypoints 使用，不属于本协议。
    实现：`session/manager.SessionManager`。
    """
    session_id: str            # 会话标识（归档命名空间；W4-T1）
    state: Any | None          # 会话级不透明状态（压缩状态；W4-T4）
    revision: int              # 历史版本：restore / replace / rollback 各 +1
    @property
    def history(self) -> list[Message]: ...
    def add_user(self, content: str) -> None: ...
    def add_assistant(
        self, content: str | None, tool_calls: list[ToolCall] | None = None
    ) -> None: ...
    def add_tool(self, tool_call_id: str, content: str) -> None: ...


# 会话工厂：入参 system_prompt，返回一个空会话。
# loop 不再自己 new SessionManager，具体实现由 bootstrap 以本类型注入。
SessionFactory = Callable[[str], SessionView]


class ToolRunner(Protocol):
    """工具执行契约：loop 只要求「能按名字跑一个工具并给出结果」。

    权限检查与审批**不在**本协议内——它们是 loop 的直接步骤（核心行为，不可关闭）。
    实现：`tools/executor.ToolExecutor`（构造参数如 checkpoints 不进入协议）。
    """
    async def execute(self, name: str, args: dict, ctx: ToolContext) -> ToolResult: ...


class ToolCatalog(Protocol):
    """工具查询契约：按名字取工具 / 按名单过滤 / 能否并发。

    只定义 loop 用到的方法；注册（`register`）与元数据遍历（`iter_tools` /
    `capabilities`）属于 bootstrap / entrypoints，不在本协议里。
    实现：`tools/registry.ToolRegistry`。
    """
    def get(self, name: str) -> Tool | None: ...
    def list_enabled(self, names: list[str]) -> list[Tool]: ...
    def is_parallel_safe(self, name: str) -> bool: ...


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
