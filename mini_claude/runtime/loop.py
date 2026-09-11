"""runtime/loop —— AgentLoop 主循环。

模型回合 + 工具回合，直到模型不再调用工具。
只依赖 core 协议（ModelProvider / ToolCatalog / ToolRunner / ContextProvider /
SessionFactory / PermissionPolicy / ApprovalHandler / DenialTracker），
具体实现由 bootstrap 注入 —— 本文件不认识任何具体实现类。

设计要点：
- 权限检查是 loop 的直接步骤（核心行为，不可关闭），hooks 是可选扩展
- 每一步 emit 事件（observability/recorder 订阅）
- 防死循环：BudgetGuard（轮数/token）+ DenialTracker（重复拒绝）
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable, Literal

from mini_claude.config.run import RunConfig
from mini_claude.core.events import (
    Event,
    ModelCallCompleted,
    ModelCallStarted,
    RunCompleted,
    RunStarted,
    ToolCallCompleted,
    ToolCallStarted,
)
from mini_claude.core.messages import ToolCall
from mini_claude.core.protocols import (
    Delta,
    ApprovalHandler,
    ContextProvider,
    DenialTracker,
    ModelProvider,
    ModelResponse,
    PermissionPolicy,
    SessionFactory,
    SessionView,
    Tool,
    ToolCatalog,
    ToolContext,
    ToolResult,
    ToolRunner,
)
from mini_claude.core.run import Run, RunStatus
from .budget import BudgetGuard
from .hooks import HookDispatcher
from .state import MAX_DENIALS, RunState


class AgentLoop:
    def __init__(
        self,
        *,
        model: ModelProvider,
        registry: ToolCatalog,
        executor: ToolRunner,
        policy: PermissionPolicy,
        approval: ApprovalHandler,
        session_factory: SessionFactory,
        tool_names: list[str],
        run_config: RunConfig,
        hooks: HookDispatcher | None = None,
        event_sink: Callable[[Event], None] | None = None,
        delta_sink: Callable[[Delta], None] | None = None,
        assembler: ContextProvider | None = None,
    ):
        self._model = model
        self._registry = registry
        self._executor = executor
        self._policy = policy
        self._approval = approval
        self._session_factory = session_factory
        self._tool_names = tool_names
        # 启用清单在执行层的判定索引（W3-T1）。
        # 展示（发给模型哪些工具）与执行（真的能跑哪个工具）必须同源，
        # 否则清单只是"看起来受限"：模型幻觉调用清单外工具时命令仍会执行。
        self._enabled = frozenset(tool_names)
        self._run_config = run_config
        self._hooks = hooks or HookDispatcher()
        self._assembler = assembler
        self._event_sink = event_sink
        self._delta_sink = delta_sink
        self.session: SessionView | None = None  # 最近一次运行的会话（测试/观察用）

    def add_tool(self, tool: Tool) -> None:
        """运行期注册并启用一个工具（MCP 动态接入的唯一入口）。

        - 注册能力由具体 catalog 提供（`ToolCatalog` 协议本身是只读的）；
          不支持则 TypeError（fail-fast，不静默丢弃）。
        - 注册后同步加入启用清单：否则新工具会被启用判定挡在门外。
        """
        register = getattr(self._registry, "register", None)
        if register is None:
            raise TypeError(
                f"tool catalog {type(self._registry).__name__} "
                "does not support runtime registration"
            )
        register(tool)
        if tool.name not in self._tool_names:
            self._tool_names.append(tool.name)
        self._enabled = frozenset(self._tool_names)

    # ── 事件 ────────────────────────────────────────────────

    def _emit(self, event: Event) -> None:
        if self._event_sink:
            self._event_sink(event)

    # ── 主循环 ──────────────────────────────────────────────

    async def run(
        self,
        run: Run,
        task: str,
        system_prompt: str,
        session: SessionView | None = None,
        run_config: RunConfig | None = None,
    ) -> ModelResponse:
        """运行一个 Run。

        session 复用：REPL 多轮对话传上一轮的 session（消息历史延续）；
        不传则新建（benchmark 每任务独立）。
        """
        if session is None:
            session = self._session_factory(system_prompt)
        # UserPromptSubmit 钩子：允许在用户消息进入模型前注入上下文（如项目规范）
        extra = await self._hooks.on_user_prompt(task)
        if extra:
            task = f"{task}\n\n{extra}"
        session.add_user(task)
        self.session = session

        state = RunState(run)
        state.mark_running()
        budget = BudgetGuard(run_config or self._run_config)   # 单次运行可覆盖（REPL 忽略 --max-turns）
        tools = self._registry.list_enabled(self._tool_names)

        self._emit(RunStarted(run_id=run.run_id, task=task, cwd=str(run.cwd)))

        try:
            final = await self._agentic_loop(session, state, budget, run, tools, task)
        except RunAborted as e:
            state.mark_aborted()
            self._emit(RunCompleted(run_id=run.run_id, status=RunStatus.ABORTED, error=str(e)))
            await self._hooks.on_run_end(run, RunStatus.ABORTED)
            raise
        except asyncio.CancelledError:
            state.mark_aborted()
            self._emit(RunCompleted(run_id=run.run_id, status=RunStatus.ABORTED, error="interrupted"))
            await self._hooks.on_run_end(run, RunStatus.ABORTED)
            raise
        except Exception as e:
            state.mark_failed(str(e))
            self._emit(RunCompleted(run_id=run.run_id, status=RunStatus.FAILED, error=str(e)))
            await self._hooks.on_run_end(run, RunStatus.FAILED)
            raise

        state.mark_completed()
        self._emit(RunCompleted(run_id=run.run_id, status=RunStatus.COMPLETED))
        await self._hooks.on_run_end(run, RunStatus.COMPLETED)
        return final

    async def _agentic_loop(
        self,
        session: SessionView,
        state: RunState,
        budget: BudgetGuard,
        run: Run,
        tools: list,
        task: str,
    ) -> ModelResponse:
        while True:
            # ── 模型回合 ──
            # 上下文组装：注入（ContextSource）+ 超限压缩安全阀（非破坏性）
            send_messages = (
                await self._assembler.assemble(session.history, task)
                if self._assembler is not None
                else session.history
            )
            await self._hooks.before_model_call(send_messages, tools)
            self._emit(ModelCallStarted(run_id=run.run_id))
            # L2 真流式：有 delta_sink 走 stream（增量旁路给 UI），否则一次性 complete
            if self._delta_sink is not None:
                resp = await self._model.stream(send_messages, tools, on_delta=self._delta_sink)
            else:
                resp = await self._model.complete(send_messages, tools)
            await self._hooks.after_model_call(session.history, resp)

            prompt_tokens = resp.usage.prompt_tokens if resp.usage else 0
            completion_tokens = resp.usage.completion_tokens if resp.usage else 0
            state.record_tokens(prompt_tokens, completion_tokens)
            budget.record_usage(resp.usage)
            self._emit(ModelCallCompleted(
                run_id=run.run_id,
                content=resp.content,
                tool_calls=resp.tool_calls,
                finish_reason=resp.finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            ))

            session.add_assistant(
                content=resp.content,
                tool_calls=list(resp.tool_calls) if resp.tool_calls else None,
            )

            if not resp.tool_calls:
                return resp

            # ── 工具回合（受控并行，三阶段）──
            budget.record_turn()

            # 阶段1（串行，确定性）：hook + 权限决策 + 审批 → 执行计划
            plans = [await self._prepare_tool_call(state, run, tc) for tc in resp.tool_calls]

            # 阶段2（受控并行）：concurrency_safe 工具 asyncio.gather，其余串行
            results: list[ToolResult | None] = [None] * len(plans)

            async def _run(i: int) -> ToolResult:
                return await self._execute_plan(plans[i], run)

            parallel_idx = [
                i for i, p in enumerate(plans)
                if p.action == "execute" and p.parallel_safe
            ]
            if parallel_idx:
                done = await asyncio.gather(*(_run(i) for i in parallel_idx))
                for i, r in zip(parallel_idx, done):
                    results[i] = r
            for i, p in enumerate(plans):
                if results[i] is None:
                    results[i] = await self._execute_plan(p, run)

            # 阶段3（按原始顺序回填，保证消息稳定）+ 死循环检查
            for p, result in zip(plans, results):
                session.add_tool(tool_call_id=p.tc.id, content=result.output)
                if state.denial_reached_limit(p.tc.name, p.tc.arguments):
                    raise RunAborted(
                        f"repeated denials on {p.tc.name} ({MAX_DENIALS} times)"
                    )

            reason = budget.exceeded()
            if reason:
                raise RunAborted(reason)

    async def _prepare_tool_call(
        self,
        state: DenialTracker,
        run: Run,
        tc: ToolCall,
    ) -> _ToolCallPlan:
        """阶段1（串行）：hook + 权限决策 + 审批 → 执行计划。

        决策阶段保持串行：hook 改写管道、权限审批、approval 交互都是确定性的。
        """
        # 启用清单判定：必须早于 hook 与权限（未启用的工具不该进审批流程）。
        # 这是「清单之外不可执行」的唯一判定点 —— 展示过滤不构成约束。
        if tc.name not in self._enabled:
            available = ", ".join(self._tool_names) or "(none)"
            return _ToolCallPlan(
                tc, None, dict(tc.arguments), action="error",
                reason=f"Tool not enabled: {tc.name} (available: {available})",
            )

        tool = self._registry.get(tc.name)
        ctx = ToolContext(cwd=str(run.cwd))
        # ToolCallStarted 不发在这里：权限审批前发会导致 spinner 与审批弹窗抢行。
        # 挪到 _execute_plan（权限通过、真正执行时才发）。

        if tool is None:
            return _ToolCallPlan(tc, None, {}, action="error", reason=f"Unknown tool: {tc.name}")

        # PreToolUse 钩子：可硬拦截（deny）或改写参数（updated_args）。
        # 注意：hook 的 allow 不跳过权限策略——策略在「改写后」的参数上继续评估。
        args = dict(tc.arguments)
        hook_decision = await self._hooks.before_tool_call(tool, args, ctx)
        if hook_decision and hook_decision.updated_args is not None:
            args = hook_decision.updated_args
        if hook_decision and hook_decision.action == "deny":
            return _ToolCallPlan(
                tc, tool, args, action="denied",
                reason=hook_decision.reason or tool.name, denied_by="hook",
            )

        # 权限：核心直接步骤（fail-closed，不可关闭）
        decision = self._policy.check(tool, args, cwd=str(run.cwd))
        if decision.action == "deny":
            state.record_denial(tc.name, args)
            return _ToolCallPlan(
                tc, tool, args, action="denied",
                reason=decision.reason, denied_by="policy",
            )
        if decision.action == "ask":
            if not await self._approval.ask(decision, tool, args):
                note = getattr(self._approval, "last_note", "") or ""
                reason = "User denied this action."
                if note:
                    reason += f"\nUser note: {note}"
                state.record_denial(tc.name, args)
                return _ToolCallPlan(
                    tc, tool, args, action="denied",
                    reason=reason, denied_by="user",
                )
        return _ToolCallPlan(
            tc, tool, args, action="execute",
            parallel_safe=self._registry.is_parallel_safe(tc.name),
        )

    async def _execute_plan(self, plan: _ToolCallPlan, run: Run) -> ToolResult:
        """阶段2（执行，可并行）：纯执行或构造拒绝/错误结果 + 事件。

        不涉及 hook/权限/审批（已在阶段1决定），可安全并发调用。
        """
        if plan.action == "error":
            result = ToolResult(ok=False, is_error=True, output=plan.reason or "Unknown tool")
        elif plan.action == "denied":
            if plan.denied_by == "hook":
                output = f"Action denied by hook: {plan.reason}"
            elif plan.denied_by == "user":
                output = plan.reason or "User denied this action."   # 含用户补充说明
            else:
                output = f"Action denied: {plan.reason}"
            result = ToolResult(ok=False, is_error=True, output=output)
        else:
            ctx = ToolContext(cwd=str(run.cwd))
            # 权限已通过：真正执行前才发 ToolCallStarted（spinner 只在执行时转）
            self._emit(ToolCallStarted(
                run_id=run.run_id, call_id=plan.tc.id,
                name=plan.tc.name, args=plan.args,
            ))
            result = await self._executor.execute(plan.tc.name, plan.args, ctx)
            await self._hooks.after_tool_call(plan.tool, plan.tc.arguments, result, ctx)

        self._emit(ToolCallCompleted(
            run_id=run.run_id, call_id=plan.tc.id, name=plan.tc.name,
            ok=result.ok, result=result.output,
        ))
        return result


@dataclass
class _ToolCallPlan:
    """一个工具调用的执行计划（阶段1 的产出）。

    action: execute（可执行）/ denied（hook/policy/user 拒绝）/ error（未知工具）
    决策阶段串行完成（确定性），执行阶段才并行。
    """
    tc: ToolCall
    tool: Tool | None
    args: dict
    action: Literal["execute", "denied", "error"]
    reason: str | None = None
    denied_by: str | None = None   # hook / policy / user
    parallel_safe: bool = False


class RunAborted(Exception):
    """因预算/重复拒绝等原因提前终止（保护性中止，不是错误）。"""
