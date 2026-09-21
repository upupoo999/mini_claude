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
    ContextCompressed,
    ContextCompressStarted,
    Event,
    ModelCallCompleted,
    ModelCallRetried,
    ModelCallStarted,
    RunCompleted,
    RunStarted,
    TodosUpdated,
    ToolCallCompleted,
    ToolCallStarted,
)
from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    UserMessage,
)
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
from mini_claude.core.todos import (
    REMIND_AFTER_ROUNDS,
    TodoBoard,
    render_reminder,
    stale_rounds,
)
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
        state_factory: Callable[[], object] | None = None,
        todo_board: TodoBoard | None = None,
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
        # 压缩上报（W6-T8）：把 context 的上报端口接到事件流上，UI 与轨迹就都能看见压缩。
        # 绑在构造期而不是每次 run —— 空闲期也可能压缩（REPL 的 `/compact` 不属于任何 Run）。
        # 装配给的 assembler 不是 ContextAssembler（自定义 ContextProvider）时静默跳过。
        self._compress_reporter: _CompressEventAdapter | None = None
        _set_reporter = getattr(assembler, "set_reporter", None)
        if _set_reporter is not None:
            self._compress_reporter = _CompressEventAdapter(self._emit)
            _set_reporter(self._compress_reporter)
        # 会话级状态工厂（本环节是 CompressionState）。runtime 不 import context，
        # 只把它当不透明对象使用 —— 具体类型由 bootstrap 注入（W4-T4）。
        self._state_factory = state_factory
        self._event_sink = event_sink
        self._delta_sink = delta_sink
        # 待办投影（W6-T5）：工具写它，loop 发现 revision 变了就广播 TodosUpdated。
        # None = 本次装配没有待办能力（嵌入用法 / 测试）→ 不广播，也不报错。
        self._todo_board = todo_board
        self._todos_revision = todo_board.revision if todo_board is not None else 0
        self.session: SessionView | None = None  # 最近一次运行的会话（测试/观察用）
        #: 本轮**已经吐给 UI、但还没进历史**的流式文本（W6-T9 的中断保留）。
        #: 每次模型调用前清空、成功后清空 —— 只有"被取消在流式途中"时它才有内容。
        self._partial: list[str] = []
        # 重试计数（进程内累计，`/stats` 读它）。
        # 为什么不放 RunState：它每次 run 内部创建、run 结束即丢，/stats 够不着。
        self.retry_count = 0
        # 运行级超时的可暂停期限（审批等待不计入墙钟，见 _DeadlineGuard）
        self._deadline = _DeadlineGuard()

    @property
    def todo_board(self) -> TodoBoard | None:
        """待办投影（入口层的 `/todos` 与测试读它）。

        唯一写入者是 `todo_write` 工具（同一份实例由 bootstrap 交给两边）。
        只读属性是刻意的：换一份板子会让 loop 的广播与显示层读到不同的状态。
        """
        return self._todo_board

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

    def _emit_todos_if_changed(self, run: Run) -> None:
        """待办有新版本就广播一次（工具刚执行完时调用）。

        为什么用**版本号**而不是工具名判断：loop 不需要知道哪个工具会写待办，
        任何工具（含 MCP / 未来新增）只要写到同一块板子上就自动被广播 ——
        与 `pinned`、`compress_observers` 一样，靠数据而不是靠特判。

        为什么在每次工具执行后（而不是本轮工具都跑完的回填阶段）判断：
        同轮多次 `todo_write` 必须**各发一次**事件（契约），
        放到回填阶段两次调用只会看到同一个最终版本，第二次就被吞掉了。
        """
        board = self._todo_board
        if board is None or board.revision == self._todos_revision:
            return
        self._todos_revision = board.revision
        self._emit(TodosUpdated(run_id=run.run_id, todos=board.todos))

    def _on_delta(self, delta: Delta) -> None:
        """流式增量旁路：转发给 UI，同时攒一份"这一轮吐到哪儿了"。

        为什么 loop 要自己攒：取消发生在 `await stream(...)` 里面，那时还没有
        `ModelResponse`，而屏幕上已经出现过半截文本 —— 不记住它，收尾时就没法把它
        补进历史，用户会看到"屏幕上说过、模型不记得"（W6-T9 需求 §5.4）。
        """
        if delta.text:
            self._partial.append(delta.text)
        if self._delta_sink is not None:
            self._delta_sink(delta)

    def _commit_partial(self, session: SessionView) -> None:
        """把"流到一半就断了"的文本补进历史（W6-T9）。

        调用时机：**只在中止收尾**（`_finish_aborted` —— 取消 / 超时 / 预算中止三条路），
        且必须在 `_repair_history` 之后 —— 顺序是 `assistant(tool_calls)` → 补齐的 `tool`
        结果 → 半截文本，历史读起来才是这条时间线本来的样子（先决定做什么、再做、再说话）。

        失败路径（模型报错）不走这里：那次请求可能被用户整句重发，
        而"半截文本 + 错误提示"会让下一轮模型接着半句话往下说。
        """
        text = "".join(self._partial).strip()
        self._partial = []
        if not text:
            return        # 没有流过文本（取消在模型调用早期 / 工具阶段）→ 历史不动
        session.add_assistant(content=text)

    def _bind_retry_reporter(self, run_id: str) -> None:
        """把「重试上报」接到本次 run 上（模型没包重试装饰器时静默跳过）。

        每次 run 都重新绑定：`run_id` 只有运行时才知道，而上报要写进事件与轨迹。
        """
        bind = getattr(self._model, "bind_retry_reporter", None)
        if bind is None:
            return

        def report(info) -> None:
            self.retry_count += 1
            self._emit(ModelCallRetried(
                run_id=run_id,
                attempt=info.attempt,
                max_attempts=info.max_attempts,
                delay_s=info.delay_s,
                category=info.category,
                status_code=info.status_code,
            ))

        bind(report)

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
        # 归档命名空间跟随会话：assembler 是进程内单例，而会话会切换（REPL 的
        # /resume、一次性模式的新会话），不切命名空间就会跨会话串档（W4-T1）。
        set_namespace = getattr(self._assembler, "set_namespace", None)
        session_id = getattr(session, "session_id", "")
        if set_namespace is not None and session_id:
            set_namespace(session_id)
        if self._compress_reporter is not None:
            self._compress_reporter.run_id = run.run_id
        # 会话级压缩状态：一个会话一份，挂在 session 上（不是 loop / assembler）。
        # /resume 换会话、新会话各拿各的，进程内计数不会串（W4-T4）。
        self._bind_session_state(session)

        state = RunState(run)
        state.mark_running()
        effective_config = run_config or self._run_config      # 单次运行可覆盖（REPL 忽略 --max-turns）
        budget = BudgetGuard(effective_config)
        tools = self._registry.list_enabled(self._tool_names)
        limit = effective_config.timeout_s

        self._emit(RunStarted(run_id=run.run_id, task=task, cwd=str(run.cwd)))
        self._bind_retry_reporter(run.run_id)

        try:
            if limit is not None and limit > 0:
                # 运行级超时：单个 Run 的墙钟上限（不是整个 REPL 会话）。
                # asyncio.timeout 到点会让当前 await 抛 CancelledError，再转成 TimeoutError。
                async with asyncio.timeout(limit) as cm:
                    self._deadline.attach(cm)
                    try:
                        final = await self._agentic_loop(session, state, budget, run, tools, task)
                    finally:
                        self._deadline.detach()
            else:
                final = await self._agentic_loop(session, state, budget, run, tools, task)
        except (TimeoutError, asyncio.TimeoutError) as e:
            reason = f"run timeout ({limit:g}s)"
            await self._finish_aborted(session, run, state, reason)
            raise RunAborted(reason) from e
        except RunAborted as e:
            await self._finish_aborted(session, run, state, str(e))
            raise
        except asyncio.CancelledError:
            await self._finish_aborted(session, run, state, "interrupted")
            raise
        except Exception as e:
            # 意外异常同样可能留下"半截的工具调用"，历史修复对所有中止路径都要做
            self._repair_history(session, f"aborted: {type(e).__name__}")
            state.mark_failed(str(e))
            self._emit(RunCompleted(run_id=run.run_id, status=RunStatus.FAILED, error=str(e)))
            await self._hooks.on_run_end(run, RunStatus.FAILED)
            raise

        state.mark_completed()
        self._emit(RunCompleted(run_id=run.run_id, status=RunStatus.COMPLETED))
        await self._hooks.on_run_end(run, RunStatus.COMPLETED)
        return final

    # ── 会话级压缩状态（W4-T4）──────────────────────────────

    def ensure_session_state(self, session: SessionView) -> None:
        """确保会话有压缩状态（不在 Run 里的入口也要用：REPL 的手动 `/compact`）。

        没有它，`/compact` 会退到 assembler 的"默认状态"上 —— 那是个进程级单例，
        计的是别的会话的账（W4-T4 的同一个坑）。
        """
        self._bind_session_state(session)

    def _bind_session_state(self, session: SessionView) -> None:
        """确保会话有压缩状态；没有就建一个，并从落盘元数据恢复 usage 基线。

        - 状态挂在 session 上：`/resume` 换会话即换状态，不共用
        - 只在"会话还没有状态"时建：`/resume` 后 loop 每轮都会走这里，
          不能把上一轮累积的计数重置掉
        """
        if getattr(session, "state", None) is not None:
            return
        if self._state_factory is None:
            return
        cstate = self._state_factory()
        session.state = cstate
        last = (getattr(session, "meta", None) or {}).get("last_usage")
        if not isinstance(last, dict):
            return
        tokens, mark = last.get("prompt_tokens"), last.get("mark")
        adopt = getattr(cstate, "adopt_usage", None)
        if adopt is None or not tokens or mark is None:
            return
        mark = int(mark)
        # 测量点超出当前历史 → 基线对应的那段历史已被回退/裁剪，不可用
        if mark > len(session.history):
            return
        adopt(int(tokens), mark=mark, revision=getattr(session, "revision", 0))

    def _note_usage(self, session: SessionView, usage, mark: int | None) -> None:
        """记录一次真实 usage：写进会话状态，并落盘到 meta（供下次 /resume）。"""
        cstate = getattr(session, "state", None)
        if cstate is None or usage is None or mark is None:
            return
        revision = getattr(session, "revision", 0)
        note = getattr(cstate, "note_usage", None)
        if note is not None:
            note(usage.prompt_tokens, mark=mark, revision=revision)
        meta = getattr(session, "meta", None)
        if isinstance(meta, dict):
            meta["last_usage"] = {"prompt_tokens": usage.prompt_tokens, "mark": mark}

    # ── 中止收尾（所有中止路径共用）──────────────────────────

    def _repair_history(self, session: SessionView, note: str) -> int:
        """给没有配对结果的 tool_call 补一条"已中止"结果，返回补了几条（幂等）。

        为什么必须补而不是删：assistant 消息带着 tool_calls 已经进了历史，
        而模型接口要求每个 tool_call 都有对应结果 —— 缺一条下一次请求就会失败。
        补一条"已中止"既恢复了配对，也告诉模型上次没跑完。
        """
        answered = {
            m.tool_call_id for m in session.history if isinstance(m, ToolMessage)
        }
        missing = [
            tc.id
            for m in session.history
            if isinstance(m, AssistantMessage) and m.tool_calls
            for tc in m.tool_calls
            if tc.id not in answered
        ]
        for call_id in missing:
            session.add_tool(call_id, note)
        return len(missing)

    async def _finish_aborted(
        self,
        session: SessionView,
        run: Run,
        state: RunState,
        reason: str,
    ) -> None:
        """保护性中止的统一收尾：修历史 → 标记状态 → 发事件 → 通知 hook。

        - 修历史放最前：保证无论后续哪一步出问题，历史都是可继续使用的
        - `RunCompleted` 只在这里发一次（它也是 Presenter 停止流式的信号）
        - 进程组回收由 execution 层完成（W3-T3），此处只做会话/事件层收尾
        """
        self._repair_history(session, f"aborted: {reason}")
        # 已经吐给用户的那半截话也要留住（顺序在补配对之后，见 `_commit_partial`）
        self._commit_partial(session)
        state.mark_aborted()
        self._emit(RunCompleted(run_id=run.run_id, status=RunStatus.ABORTED, error=reason))
        await self._hooks.on_run_end(run, RunStatus.ABORTED)

    def _maybe_remind_todos(self, session: SessionView, send_messages: list[Message]) -> None:
        """待办长时间没更新 → 模型调用前追加一条内部提醒（nag）。

        判定不引入任何外部状态：锚点与轮数都从历史里数出来（`stale_rounds`），
        所以 `/resume`、进程重启、嵌入用法下的行为完全一致 —— 不会出现
        "重启之后计数器归零，从此不再提醒"这类只有内存状态才有的怪相。

        **必须同时写进 `session.history` 与本次发送的消息**：只发不进历史的话，
        历史里就没有这个锚点，下一轮会再提醒一次（每轮刷屏）。
        `assemble` 在没有注入项时会把历史原样返回，所以这里要判同一份对象，
        否则提醒会在发送列表里出现两次。
        """
        board = self._todo_board
        if board is None or board.is_empty():
            return
        history = session.history
        stale = stale_rounds(history)
        if stale < REMIND_AFTER_ROUNDS:
            return
        text = render_reminder(board.todos, stale_rounds=stale)
        session.add_user(text)
        if send_messages is not history:
            send_messages.append(UserMessage(content=text))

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
                await self._assembler.assemble(
                    session.history, task,
                    state=getattr(session, "state", None),
                    revision=getattr(session, "revision", None),
                )
                if self._assembler is not None
                else session.history
            )
            # 待办提醒（nag）：长时间没更新就补一条（写进历史 + 本次发送）。
            # 必须在 usage 测量点**之前** —— 提醒属于"这次模型看到的内容"，
            # 基线要把它算进去，否则下一轮的增量估算会漏掉它。
            self._maybe_remind_todos(session, send_messages)
            # usage 测量点：压缩（可能刚裁短历史）之后的长度。
            # 这次模型返回的 prompt_tokens 对应的就是此刻的历史。
            usage_mark = getattr(session, "append_count", None)
            await self._hooks.before_model_call(send_messages, tools)
            self._emit(ModelCallStarted(run_id=run.run_id))
            # L2 真流式：有 delta_sink 走 stream（增量旁路给 UI），否则一次性 complete
            self._partial = []
            if self._delta_sink is not None:
                resp = await self._model.stream(send_messages, tools, on_delta=self._on_delta)
            else:
                resp = await self._model.complete(send_messages, tools)
            # 调用已返回 → 这些文本马上会作为**完整** assistant 消息进历史，
            # 攒的这份就不再是"半截"了（留着会让中断路径重复补一条）
            self._partial = []
            await self._hooks.after_model_call(session.history, resp)

            prompt_tokens = resp.usage.prompt_tokens if resp.usage else 0
            completion_tokens = resp.usage.completion_tokens if resp.usage else 0
            state.record_tokens(prompt_tokens, completion_tokens)
            # 真实 usage 回填会话状态 + 落盘元数据：下一次组装用"真实值 + 增量估算"
            # 判断压缩；/resume 时从 meta 恢复基线（W4-T4/T5）。
            self._note_usage(session, resp.usage, usage_mark)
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
            # 审批要问人：人在思考的时间不该算进运行级墙钟（否则"想久了"会被判超时）。
            # 暂停必须包在进入 await 之前 —— 既覆盖阻塞式 input()，也覆盖异步等待。
            self._deadline.pause()
            try:
                allowed = await self._approval.ask(decision, tool, args)
            finally:
                self._deadline.resume()
            if not allowed:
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
        # 工具可能改了待办 → 有变化就广播（放在 ToolCallCompleted 之后：
        # "待办变了"是工具结果的下游事实，消费方按这个顺序渲染才对得上）。
        # 被拒绝 / 报错的调用不会改状态，版本号没变 → 自然不广播。
        # 写待办的工具声明 concurrency_safe=False，所以这里走的一定是串行路径：
        # 事件顺序 = tool_calls 顺序。
        self._emit_todos_if_changed(run)
        return result


#: 还没有 Run 时（`--resume` 后直接敲 `/compact`）压缩事件挂在哪个 id 下。
#: 不伪造一个 run_id：伪造会让人以为存在一次运行；这个名字与归档命名空间的默认值同源。
_NO_RUN_ID = "session"


class _CompressEventAdapter:
    """压缩上报端口 → 两个事件（W6-T8）。`CompressReporter` 的唯一实现。

    为什么在 runtime 层：`context` 不认识事件、`transport` 不认识 `ContextAssembler`，
    这个适配器是两者之间唯一的桥，而它需要知道的"这次运行是谁"只有 loop 有。
    """

    def __init__(self, emit, run_id: str = _NO_RUN_ID) -> None:
        self._emit = emit
        #: 属主的运行 id。每次 `run()` 开始时改写 —— 压缩事件要落在**它发生的那次运行**里，
        #: 而空闲期的 `/compact`（REPL 没有 Run 在跑）沿用上一次的值，或从未运行时用兜底 id。
        self.run_id = run_id

    def started(self, kind: str, ratio: float | None) -> None:
        self._emit(ContextCompressStarted(run_id=self.run_id, kind=kind, ratio=ratio))

    def finished(self, report) -> None:
        self._emit(ContextCompressed(
            run_id=self.run_id,
            kind=report.kind,
            removed_messages=report.removed_messages,
            removed_tool_rounds=report.removed_tool_rounds,
            freed_tokens=report.freed_tokens,
            summary_used=report.summary_used,
            warning=getattr(report, "warning", None),
        ))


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


#: 期限暂停期间把 deadline 推到多远（1 天，够用且不会溢出）
_FAR_FUTURE_S = 86_400.0


class _DeadlineGuard:
    """运行级超时的「可暂停期限」：审批等待不计入墙钟。

    `asyncio.timeout()` 是单向的一次性期限，没法直接"扣掉"某一段耗时；
    问人的时间不算 agent 的账，所以暂停/恢复时显式平移期限。
    两个容易写错的地方：
    - 必须在**进入审批 await 之前**暂停（否则阻塞式 input() 期间期限已经到期）
    - 恢复时要基于"暂停前的原期限 + 实际等待"，而不是被推远后的值
    """

    def __init__(self) -> None:
        self._cm = None
        self._paused_at: float | None = None
        self._paused_when: float | None = None

    def attach(self, cm) -> None:
        self._cm = cm

    def detach(self) -> None:
        self._cm = None
        self._paused_at = None
        self._paused_when = None

    def pause(self) -> None:
        if self._cm is None or self._paused_at is not None:
            return
        when = self._cm.when()
        if when is None:      # 没有生效的期限（未设 timeout）
            return
        self._paused_at = asyncio.get_running_loop().time()
        self._paused_when = when
        self._cm.reschedule(self._paused_at + _FAR_FUTURE_S)

    def resume(self) -> None:
        if self._cm is None or self._paused_at is None:
            return
        waited = asyncio.get_running_loop().time() - self._paused_at
        when = self._paused_when
        self._paused_at = None
        self._paused_when = None
        if when is not None:
            self._cm.reschedule(when + waited)
