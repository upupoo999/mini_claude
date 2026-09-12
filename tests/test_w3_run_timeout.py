"""W3-T5：运行级超时（B11）+ abort cleanup。

语义（design.md 3.6）：
- `RunConfig.timeout_s` = **单个 Run**（一次用户请求）的墙钟上限，默认 1800s；`None` = 不限
- 超时 = 保护性中止（`RunAborted`，不是错误），会话与已完成的对话历史保留
- 审批等待不计入墙钟（人在思考不该被判超时）
- 中止后必须修好历史配对：assistant(tool_calls) ↔ tool 消息
  —— 否则下一次模型请求会因"tool_call 没有对应结果"直接 400（本环节修掉的现存 bug）
"""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.run import RunConfig
from mini_claude.core.events import RunCompleted
from mini_claude.core.messages import AssistantMessage, ToolMessage
from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.core.run import Run, RunStatus
from mini_claude.models.mock import MockModel
from mini_claude.runtime.loop import AgentLoop, RunAborted
from mini_claude.session.manager import SessionManager
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry


class _HangingModel:
    """第一次调用卡住不返回（模拟模型/网络挂死）。"""

    async def complete(self, messages, tools=None):
        await asyncio.sleep(3600)

    async def stream(self, messages, tools=None, on_delta=None):
        await asyncio.sleep(3600)


class _SlowThenDoneModel:
    def __init__(self, delay: float) -> None:
        self._delay = delay

    async def complete(self, messages, tools=None):
        return await self.stream(messages, tools)

    async def stream(self, messages, tools=None, on_delta=None):
        await asyncio.sleep(self._delay)
        from mini_claude.core.protocols import ModelResponse
        return ModelResponse(content="done", tool_calls=(), finish_reason="stop")


class _Approval:
    def __init__(self, think: float = 0.0) -> None:
        self.think = think
        self.calls = 0
        self.last_note = ""

    async def ask(self, decision, tool, args) -> bool:
        self.calls += 1
        if self.think:
            await asyncio.sleep(self.think)   # 模拟用户思考（异步等待，事件循环仍在转）
        return True


def _hanging_tool(name: str) -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        await asyncio.sleep(3600)

    return BuiltinTool(
        name=name, description="hangs", input_schema={},
        capabilities=ToolCapabilities(read_only=True, timeout_s=None),  # 只有运行级超时能救
        _run=_run,
    )


class _LoopCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.registry = ToolRegistry()
        self.events: list = []

    def make_loop(self, model, tool_names=(), run_config=None, approval=None) -> AgentLoop:
        return AgentLoop(
            model=model,
            registry=self.registry,
            executor=ToolExecutor(self.registry),
            policy=DefaultPermissionPolicy(
                mode="bypassPermissions", capabilities=self.registry.capabilities()
            ),
            approval=approval or _Approval(),
            session_factory=SessionManager,
            tool_names=list(tool_names),
            run_config=run_config or RunConfig(),
            event_sink=self.events.append,
        )

    def runs(self) -> list[RunCompleted]:
        return [e for e in self.events if isinstance(e, RunCompleted)]

    def assert_history_pairs_complete(self, loop: AgentLoop) -> None:
        """每条 assistant(tool_calls) 的每个 id 都要有对应的 tool 消息。"""
        wanted = [
            tc.id
            for m in loop.session.history
            if isinstance(m, AssistantMessage) and m.tool_calls
            for tc in m.tool_calls
        ]
        got = [m.tool_call_id for m in loop.session.history if isinstance(m, ToolMessage)]
        for call_id in wanted:
            self.assertIn(call_id, got, f"tool_call {call_id} 没有配对的结果消息")


class TestTimeoutDefaults(unittest.TestCase):
    def test_default_is_30_minutes(self):
        self.assertEqual(RunConfig().timeout_s, 1800.0)

    def test_none_means_unlimited(self):
        self.assertIsNone(RunConfig(timeout_s=None).timeout_s)


class TestCliTimeoutResolution(unittest.TestCase):
    """`--timeout` → RunConfig 的映射（不传 = 用配置，0 = 不限）。

    W4-T8 起默认值来自配置文件 `[agent]`，`AppConfig()` 的默认就是程序默认。
    """

    def _args(self, timeout, max_turns=None):
        from argparse import Namespace
        return Namespace(max_turns=max_turns, timeout=timeout)

    def _app(self):
        from mini_claude.config.specs import AppConfig
        from mini_claude.config.agent import ModelConfig
        return AppConfig(model=ModelConfig(name="m", api_key="k"))

    def test_not_given_uses_config_default(self):
        from mini_claude.entrypoints.cli import resolve_run_config
        self.assertEqual(resolve_run_config(self._args(None), self._app()).timeout_s, 1800.0)

    def test_zero_means_unlimited(self):
        from mini_claude.entrypoints.cli import resolve_run_config
        self.assertIsNone(resolve_run_config(self._args(0), self._app()).timeout_s)

    def test_explicit_value(self):
        from mini_claude.entrypoints.cli import resolve_run_config
        self.assertEqual(resolve_run_config(self._args(60), self._app()).timeout_s, 60.0)

    def test_max_turns_from_config_when_cli_absent(self):
        from mini_claude.config.specs import AgentSpec
        from mini_claude.entrypoints.cli import resolve_run_config

        app = self._app()
        app.agent = AgentSpec(max_turns=7)
        self.assertEqual(resolve_run_config(self._args(None), app).max_turns, 7)

    def test_cli_max_turns_overrides_config(self):
        from mini_claude.config.specs import AgentSpec
        from mini_claude.entrypoints.cli import resolve_run_config

        app = self._app()
        app.agent = AgentSpec(max_turns=7)
        self.assertEqual(resolve_run_config(self._args(60, max_turns=3), app).max_turns, 3)


class TestRunLevelTimeout(_LoopCase):
    async def test_hanging_model_aborts_run(self):
        loop = self.make_loop(_HangingModel(), run_config=RunConfig(timeout_s=0.2))
        run = Run(run_id="t5a", task="t", cwd=Path(self.tmp))

        with self.assertRaises(RunAborted) as ctx:
            await loop.run(run, "t", "s")

        self.assertIn("run timeout", str(ctx.exception))
        self.assertEqual(run.status, RunStatus.ABORTED)

    async def test_abort_emits_run_completed_once(self):
        loop = self.make_loop(_HangingModel(), run_config=RunConfig(timeout_s=0.2))
        run = Run(run_id="t5b", task="t", cwd=Path(self.tmp))
        with self.assertRaises(RunAborted):
            await loop.run(run, "t", "s")

        done = self.runs()
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0].status, RunStatus.ABORTED)
        self.assertIn("run timeout", done[0].error)

    async def test_tool_hang_is_interrupted_and_history_repaired(self):
        """模型发了工具、工具挂死 → 中止后历史必须仍是「配对完整」的。"""
        self.registry.register(_hanging_tool("hangs"))
        loop = self.make_loop(
            MockModel([[("hangs", {})], "unreachable"]),
            tool_names=["hangs"],
            run_config=RunConfig(timeout_s=0.2),
        )
        run = Run(run_id="t5c", task="t", cwd=Path(self.tmp))
        with self.assertRaises(RunAborted):
            await loop.run(run, "t", "s")

        self.assert_history_pairs_complete(loop)
        repaired = [m.content for m in loop.session.history if isinstance(m, ToolMessage)]
        self.assertEqual(len(repaired), 1)
        self.assertIn("aborted", repaired[0])

    async def test_repaired_history_is_resumable(self):
        """修复后的会话可以继续跑（再发起一次 Run 不炸）。"""
        self.registry.register(_hanging_tool("hangs"))
        loop = self.make_loop(
            MockModel([[("hangs", {})], "unreachable"]),
            tool_names=["hangs"],
            run_config=RunConfig(timeout_s=0.2),
        )
        session = SessionManager("s")
        run = Run(run_id="t5d", task="t", cwd=Path(self.tmp))
        with self.assertRaises(RunAborted):
            await loop.run(run, "t", "s", session=session)

        loop._model = MockModel(["继续做完了"])
        run2 = Run(run_id="t5e", task="继续", cwd=Path(self.tmp))
        final = await loop.run(run2, "继续", "s", session=session)
        self.assertEqual(final.content, "继续做完了")
        self.assert_history_pairs_complete(loop)

    async def test_none_means_no_limit(self):
        loop = self.make_loop(_SlowThenDoneModel(0.3), run_config=RunConfig(timeout_s=None))
        run = Run(run_id="t5f", task="t", cwd=Path(self.tmp))
        final = await loop.run(run, "t", "s")
        self.assertEqual(final.content, "done")
        self.assertEqual(run.status, RunStatus.COMPLETED)

    async def test_approval_wait_is_not_counted(self):
        """审批等待（人在思考）不该被判超时 —— 期限要能暂停/顺延。"""
        async def _run(args, ctx):
            return ToolResult(ok=True, output="ran")

        self.registry.register(BuiltinTool(
            name="needs_ask", description="d", input_schema={},
            capabilities=ToolCapabilities(read_only=False), _run=_run,
        ))
        # 留足余量（避免机器负载导致偶发）：审批等待 1.2s 远超 0.8s 的期限 ——
        # 若不豁免必然在审批期间超时；豁免后恢复时还剩完整的 0.8s 预算。
        approval = _Approval(think=1.2)

        loop = AgentLoop(
            model=MockModel([[("needs_ask", {})], "done"]),
            registry=self.registry,
            executor=ToolExecutor(self.registry),
            policy=DefaultPermissionPolicy(
                mode="default", capabilities=self.registry.capabilities()
            ),
            approval=approval,
            session_factory=SessionManager,
            tool_names=["needs_ask"],
            run_config=RunConfig(timeout_s=0.8),   # 比审批思考时间短
            event_sink=self.events.append,
        )
        run = Run(run_id="t5g", task="t", cwd=Path(self.tmp))
        final = await loop.run(run, "t", "s")

        self.assertEqual(approval.calls, 1)
        self.assertEqual(final.content, "done")     # 没有因为"人在思考"被中止
        self.assertEqual(run.status, RunStatus.COMPLETED)


if __name__ == "__main__":
    unittest.main()
