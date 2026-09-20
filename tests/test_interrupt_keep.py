"""W6-T9：中断保留（ESC）。

方案 B（需求 §5.4）：按 ESC 不该把本轮整轮丢掉 —— 已经读到的文件、已经说出口的半截话
都要留下，下一轮模型能接着用；未回填结果的 tool_call 补一条合成结果保证配对完整。

四个中断位置都要成立：模型调用中 / 工具执行中 / 流式输出中 / 已完成。
"""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mini_claude.config.run import RunConfig
from mini_claude.core.events import RunCompleted
from mini_claude.core.messages import AssistantMessage, ToolMessage, UserMessage
from mini_claude.core.protocols import Delta, ModelResponse, ToolContext, ToolResult
from mini_claude.core.run import Run, RunStatus
from mini_claude.models.mock import MockModel
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry


class _HangingModel:
    """一上来就卡住（模拟"模型调用中"）。没有任何 delta。"""

    async def complete(self, messages, tools=None):
        await asyncio.sleep(3600)

    async def stream(self, messages, tools=None, on_delta=None):
        await asyncio.sleep(3600)


class _StreamThenHangModel:
    """先吐 `text` 再卡住（模拟"流式输出中"）。"""

    def __init__(self, text: str) -> None:
        self._text = text

    async def complete(self, messages, tools=None):
        return await self.stream(messages, tools)

    async def stream(self, messages, tools=None, on_delta=None):
        for ch in self._text:
            if on_delta is not None:
                on_delta(Delta(text=ch))
            await asyncio.sleep(0)
        await asyncio.sleep(3600)


def _hanging_tool(name: str) -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        await asyncio.sleep(3600)

    return BuiltinTool(
        name=name, description="hangs", input_schema={},
        capabilities=ToolCapabilities(read_only=True, timeout_s=None),
        _run=_run,
    )


class _Approval:
    async def ask(self, decision, tool, args) -> bool:
        return True

    last_note = ""


class _Case(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.registry = ToolRegistry()
        self.events: list = []
        self.deltas: list[str] = []

    def make_loop(self, model, *, tools=(), hang_tools=(), delta_sink=None,
                  run_config=None) -> AgentLoop:
        # `tools` 只是"发给模型的启用清单"，`hang_tools` 才是真的注册成卡死的实现 ——
        # 两者分开是为了让别的用例能注册自己的工具（只有一个 registry）
        for name in hang_tools:
            self.registry.register(_hanging_tool(name))
        return AgentLoop(
            model=model,
            registry=self.registry,
            executor=ToolExecutor(self.registry),
            policy=DefaultPermissionPolicy(
                mode="bypassPermissions", capabilities=self.registry.capabilities()
            ),
            approval=_Approval(),
            session_factory=SessionManager,
            tool_names=list(tools),
            run_config=run_config or RunConfig(timeout_s=None),
            event_sink=self.events.append,
            delta_sink=delta_sink,
        )

    async def _wait_for(self, cond, timeout: float = 2.0) -> None:
        """等条件成立（取消要落在"已经吐出字了"之后）。"""
        for _ in range(int(timeout / 0.01)):
            if cond():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("条件没在超时内成立（测试自身的问题，不是被测代码的）")

    async def _cancel_mid_run(self, loop, *, task_text="任务", session=None) -> SessionManager:
        """跑一个 Run 并在中途取消它（取消是**真的** `task.cancel()`，与 ESC 同一条路）。"""
        session = session or SessionManager("sys", session_id="s-int")
        task = asyncio.create_task(loop.run(
            Run(run_id="i1", task=task_text, cwd=Path(self.tmp)), task_text, "sys", session=session,
        ))
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        return session

    def runs(self) -> list[RunCompleted]:
        return [e for e in self.events if isinstance(e, RunCompleted)]

    def assert_pairs_complete(self, session: SessionManager) -> None:
        wanted = [
            tc.id
            for m in session.history
            if isinstance(m, AssistantMessage) and m.tool_calls
            for tc in m.tool_calls
        ]
        got = [m.tool_call_id for m in session.history if isinstance(m, ToolMessage)]
        for call_id in wanted:
            self.assertIn(call_id, got, f"tool_call {call_id} 没有配对的结果消息")

    def last_assistant(self, session: SessionManager) -> AssistantMessage | None:
        for m in reversed(session.history):
            if isinstance(m, AssistantMessage):
                return m
        return None


# ── 四个中断位置 ─────────────────────────────────────────────

class TestInterruptPositions(_Case):
    async def test_流式途中中断保留半截文本(self):
        """核心新增：屏幕上看过的半截话，历史里也要有（否则"说过却不记得"）。"""
        loop = self.make_loop(
            _StreamThenHangModel("半截回答"), delta_sink=lambda d: self.deltas.append(d.text or ""),
        )
        session = await self._cancel_mid_run(loop)

        self.assertEqual("".join(self.deltas), "半截回答", "确实是在流式途中被取消的")
        last = self.last_assistant(session)
        self.assertIsNotNone(last, "半截文本必须进历史")
        self.assertEqual(last.content, "半截回答")
        self.assertIsNone(last.tool_calls)
        self.assertEqual(self.runs()[-1].status, RunStatus.ABORTED)
        self.assertEqual(self.runs()[-1].error, "interrupted")

    async def test_模型调用中中断不凭空造assistant(self):
        loop = self.make_loop(_HangingModel())
        session = await self._cancel_mid_run(loop)

        self.assertEqual([m.role for m in session.history], ["system", "user"])
        self.assertEqual(self.runs()[-1].status, RunStatus.ABORTED)

    async def test_工具执行中中断补配对结果(self):
        """取消在工具阶段：assistant(tool_calls) 已经进历史 → 必须补一条结果，否则下一轮 400。"""
        loop = self.make_loop(MockModel([[("hang", {})]]), tools=["hang"], hang_tools=["hang"])
        session = await self._cancel_mid_run(loop)

        self.assert_pairs_complete(session)
        tool_msgs = [m for m in session.history if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("aborted", tool_msgs[0].content)
        # 工具阶段没有流式文本 → 不该多出一条空的 assistant
        self.assertIsNone(
            next((m for m in reversed(session.history)
                  if isinstance(m, AssistantMessage) and m.tool_calls is None), None),
            "工具阶段被中断不该补 assistant（没有半截文本）",
        )

    async def test_正常跑完不重复补(self):
        """已完成的位置：`_partial` 必须已经清空，否则每次结束都会多一条重复的 assistant。"""
        session = SessionManager("sys", session_id="s-done")
        loop = self.make_loop(MockModel(["done"]), delta_sink=lambda d: self.deltas.append(d.text or ""))
        await loop.run(Run(run_id="i2", task="t", cwd=Path(self.tmp)), "t", "sys", session=session)

        assistants = [m for m in session.history if isinstance(m, AssistantMessage)]
        self.assertEqual([m.content for m in assistants], ["done"])
        self.assertEqual(self.runs()[-1].status, RunStatus.COMPLETED)


class TestInterruptOrder(_Case):
    async def test_只保留最后那次流式_且顺序在工具结果之后(self):
        """顺序不变式：assistant(tool_calls) → tool 结果 → 半截文本（时间线本来的样子）。

        第一轮模型调用是**正常完成**的（带 tool_calls），它的文本不允许被当成"半截"
        再补一遍 —— 那会让历史里出现两条一样的 assistant。
        """
        class _Model:
            def __init__(self) -> None:
                self.calls = 0

            async def complete(self, messages, tools=None):
                return await self.stream(messages, tools)

            async def stream(self, messages, tools=None, on_delta=None):
                self.calls += 1
                if self.calls == 1:
                    if on_delta is not None:
                        on_delta(Delta(text="我先念念文件"))
                    from mini_claude.core.messages import ToolCall
                    return ModelResponse(
                        content="我先念念文件",
                        tool_calls=(ToolCall(id="c1", name="read", arguments={}),),
                        finish_reason="tool_calls",
                    )
                for ch in "第二段没说完":
                    if on_delta is not None:
                        on_delta(Delta(text=ch))
                    await asyncio.sleep(0)
                await asyncio.sleep(3600)

        async def _read(args, ctx):
            return ToolResult(ok=True, output="文件内容")

        self.registry.register(BuiltinTool(
            name="read", description="r", input_schema={},
            capabilities=ToolCapabilities(read_only=True), _run=_read,
        ))
        loop = self.make_loop(_Model(), tools=["read"], delta_sink=lambda d: self.deltas.append(d.text or ""))
        session = await self._cancel_mid_run(loop)

        tail = [m for m in session.history[-3:]]
        self.assertIsInstance(tail[0], AssistantMessage)
        self.assertEqual(tail[0].tool_calls[0].id, "c1")
        self.assertIsInstance(tail[1], ToolMessage)
        self.assertEqual(tail[1].tool_call_id, "c1")
        self.assertIsInstance(tail[2], AssistantMessage)
        self.assertEqual(tail[2].content, "第二段没说完", "补的只能是最后那次的半截")
        # 第一轮的文本恰好出现一次（在它自己的 assistant 消息里）
        self.assertEqual([m.content for m in session.history if isinstance(m, AssistantMessage)],
                         ["我先念念文件", "第二段没说完"])

    async def test_工具阶段中断不重复补上一轮的文本(self):
        """中断落在工具阶段（此时上一轮模型调用**已经正常结束**）。

        它的文本早就作为完整 assistant 消息进历史了 —— 攒的那份必须在调用返回时清掉，
        否则这里会再补一条一模一样的，历史里出现"说过两遍"。
        """
        class _Model:
            async def complete(self, messages, tools=None):
                return await self.stream(messages, tools)

            async def stream(self, messages, tools=None, on_delta=None):
                if on_delta is not None:
                    on_delta(Delta(text="我先念念文件"))
                from mini_claude.core.messages import ToolCall
                return ModelResponse(
                    content="我先念念文件",
                    tool_calls=(ToolCall(id="c1", name="hang", arguments={}),),
                    finish_reason="tool_calls",
                )

        loop = self.make_loop(
            _Model(), tools=["hang"], hang_tools=["hang"],
            delta_sink=lambda d: self.deltas.append(d.text or ""),
        )
        session = await self._cancel_mid_run(loop)

        self.assert_pairs_complete(session)
        self.assertEqual(
            [m.content for m in session.history if isinstance(m, AssistantMessage)],
            ["我先念念文件"],
            "工具阶段被中断：上一轮的文本只该有一份（它是完整消息，不是半截）",
        )


# ── REPL 侧 ─────────────────────────────────────────────────

class TestReplKeepsHistory(unittest.IsolatedAsyncioTestCase):
    """REPL：不再整轮回滚，且中断后的历史照常落盘（W6-T9 需求 §5.4）。"""

    async def _run_repl(self, answers):
        from mini_claude.entrypoints import repl

        class _CancelLoop:
            model_name = "mock"
            permission_mode = "default"
            _policy = None
            stats_ledger = None

            def __init__(self) -> None:
                self.session = SessionManager("sys")

            async def run(self, run, task, prompt, session=None, run_config=None):
                session.add_user(task)      # 用户这句已经进历史
                self.session = session
                raise asyncio.CancelledError   # 与 ESC 同一条路径

        queue = iter(answers)

        def fake_input(_prompt=""):
            try:
                nxt = next(queue)
            except StopIteration:
                raise EOFError
            return nxt

        printed: list[str] = []
        fake = _CancelLoop()
        with mock.patch.object(repl, "_HAS_PT", False), \
             mock.patch("mini_claude.entrypoints.ui.render_logo"), \
             mock.patch.object(repl, "save_session") as saved, \
             mock.patch.object(repl, "load_session_data", return_value=None), \
             mock.patch.object(repl._console, "print",
                               side_effect=lambda *a, **k: printed.append(str(a[0]) if a else "")), \
             mock.patch("builtins.input", side_effect=fake_input):
            await repl.run_repl(fake, "sys")
        return printed, saved, fake.session

    async def test_中断后历史保留且落盘(self):
        printed, saved, session = await self._run_repl(["做点事", "exit"])

        self.assertTrue(any("已中断（本轮已保留" in line for line in printed), printed)
        self.assertTrue(saved.called, "中断后的历史也要落盘（旧实现 continue 掉了）")
        self.assertIn(
            "做点事", [m.content for m in session.history if isinstance(m, UserMessage)],
            "用户那句不该被回滚掉",
        )

    async def test_回滚代码真的没了(self):
        """钉住"不再回滚"：`SessionManager.replace` 在中断路径上不该被调用。"""
        from mini_claude.entrypoints import repl

        with mock.patch.object(SessionManager, "replace") as replaced:
            await self._run_repl(["做点事", "exit"])
        self.assertFalse(replaced.called, "中断不该整轮盖掉历史")


if __name__ == "__main__":
    unittest.main()
