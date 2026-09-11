"""AgentLoop 集成测试：用 MockModel（无 API）驱动真实主循环。

覆盖：完整回合、权限拦截、dontAsk、预算中止、重复拒绝中止、事件流。
"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.core.events import (
    ModelCallCompleted,
    RunCompleted,
    RunStarted,
    ToolCallCompleted,
    ToolCallStarted,
)
from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.core.run import Run, RunStatus
from mini_claude.models.mock import MockModel
from mini_claude.runtime.loop import AgentLoop, RunAborted
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, PermissionRule, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry

CAPS = {
    "read_file": ToolCapabilities(read_only=True, plan_safe=True),
    "write_file": ToolCapabilities(plan_safe=True),
    "edit_file": ToolCapabilities(plan_safe=True),
    "run_shell": ToolCapabilities(),
    "grep_search": ToolCapabilities(read_only=True, plan_safe=True),
    "list_files": ToolCapabilities(read_only=True, plan_safe=True),
}
TOOL_NAMES = ["read_file", "write_file", "edit_file", "run_shell", "grep_search", "list_files"]


class AutoApprove:
    async def ask(self, decision, tool, args) -> bool:
        return True


class TestAgentLoop(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.work = Path(self.tmp) / "task"
        self.work.mkdir()
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)
        self.executor = ToolExecutor(self.registry)

    def make_loop(self, model, mode="bypassPermissions", rules=None, run_config=None, events=None):
        policy = DefaultPermissionPolicy(mode=mode, rules=rules, capabilities=CAPS)
        return AgentLoop(
            model=model,
            registry=self.registry,
            executor=self.executor,
            policy=policy,
            approval=AutoApprove(),
            session_factory=SessionManager,
            tool_names=TOOL_NAMES,
            run_config=run_config or RunConfig(),
            event_sink=(events.append if events is not None else None),
        )

    def make_run(self, task="implement solve()"):
        return Run(run_id="r1", task=task, cwd=self.work)

    def test_config_describes_agent(self):
        cfg = AgentConfig(
            model=ModelConfig(name="gpt-4o"),
            system_prompt="You are a coding agent.",
            tools=["read_file", "run_shell"],
            permission_mode="default",
        )
        self.assertEqual(cfg.tools, ["read_file", "run_shell"])
        rcfg = RunConfig(max_turns=20, max_tokens=10000)
        self.assertEqual(rcfg.max_turns, 20)
        self.assertEqual(rcfg.max_tokens, 10000)

    async def test_full_agent_turn_write_then_test(self):
        """写文件 → 跑测试 → 总结，验证整条链路 + 事件流。"""
        events: list = []
        model = MockModel([
            [("write_file", {"file_path": "solver.py", "content": "def solve():\n    return 42\n"})],
            [("run_shell", {"command": "python3 -c 'import solver; print(solver.solve())'"})],
            "Task done. solve() returns 42.",
        ])
        # 显式给预算：别依赖 RunConfig() 的默认 max_turns（默认值可调）
        loop = self.make_loop(model, events=events, run_config=RunConfig(max_turns=20))
        run = self.make_run()

        final = await loop.run(run, "implement solve()", "You are a coding agent.")

        self.assertEqual(final.content, "Task done. solve() returns 42.")
        # 消息历史：system, user, assistant, tool, assistant, tool, assistant
        roles = [m.role for m in loop.session.history]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"])
        # 工具真实执行：文件写进 Run 工作区，测试命令真实跑过（输出含 42）
        self.assertTrue((self.work / "solver.py").exists())
        tool_msgs = [m for m in loop.session.history if m.role == "tool"]
        self.assertIn("42", tool_msgs[-1].content)
        # Run 状态与事件流
        self.assertEqual(run.status, RunStatus.COMPLETED)
        types = [type(e).__name__ for e in events]
        self.assertIn("RunStarted", types)
        self.assertIn("ModelCallCompleted", types)
        self.assertIn("ToolCallStarted", types)
        self.assertIn("ToolCallCompleted", types)
        self.assertIn("RunCompleted", types)

    async def test_permission_deny_blocks_tool(self):
        """deny 规则拦截 sudo，工具未执行，模型收到拒绝原因。"""
        model = MockModel([
            [("run_shell", {"command": "sudo rm -rf /"})],
            "OK, I will not use sudo.",
        ])
        loop = self.make_loop(model, mode="bypassPermissions",
                              rules=[PermissionRule("run_shell", "deny", "sudo *")])
        final = await loop.run(self.make_run(), "clean system", "sys")
        self.assertEqual(final.content, "OK, I will not use sudo.")
        tool_msg = [m for m in loop.session.history if m.role == "tool"][0]
        self.assertIn("Action denied", tool_msg.content)

    async def test_dont_ask_auto_denies_in_ci(self):
        model = MockModel([
            [("run_shell", {"command": "rm -rf /tmp/x"})],
            "Stopped.",
        ])
        loop = self.make_loop(model, mode="dontAsk")
        final = await loop.run(self.make_run(), "delete tmp", "sys")
        self.assertEqual(final.content, "Stopped.")
        tool_msg = [m for m in loop.session.history if m.role == "tool"][0]
        self.assertIn("denied", tool_msg.content.lower())

    async def test_budget_turn_limit_aborts(self):
        """max_turns=1：模型不断调用工具 → 预算中止，Run 标记 ABORTED。"""
        model = MockModel([
            [("run_shell", {"command": "echo hi"})],
            [("run_shell", {"command": "echo hi"})],
            [("run_shell", {"command": "echo hi"})],
            "done",
        ])
        loop = self.make_loop(model, run_config=RunConfig(max_turns=1))
        run = self.make_run()
        with self.assertRaises(RunAborted):
            await loop.run(run, "loop forever", "sys")
        self.assertEqual(run.status, RunStatus.ABORTED)

    async def test_repeated_denial_aborts(self):
        """同一被拒调用重复 3 次 → 死循环中止。"""
        model = MockModel([
            [("run_shell", {"command": "sudo rm -rf /"})],
            [("run_shell", {"command": "sudo rm -rf /"})],
            [("run_shell", {"command": "sudo rm -rf /"})],
            "done",
        ])
        # 要 3 次拒绝才触发 MAX_DENIALS，预算必须显式给够
        # （不依赖 RunConfig() 的默认 max_turns —— 默认值是可调的）
        loop = self.make_loop(model, mode="bypassPermissions",
                              rules=[PermissionRule("run_shell", "deny", "sudo *")],
                              run_config=RunConfig(max_turns=20))
        run = self.make_run()
        with self.assertRaises(RunAborted) as cm:
            await loop.run(run, "sudo", "sys")
        self.assertIn("repeated denials", str(cm.exception))
        self.assertEqual(run.status, RunStatus.ABORTED)


if __name__ == "__main__":
    unittest.main()


class TestFullStack(unittest.IsolatedAsyncioTestCase):
    """全栈串联：AgentLoop + ContextAssembler + JsonlRecorder。"""

    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.work = Path(self.tmp) / "task"
        self.work.mkdir()
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)
        self.executor = ToolExecutor(self.registry)

    async def test_loop_with_assembler_and_recorder(self):
        from mini_claude.context.assembler import ContextAssembler
        from mini_claude.observability.recorder import JsonlRecorder
        from mini_claude.core.protocols import ContextItem, ContextSource

        class FakeSource(ContextSource):
            async def collect(self, task, history):
                return [ContextItem(kind="skill", text="Follow repo conventions.")]

        recorder = JsonlRecorder(runs_dir=self.tmp)
        assembler = ContextAssembler()
        assembler.add_source(FakeSource())

        policy = DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS)
        model = MockModel([
            [("run_shell", {"command": "echo hi"})],
            "done",
        ])
        loop = AgentLoop(
            model=model, registry=self.registry, executor=self.executor,
            policy=policy, approval=AutoApprove(), tool_names=TOOL_NAMES,
            session_factory=SessionManager,
            run_config=RunConfig(), event_sink=recorder, assembler=assembler,
        )
        run = Run(run_id="fullstack1", task="say hi", cwd=self.work)
        final = await loop.run(run, "say hi", "You are a coding agent.")
        self.assertEqual(final.content, "done")
        # 事件已落盘
        path = recorder.path_for("fullstack1")
        self.assertTrue(path.exists())
        lines = [l for l in path.read_text().strip().split("\n") if l]
        self.assertGreaterEqual(len(lines), 5)  # RunStarted + Model* + Tool* + RunCompleted


class TestSessionReuse(unittest.IsolatedAsyncioTestCase):
    """REPL 多轮对话：复用 session 保持上下文。"""

    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.work = Path(self.tmp) / "task"
        self.work.mkdir()
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)
        self.executor = ToolExecutor(self.registry)

    async def test_multiturn_keeps_history(self):
        policy = DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS)
        model = MockModel([
            "收到：我叫小明",
            "你叫小明",     # 第二轮依赖第一轮历史
        ])
        loop = AgentLoop(
            model=model, registry=self.registry, executor=self.executor,
            policy=policy, approval=AutoApprove(), tool_names=TOOL_NAMES,
            session_factory=SessionManager,
            run_config=RunConfig(),
        )
        session = SessionManager("You are a coding agent.")
        r1 = Run(run_id="r1", task="我叫小明，记住", cwd=self.work)
        await loop.run(r1, "我叫小明，记住", "You are a coding agent.", session=session)
        r2 = Run(run_id="r2", task="我叫什么？", cwd=self.work)
        final = await loop.run(r2, "我叫什么？", "You are a coding agent.", session=session)

        # 第二轮发给模型的历史里包含第一轮内容（跨轮记忆）
        sent_history = [m for m in session.history]
        self.assertEqual(final.content, "你叫小明")
        self.assertGreaterEqual(len(sent_history), 4)  # system + user + assistant + user
        texts = " ".join(m.content for m in sent_history if isinstance(m.content, str))
        self.assertIn("我叫小明", texts)


class TestSessionIndependent(unittest.IsolatedAsyncioTestCase):
    """benchmark：不传 session → 每任务独立历史。"""

    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.work = Path(self.tmp) / "task"
        self.work.mkdir()
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)
        self.executor = ToolExecutor(self.registry)

    async def test_fresh_session_per_run(self):
        policy = DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS)
        model = MockModel(["done1", "done2"])
        loop = AgentLoop(
            model=model, registry=self.registry, executor=self.executor,
            policy=policy, approval=AutoApprove(), tool_names=TOOL_NAMES,
            session_factory=SessionManager,
            run_config=RunConfig(),
        )
        r1 = Run(run_id="r1", task="t1", cwd=self.work)
        await loop.run(r1, "t1", "sys")
        r2 = Run(run_id="r2", task="t2", cwd=self.work)
        await loop.run(r2, "t2", "sys")
        hist2 = list(loop.session.history)
        texts2 = " ".join(m.content for m in hist2 if isinstance(m.content, str))
        # 第二轮是全新会话：没有第一轮的 t1 内容，只有本轮 t2
        self.assertNotIn("t1", texts2)
        self.assertIn("t2", texts2)
