"""Subagent —— 只读探索子 agent（上下文隔离 + 权限受限 + 进度）。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.bootstrap.system_prompt import DEFAULT_SYSTEM_PROMPT
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.core.protocols import ToolContext
from mini_claude.models.mock import MockModel
from mini_claude.runtime.subagent import (
    SUBAGENT_SYSTEM_PROMPT,
    SUBAGENT_TOOLS,
    _read_only_rules,
    run_subagent,
)
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.builtin.delegate import make_delegate_task_tool
from mini_claude.tools.permissions import DefaultPermissionPolicy
from mini_claude.tools.registry import ToolRegistry
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter


def _build_policy():
    reg = ToolRegistry()
    register_builtin_tools(reg)
    return DefaultPermissionPolicy(
        mode="dontAsk",
        rules=_read_only_rules(),
        capabilities={n: t.capabilities for n, t in reg._tools.items()},
    ), reg


class TestSubagentPolicy(unittest.TestCase):
    def setUp(self):
        self.policy, self.reg = _build_policy()

    def _check(self, tool_name: str, args: dict) -> str:
        tool = self.reg.get(tool_name)
        return self.policy.check(tool, args, cwd="/tmp").action

    def test_read_tools_allowed(self):
        self.assertEqual(self._check("read_file", {"file_path": "a.py"}), "allow")
        self.assertEqual(self._check("grep_search", {"pattern": "x"}), "allow")

    def test_readonly_shell_allowed(self):
        self.assertEqual(self._check("run_shell", {"command": "ls -la"}), "allow")
        self.assertEqual(self._check("run_shell", {"command": "cat a.py"}), "allow")
        self.assertEqual(self._check("run_shell", {"command": "ls"}), "allow")

    def test_mutating_shell_denied(self):
        self.assertEqual(self._check("run_shell", {"command": "rm -rf x"}), "deny")
        self.assertEqual(self._check("run_shell", {"command": "npm install"}), "deny")

    def test_write_denied(self):
        self.assertEqual(self._check("write_file", {"file_path": "a.py"}), "deny")
        self.assertEqual(self._check("edit_file", {"file_path": "a.py"}), "deny")


class TestDelegateTool(unittest.IsolatedAsyncioTestCase):
    async def test_delegate_returns_report(self):
        async def runner(task, cwd, on_progress=None):
            return f"REPORT:{task}"

        tool = make_delegate_task_tool(runner)
        r = await tool.run({"task": "explore auth"}, ToolContext(cwd="/tmp"))
        self.assertTrue(r.ok)
        self.assertEqual(r.output, "REPORT:explore auth")

    async def test_delegate_empty_task(self):
        tool = make_delegate_task_tool(lambda *a, **k: _unused())
        r = await tool.run({"task": "  "}, ToolContext(cwd="/tmp"))
        self.assertFalse(r.ok)

    def test_parallel_safe(self):
        reg = ToolRegistry()
        reg.register(make_delegate_task_tool(lambda *a, **k: _unused()))
        self.assertTrue(reg.is_parallel_safe("delegate_task"))

    async def test_agent_registers_delegate(self):
        config = AgentConfig(
            model=ModelConfig(name="mock"), system_prompt="s",
            tools=["delegate_task"], permission_mode="default",
        )
        loop = create_agent(
            config=config, run_config=RunConfig(),
            approval=AutoApproveHandler(), presenter=NullPresenter(),
            model=MockModel(["done"]),
        )
        self.assertIsNotNone(loop._registry.get("delegate_task"))
        self.assertTrue(loop._registry.is_parallel_safe("delegate_task"))


def _unused():
    raise AssertionError("should not be called")


class TestRunSubagent(unittest.IsolatedAsyncioTestCase):
    async def test_subagent_returns_report(self):
        model = MockModel([
            [("read_file", {"file_path": "nonexistent.py"})],
            "## Report\nfound nothing",
        ])
        report = await run_subagent(model, "explore", "/tmp", max_turns=5)
        self.assertIn("## Report", report)

    async def test_subagent_progress(self):
        model = MockModel([
            [("read_file", {"file_path": "a.py"})],
            [("grep_search", {"pattern": "x"})],
            "## Report\ndone",
        ])
        progress: list[tuple[int, int]] = []
        await run_subagent(model, "explore", "/tmp", max_turns=5,
                           on_progress=lambda d, t: progress.append((d, t)))
        self.assertEqual(progress[-1], (3, 5))
        self.assertEqual(len(progress), 3)

    async def test_subagent_stats_counted(self):
        """子 agent 的模型调用应计入 stats ledger（source=subagent）。"""
        from mini_claude.observability.stats import StatsLedger

        with tempfile.TemporaryDirectory() as tmp:
            ledger = StatsLedger(path=Path(tmp) / "s.jsonl", launch_id="s-sub")
            model = MockModel([
                [("read_file", {"file_path": "a.py"})],
                "## Report\nfound",
            ])
            await run_subagent(
                model, "explore", "/tmp", max_turns=5,
                ledger=ledger, model_name="mock",
            )
            s = ledger.summary()
            self.assertGreaterEqual(s["subagent_calls"], 1)
            self.assertGreaterEqual(s["subagent_tokens"], 1)
            self.assertGreaterEqual(s["total_tokens"], 1)

    def test_system_prompt_mentions_delegation(self):
        self.assertIn("delegate_task", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("read-only", SUBAGENT_SYSTEM_PROMPT)
        self.assertNotIn("delegate_task", SUBAGENT_TOOLS)  # 子 agent 无 delegate → 禁嵌套


if __name__ == "__main__":
    unittest.main()
