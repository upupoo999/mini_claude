"""W3-T4：工具级超时 —— 能力元数据声明 + executor 兜底。

设计要点（design.md 3.5）：
- 每个工具在 `ToolCapabilities.timeout_s` 声明自己的默认超时；`None` = 不设限（本地只读工具）
- 超时**不中止 Run**：返回 is_error 结果让模型换策略（换命令 / 加大 timeout / 换工具）
- MCP 远端工具必须有兜底值（远端可能永远不返回）
- 坑：`asyncio.TimeoutError` 在 3.11+ 就是内置 `TimeoutError`（`Exception` 子类），
  若不单独分支会被 `except Exception` 吞成不可读的 `ToolError: TimeoutError`
"""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.run import RunConfig
from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.core.run import Run
from mini_claude.models.mock import MockModel
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.builtin import make_bash_tool, register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.mcp.adapter import _capabilities
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry


class _Approval:
    last_note = ""

    async def ask(self, decision, tool, args) -> bool:
        return True


def _slow_tool(name: str, seconds: float, timeout_s: float | None, *, raises=None) -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        await asyncio.sleep(seconds)
        if raises is not None:
            raise raises
        return ToolResult(ok=True, output="finished")

    return BuiltinTool(
        name=name,
        description="slow test tool",
        input_schema={"type": "object", "properties": {}},
        capabilities=ToolCapabilities(read_only=True, timeout_s=timeout_s),
        _run=_run,
    )


class TestCapabilityField(unittest.TestCase):
    def test_default_is_none(self):
        self.assertIsNone(ToolCapabilities().timeout_s)

    def test_declarable(self):
        self.assertEqual(ToolCapabilities(timeout_s=1.5).timeout_s, 1.5)

    def test_run_shell_declares_outer_timeout(self):
        """run_shell 外层兜底 60s（内层 args.timeout 默认 30s，先触发 → 消息更精确）。"""
        tool = make_bash_tool()
        self.assertEqual(tool.capabilities.timeout_s, 60.0)

    def test_mcp_tools_always_have_timeout(self):
        """远端可能永不返回 → 无论只读与否都必须有兜底值。"""
        self.assertEqual(_capabilities(True).timeout_s, 60.0)
        self.assertEqual(_capabilities(False).timeout_s, 60.0)


class TestExecutorEnforcesTimeout(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.registry = ToolRegistry()
        self.executor = ToolExecutor(self.registry)
        self.ctx = ToolContext(cwd=tempfile.mkdtemp())

    async def test_timeout_returns_readable_error(self):
        self.registry.register(_slow_tool("slow", 1.0, 0.1))
        r = await self.executor.execute("slow", {}, self.ctx)

        self.assertFalse(r.ok)
        self.assertTrue(r.is_error)
        self.assertIn("slow", r.output)
        self.assertIn("timed out", r.output)
        self.assertIn("0.1s", r.output)
        self.assertNotIn("ToolError", r.output)   # 不能被 except Exception 吞成通用异常

    async def test_no_timeout_means_no_limit(self):
        self.registry.register(_slow_tool("patient", 0.2, None))
        r = await self.executor.execute("patient", {}, self.ctx)
        self.assertTrue(r.ok)
        self.assertEqual(r.output, "finished")

    async def test_generous_timeout_lets_tool_finish(self):
        self.registry.register(_slow_tool("quick", 0.05, 5.0))
        r = await self.executor.execute("quick", {}, self.ctx)
        self.assertTrue(r.ok)

    async def test_other_exceptions_still_become_tool_error(self):
        self.registry.register(_slow_tool("boom", 0.0, 5.0, raises=ValueError("bad arg")))
        r = await self.executor.execute("boom", {}, self.ctx)
        self.assertFalse(r.ok)
        self.assertIn("ToolError", r.output)
        self.assertIn("bad arg", r.output)

    async def test_cancelled_error_is_not_swallowed(self):
        """取消必须穿透（否则 ESC / 运行级超时会被 executor 吃掉）。"""
        self.registry.register(_slow_tool("hang", 5.0, None))
        task = asyncio.ensure_future(self.executor.execute("hang", {}, self.ctx))
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task


class TestRunContinuesAfterToolTimeout(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_does_not_abort_run(self):
        """工具超时是「一次工具调用的失败」，不是「整个 Run 的失败」。"""
        tmp = tempfile.mkdtemp()
        registry = ToolRegistry()
        registry.register(_slow_tool("slow", 1.0, 0.1))
        loop = AgentLoop(
            model=MockModel([[("slow", {})], "switched strategy"]),
            registry=registry,
            executor=ToolExecutor(registry),
            policy=DefaultPermissionPolicy(
                mode="bypassPermissions", capabilities=registry.capabilities()
            ),
            approval=_Approval(),
            session_factory=SessionManager,
            tool_names=["slow"],
            run_config=RunConfig(max_turns=5),
        )
        run = Run(run_id="t4", task="t", cwd=Path(tmp))
        final = await loop.run(run, "t", "s")

        self.assertEqual(final.content, "switched strategy")   # Run 继续到模型给出结论
        self.assertEqual(run.status.value, "completed")
        results = [m.content for m in loop.session.history if getattr(m, "tool_call_id", None)]
        self.assertEqual(len(results), 1)
        self.assertIn("timed out", results[0])                 # 模型能看到超时并换策略


if __name__ == "__main__":
    unittest.main()
