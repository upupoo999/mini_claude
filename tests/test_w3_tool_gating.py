"""W3-T1：启用清单必须在「执行层」生效，而不是只过滤展示。

背景（W3 实测确认）：`loop.run()` 用 `list_enabled()` 决定**展示**哪些工具，
`_prepare_tool_call()` 却用 `registry.get(name)` 决定**执行**哪个工具 —— 两个集合不同源。
结果：把清单设成只有 `read_file`，模型发出 `run_shell` 时命令**仍然真的执行**。

本文件把这个洞固化成测试：
1. 清单外的工具调用 → 不执行、不审批，而是回填可读错误让模型自我纠正
2. 「清单外」与「未注册」是两种语义，不能混
3. 空清单不崩
4. MCP 运行期注册的工具走公开 API（`add_tool`）后能被执行
"""
from __future__ import annotations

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
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry


class _SpyExecutor:
    """包住真实 executor，记录每次 execute 调用 —— 断言「零调用」比造文件更硬。"""

    def __init__(self, inner: ToolExecutor) -> None:
        self._inner = inner
        self.calls: list[tuple[str, dict]] = []

    async def execute(self, name: str, args: dict, ctx: ToolContext) -> ToolResult:
        self.calls.append((name, args))
        return await self._inner.execute(name, args, ctx)


class _SpyApproval:
    """记录是否被问过（清单外工具不该进审批流程）。"""

    def __init__(self, allow: bool = True) -> None:
        self.calls = 0
        self._allow = allow
        self.last_note = ""

    async def ask(self, decision, tool, args) -> bool:
        self.calls += 1
        return self._allow


def _make_custom_tool(name: str, output: str = "custom ok") -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output=output)

    return BuiltinTool(
        name=name,
        description="test tool",
        input_schema={"type": "object", "properties": {}},
        capabilities=ToolCapabilities(read_only=True),
        _run=_run,
    )


class _LoopCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)

    def make_loop(
        self,
        tool_names: list[str],
        script: list,
        approval=None,
        mode: str = "default",
    ) -> tuple[AgentLoop, _SpyExecutor]:
        executor = _SpyExecutor(ToolExecutor(self.registry))
        loop = AgentLoop(
            model=MockModel(script),
            registry=self.registry,
            executor=executor,
            policy=DefaultPermissionPolicy(
                mode=mode, capabilities=self.registry.capabilities()
            ),
            approval=approval or _SpyApproval(),
            session_factory=SessionManager,
            tool_names=tool_names,
            run_config=RunConfig(max_turns=5),
        )
        return loop, executor

    def tool_results(self, loop: AgentLoop) -> list[str]:
        return [
            m.content
            for m in loop.session.history
            if getattr(m, "tool_call_id", None)
        ]


class TestEnabledListIsAuthoritative(_LoopCase):
    async def test_unlisted_tool_is_not_executed(self):
        """核心用例：只给 read_file，模型发 run_shell —— 命令绝不能执行。"""
        loop, executor = self.make_loop(
            ["read_file"],
            [[("run_shell", {"command": "touch pwned.txt"})], "done"],
        )
        run = Run(run_id="g1", task="t", cwd=Path(self.tmp))
        final = await loop.run(run, "t", "s")

        self.assertEqual(final.content, "done")          # Run 未中止，模型可自我纠正
        self.assertEqual(executor.calls, [])             # 关键断言：执行层零调用
        self.assertFalse((Path(self.tmp) / "pwned.txt").exists())

    async def test_error_result_is_readable_and_lists_available(self):
        loop, _ = self.make_loop(
            ["read_file", "grep_search"],
            [[("run_shell", {"command": "echo hi"})], "ok"],
        )
        run = Run(run_id="g2", task="t", cwd=Path(self.tmp))
        await loop.run(run, "t", "s")

        results = self.tool_results(loop)
        self.assertEqual(len(results), 1)
        self.assertIn("not enabled", results[0])
        self.assertIn("run_shell", results[0])
        self.assertIn("available: read_file, grep_search", results[0])

    async def test_unlisted_tool_does_not_reach_approval(self):
        approval = _SpyApproval()
        loop, executor = self.make_loop(
            ["read_file"],
            [[("run_shell", {"command": "rm -rf x"})], "ok"],
            approval=approval,
        )
        run = Run(run_id="g3", task="t", cwd=Path(self.tmp))
        await loop.run(run, "t", "s")

        self.assertEqual(approval.calls, 0)   # 未启用的工具不该弹审批
        self.assertEqual(executor.calls, [])

    async def test_unregistered_tool_keeps_unknown_semantics(self):
        """清单内有名字、但 registry 里没有 → 仍是 Unknown tool（与 not enabled 区分）。"""
        loop, executor = self.make_loop(
            ["ghost_tool"],
            [[("ghost_tool", {})], "ok"],
        )
        run = Run(run_id="g4", task="t", cwd=Path(self.tmp))
        await loop.run(run, "t", "s")

        results = self.tool_results(loop)
        self.assertIn("Unknown tool", results[0])
        self.assertNotIn("not enabled", results[0])
        self.assertEqual(executor.calls, [])

    async def test_empty_list_blocks_everything(self):
        loop, executor = self.make_loop([], [[("read_file", {"file_path": "x"})], "ok"])
        run = Run(run_id="g5", task="t", cwd=Path(self.tmp))
        await loop.run(run, "t", "s")

        results = self.tool_results(loop)
        self.assertIn("not enabled", results[0])
        self.assertIn("(none)", results[0])
        self.assertEqual(executor.calls, [])

    async def test_enabled_tool_still_runs(self):
        loop, executor = self.make_loop(
            ["read_file"],
            [[("read_file", {"file_path": "missing.txt"})], "ok"],
        )
        run = Run(run_id="g6", task="t", cwd=Path(self.tmp))
        await loop.run(run, "t", "s")

        self.assertEqual([c[0] for c in executor.calls], ["read_file"])


class TestRuntimeToolRegistration(_LoopCase):
    """MCP 运行期注册必须走公开 API（此前是 loop._registry / loop._tool_names 私有访问）。"""

    async def test_add_tool_registers_and_enables(self):
        loop, _ = self.make_loop(["read_file"], ["done"], mode="bypassPermissions")
        self.assertNotIn("custom_tool", loop._enabled)

        loop.add_tool(_make_custom_tool("custom_tool"))

        self.assertIn("custom_tool", loop._enabled)
        self.assertIsNotNone(loop._registry.get("custom_tool"))
        self.assertIn("custom_tool", loop._tool_names)

    async def test_added_tool_is_executable(self):
        loop, executor = self.make_loop(["read_file"], ["done"], mode="bypassPermissions")
        loop.add_tool(_make_custom_tool("custom_tool", output="executed"))
        loop._model = MockModel([[("custom_tool", {})], "done"])

        run = Run(run_id="g7", task="t", cwd=Path(self.tmp))
        final = await loop.run(run, "t", "s")

        self.assertEqual(final.content, "done")
        self.assertEqual([c[0] for c in executor.calls], ["custom_tool"])

    async def test_catalog_without_register_fails_fast(self):
        class _ReadOnlyCatalog:
            def get(self, name):
                return None

            def list_enabled(self, names):
                return []

            def is_parallel_safe(self, name):
                return False

        loop, _ = self.make_loop(["read_file"], ["done"])
        loop._registry = _ReadOnlyCatalog()
        with self.assertRaises(TypeError):
            loop.add_tool(_make_custom_tool("custom_tool"))


if __name__ == "__main__":
    unittest.main()
