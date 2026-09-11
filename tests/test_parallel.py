"""受控并行测试：concurrency_safe 工具 gather 并行，run_shell/write 保持串行。

验证：
- 一轮多工具调用全部执行、结果按原始顺序回填（即使完成顺序不定）
- 只读并发工具确实并行（耗时 ≈ 单个，而非串行累加）
- run_shell 与只读混合时仍正确
"""
import asyncio
import tempfile
import time
import unittest
from pathlib import Path

from mini_claude.config.run import RunConfig
from mini_claude.core.messages import ToolMessage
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

CAPS = {
    "read_file": ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
    "write_file": ToolCapabilities(plan_safe=True),
    "edit_file": ToolCapabilities(plan_safe=True),
    "run_shell": ToolCapabilities(),
    "grep_search": ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
    "list_files": ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
}
TOOL_NAMES = list(CAPS)


class AutoApprove:
    async def ask(self, d, t, a):
        return True


def make_depth_tool(name: str, state: dict, delay: float = 0.15) -> BuiltinTool:
    """观测并发深度：进入 +1 / 退出 -1，峰值记录到 state['peak']。

    串行时峰值恒为 1；真并行时峰值 ≥ 2。比时间测量稳定（无负载波动）。
    """
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        state["depth"] += 1
        state["peak"] = max(state["peak"], state["depth"])
        await asyncio.sleep(delay)
        state["depth"] -= 1
        return ToolResult(ok=True, output=f"{name}:peak={state['peak']}")

    return BuiltinTool(
        name=name, description="", input_schema={},
        capabilities=ToolCapabilities(read_only=True, concurrency_safe=True),
        _run=_run,
    )


def make_slow_tool(name: str, delay: float) -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        await asyncio.sleep(delay)
        return ToolResult(ok=True, output=f"{name}:{delay}")

    return BuiltinTool(
        name=name, description="", input_schema={},
        capabilities=ToolCapabilities(read_only=True, concurrency_safe=True),
        _run=_run,
    )


class TestControlledParallelism(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.work = Path(self.tmp) / "task"
        self.work.mkdir()
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)
        self.executor = ToolExecutor(self.registry)

    def make_loop(self, model, extra_tools=()):
        for t in extra_tools:
            self.registry.register(t)
        policy = DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS)
        return AgentLoop(
            model=model, registry=self.registry, executor=self.executor,
            policy=policy, approval=AutoApprove(), tool_names=TOOL_NAMES + [t.name for t in extra_tools],
            session_factory=SessionManager,
            run_config=RunConfig(),
        )

    def tool_outputs_in_order(self, loop):
        return [m.content for m in loop.session.history if isinstance(m, ToolMessage)]

    async def test_parallel_readonly_tools_actually_parallel(self):
        """两个只读工具真并行：并发深度峰值 ≥ 2（稳定，无负载波动）。"""
        state = {"depth": 0, "peak": 0}
        tool_a = make_depth_tool("depth_a", state)
        tool_b = make_depth_tool("depth_b", state)
        model = MockModel([[("depth_a", {}), ("depth_b", {})], "done"])
        loop = self.make_loop(model, extra_tools=[tool_a, tool_b])

        await loop.run(Run(run_id="p1", task="t", cwd=self.work), "t", "sys")

        outputs = self.tool_outputs_in_order(loop)
        self.assertEqual(len(outputs), 2)
        self.assertGreaterEqual(state["peak"], 2, "两个只读工具应同时运行（并发深度≥2）")
        self.assertIn("depth_a", outputs[0])
        self.assertIn("depth_b", outputs[1])

    async def test_result_order_follows_request_order(self):
        """完成顺序不定（快的在后请求），但回填顺序 = 请求顺序。"""
        slow_fast = make_slow_tool("slow_fast", 0.1)
        slow_slow = make_slow_tool("slow_slow", 0.3)
        # 请求顺序：慢的在前、快的在后 → 若按完成顺序会颠倒
        model = MockModel([[("slow_slow", {}), ("slow_fast", {})], "done"])
        loop = self.make_loop(model, extra_tools=[slow_fast, slow_slow])

        await loop.run(Run(run_id="p2", task="t", cwd=self.work), "t", "sys")

        outputs = self.tool_outputs_in_order(loop)
        self.assertEqual(outputs[0], "slow_slow:0.3")   # 请求顺序保持
        self.assertEqual(outputs[1], "slow_fast:0.1")

    async def test_mixed_parallel_and_serial(self):
        """只读工具并行 + run_shell 串行：一轮混合调用全部正确执行。"""
        (self.work / "a.py").write_text("x=1\n")
        (self.work / "b.py").write_text("y=2\n")
        model = MockModel([
            [("read_file", {"file_path": "a.py"}), ("run_shell", {"command": "echo S"}), ("read_file", {"file_path": "b.py"})],
            "done",
        ])
        loop = self.make_loop(model)

        await loop.run(Run(run_id="p3", task="t", cwd=self.work), "t", "sys")

        outputs = self.tool_outputs_in_order(loop)
        self.assertEqual(len(outputs), 3)
        self.assertIn("x=1", outputs[0])          # read a
        self.assertIn("S", outputs[1])            # run_shell
        self.assertIn("y=2", outputs[2])          # read b（顺序稳定）


if __name__ == "__main__":
    unittest.main()
