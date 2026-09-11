"""L2 真流式测试：on_delta 回调 + loop delta_sink 集成 + 回归。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mini_claude.config.run import RunConfig
from mini_claude.core.protocols import Delta
from mini_claude.core.run import Run
from mini_claude.models.mock import MockModel
from mini_claude.models.openai import _accumulate_stream
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry

CAPS = {
    "read_file": ToolCapabilities(read_only=True, plan_safe=True),
    "write_file": ToolCapabilities(plan_safe=True),
    "edit_file": ToolCapabilities(plan_safe=True),
    "run_shell": ToolCapabilities(),
    "grep_search": ToolCapabilities(read_only=True, plan_safe=True),
    "list_files": ToolCapabilities(read_only=True, plan_safe=True),
}
TOOL_NAMES = list(CAPS)


class AutoApprove:
    async def ask(self, d, t, a):
        return True


def _chunk(content=None, finish=None, tool_calls=None):
    """构造一个 fake OpenAI chunk（delta 是对象，对齐真实 SDK 结构）。"""
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(delta=delta, finish_reason=finish)
    return SimpleNamespace(choices=[choice], usage=None)


def _tc(index, arguments, tid=None, name=None):
    """构造一个 fake tool_call delta 项（function 是对象，对齐真实 SDK）。"""
    return SimpleNamespace(
        index=index,
        id=tid,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _usage_chunk(prompt=10, completion=5):
    return SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, total_tokens=15),
    )


class TestAccumulateStreamDeltas(unittest.IsolatedAsyncioTestCase):
    async def test_on_delta_receives_text_increments(self):
        async def stream():
            yield _chunk(content="你好")
            yield _chunk(content="，世界")
            yield _chunk(finish="stop")
            yield _usage_chunk()

        deltas: list[str] = []
        resp = await _accumulate_stream(stream(), on_delta=lambda d: deltas.append(d.text))
        self.assertEqual(deltas, ["你好", "，世界"])          # 增量逐块回调
        self.assertEqual(resp.content, "你好，世界")          # 累加成完整
        self.assertEqual(resp.usage.total_tokens, 15)

    async def test_on_delta_none_keeps_silent(self):
        async def stream():
            yield _chunk(content="静默")
            yield _chunk(finish="stop")

        resp = await _accumulate_stream(stream(), on_delta=None)
        self.assertEqual(resp.content, "静默")

    async def test_tool_call_deltas_not_callback(self):
        async def stream():
            yield _chunk(tool_calls=[_tc(0, '{"com', tid="t1", name="run_shell")])
            yield _chunk(tool_calls=[_tc(0, 'mand":"echo hi"}')])
            yield _chunk(finish="tool_calls")

        deltas: list[str] = []
        resp = await _accumulate_stream(stream(), on_delta=lambda d: deltas.append(d.text))
        self.assertEqual(deltas, [])                          # 工具分片不进 delta
        self.assertEqual(len(resp.tool_calls), 1)             # 但完整参数已攒好
        self.assertEqual(resp.tool_calls[0].arguments["command"], "echo hi")


class TestLoopStreaming(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.work = Path(self.tmp) / "task"
        self.work.mkdir()
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)
        self.executor = ToolExecutor(self.registry)

    def make_loop(self, model, deltas, streaming=True):
        policy = DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS)
        return AgentLoop(
            model=model, registry=self.registry, executor=self.executor,
            policy=policy, approval=AutoApprove(), tool_names=TOOL_NAMES,
            session_factory=SessionManager,
            run_config=RunConfig(),
            delta_sink=deltas.append if streaming else None,
        )

    async def test_stream_deltas_received_and_complete(self):
        deltas: list[Delta] = []
        model = MockModel(["流式内容测试"])
        loop = self.make_loop(model, deltas)
        final = await loop.run(Run(run_id="s1", task="t", cwd=self.work), "t", "sys")
        joined = "".join(d.text or "" for d in deltas)
        self.assertEqual(joined, "流式内容测试")               # delta 拼接 = 完整内容
        self.assertEqual(final.content, "流式内容测试")         # loop 仍拿到完整结果

    async def test_no_delta_sink_uses_complete_path(self):
        model = MockModel(["无流式路径"])
        loop = self.make_loop(model, None, streaming=False)
        final = await loop.run(Run(run_id="s2", task="t", cwd=self.work), "t", "sys")
        self.assertEqual(final.content, "无流式路径")

    async def test_stream_with_tool_round(self):
        deltas: list[Delta] = []
        model = MockModel([[("run_shell", {"command": "echo hi"})], "完成"])
        loop = self.make_loop(model, deltas)
        final = await loop.run(Run(run_id="s3", task="t", cwd=self.work), "t", "sys")
        self.assertEqual(final.content, "完成")
        self.assertEqual("".join(d.text or "" for d in deltas), "完成")  # 工具回合无文本，最终回答走 delta


if __name__ == "__main__":
    unittest.main()
