"""bootstrap 测试：composition root 用 MockModel 端到端跑通。"""
import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.agent_factory import (
    _build_assembler,
    _pinned_tool_names,
    create_agent,
)
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.core.run import Run
from mini_claude.models.mock import MockModel
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities
from mini_claude.tools.registry import ToolRegistry


class TestPinnedTools(unittest.TestCase):
    """W4b-T3：`pinned` 能力标志 → 压缩层（context 不认识 tools，只收一组名字）。"""

    def make_registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(BuiltinTool(
            name="todo_write", description="", input_schema={},
            capabilities=ToolCapabilities(pinned=True), _run=None,
        ))
        reg.register(BuiltinTool(
            name="read_file", description="", input_schema={},
            capabilities=ToolCapabilities(read_only=True), _run=None,
        ))
        return reg

    def test_只收集声明了_pinned_的工具(self):
        self.assertEqual(_pinned_tool_names(self.make_registry()), frozenset({"todo_write"}))
        self.assertEqual(_pinned_tool_names(None), frozenset())

    def test_装配时传给_assembler(self):
        asm = _build_assembler(RunConfig(), registry=self.make_registry())
        self.assertEqual(asm._pinned_tools, frozenset({"todo_write"}))


class TestBootstrap(unittest.IsolatedAsyncioTestCase):
    async def test_create_agent_end_to_end_with_mock(self):
        tmp = tempfile.mkdtemp()
        work = Path(tmp) / "task"
        work.mkdir()
        config = AgentConfig(
            model=ModelConfig(name="mock"),
            system_prompt="You are a coding agent.",
            tools=["read_file", "write_file", "run_shell"],
            permission_mode="bypassPermissions",
        )
        model = MockModel([
            [("write_file", {"file_path": "a.py", "content": "print(1)\n"})],
            "done",
        ])
        loop = create_agent(
            config=config,
            run_config=RunConfig(max_turns=10),
            approval=AutoApproveHandler(),
            presenter=NullPresenter(),
            model=model,  # 测试注入 MockModel
        )
        run = Run(run_id="boot1", task="write a.py", cwd=work)
        final = await loop.run(run, "write a.py", config.system_prompt)
        self.assertEqual(final.content, "done")
        self.assertTrue((work / "a.py").exists())
        self.assertEqual(run.status.value, "completed")

    def test_create_agent_defaults(self):
        # 只构造 provider，不发请求；key 显式给，不吃环境变量
        config = AgentConfig(
            model=ModelConfig(name="gpt-4o", api_key="test-key"),
            system_prompt="s", tools=["run_shell"],
        )
        loop = create_agent(config=config, run_config=RunConfig(), approval=AutoApproveHandler(), presenter=NullPresenter())
        self.assertIsNotNone(loop)
        names = {t.name for t in loop._registry.list_enabled(config.tools)}
        self.assertEqual(names, {"run_shell"})

    def test_state_factory_injected(self):
        """composition root 必须注入压缩状态工厂（loop 只认不透明对象）。"""
        from mini_claude.context.state import CompressionState

        config = AgentConfig(
            model=ModelConfig(name="gpt-4o", api_key="test-key"),
            system_prompt="s", tools=["run_shell"],
        )
        loop = create_agent(config=config, run_config=RunConfig(), approval=AutoApproveHandler(), presenter=NullPresenter())
        self.assertIsInstance(loop._state_factory(), CompressionState)

    def test_compress_observers_registered(self):
        """composition root 把压缩观察者接到 assembler 上（W4-T6）。"""
        class Obs:
            async def after_compress(self, event):
                return []

        obs = Obs()
        config = AgentConfig(
            model=ModelConfig(name="gpt-4o", api_key="test-key"),
            system_prompt="s", tools=["run_shell"],
        )
        loop = create_agent(
            config=config, run_config=RunConfig(), approval=AutoApproveHandler(),
            presenter=NullPresenter(), compress_observers=[obs],
        )
        self.assertIn(obs, loop._assembler._compress_observers)

    def test_provider_requires_api_key(self):
        """缺少 api_key 时明确报错，而不是让 SDK 回落读环境变量。"""
        import os

        from mini_claude.models.openai import OpenAIModelProvider
        os.environ["OPENAI_API_KEY"] = "env-key-should-be-ignored"
        try:
            with self.assertRaises(ValueError) as ctx:
                OpenAIModelProvider(ModelConfig(name="gpt-4o"))
            self.assertIn("api_key", str(ctx.exception))
        finally:
            os.environ.pop("OPENAI_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
