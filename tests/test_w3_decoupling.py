"""W3-T2 + W4-T2：切断 tools / context / session 三者的 peer 依赖边。

背景（B3）三条边：
1. `tools/builtin/memory.py` → `context.memory.append_memory`
2. `context/skill_source.py` → `tools.builtin.skill.SkillLibrary`
3. `context/archiver.py` → `session.store`（消息序列化）→ W4-T2 搬去 `core/serialization.py`
三条边都是 peer 依赖，两边都不能被单独 import / 单独测试，分层变成"看起来分层"。

解法：
- memory：tools 侧改为注入回调 `MemoryWriter`（工厂必填，上级入口可省 → 省则**不注册**该工具）
- skill：context 侧只依赖 `SkillCatalog` 协议（实现由 bootstrap 注入）
- 序列化：下沉 `core/serialization.py`，`context` / `session` 都只依赖 core（W4）

本文件把规矩固化：① AST 断言三条边都不存在；② 两侧各自能被独立构造。
"""
from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.context.memory import append_memory
from mini_claude.context.skill_source import SkillSource
from mini_claude.core.protocols import ToolContext
from mini_claude.tools.builtin import create_builtin_tools, register_builtin_tools
from mini_claude.tools.builtin.memory import make_write_memory_tool
from mini_claude.tools.registry import ToolRegistry
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter

PKG = Path(__file__).resolve().parent.parent / "mini_claude"


def _imports_of(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append("." * (node.level or 0) + (node.module or ""))
    return mods


def _hits(package: str, forbidden: str) -> list[tuple[str, str]]:
    """package 目录下所有 .py 里命中 forbidden 顶层模块的 (文件, import)。"""
    found: list[tuple[str, str]] = []
    for path in sorted((PKG / package).rglob("*.py")):
        for mod in _imports_of(path):
            head = mod.lstrip(".").replace("mini_claude.", "").split(".")[0]
            if head == forbidden:
                found.append((str(path.relative_to(PKG)), mod))
    return found


class TestDependencyDirection(unittest.TestCase):
    def test_tools_does_not_import_context(self):
        self.assertEqual(_hits("tools", "context"), [])

    def test_context_does_not_import_tools(self):
        self.assertEqual(_hits("context", "tools"), [])

    def test_context_does_not_import_session(self):
        """W4-T2：归档序列化改走 core，context 不再依赖 session。"""
        self.assertEqual(_hits("context", "session"), [])

    def test_session_does_not_import_context(self):
        self.assertEqual(_hits("session", "context"), [])

    def test_session_does_not_import_tools(self):
        self.assertEqual(_hits("session", "tools"), [])


class TestSerializationLivesInCore(unittest.TestCase):
    """W4-T2：消息序列化的唯一实现在 core；session 只 re-export。"""

    def test_core_roundtrip(self):
        from mini_claude.core.messages import (
            AssistantMessage, SystemMessage, ToolCall, ToolMessage, UserMessage,
        )
        from mini_claude.core.serialization import message_from_dict, message_to_dict

        cases = [
            SystemMessage(content="sys"),
            UserMessage(content="hi"),
            AssistantMessage(content=None, tool_calls=[ToolCall(id="t1", name="read_file", arguments={"file_path": "a.py"})]),
            AssistantMessage(content="done"),
            ToolMessage(tool_call_id="t1", content="文件内容"),
        ]
        for m in cases:
            self.assertEqual(message_to_dict(message_from_dict(message_to_dict(m))), message_to_dict(m))

    def test_session_store_reexports(self):
        from mini_claude.core.serialization import message_to_dict as core_to_dict
        from mini_claude.session.store import message_to_dict as store_to_dict

        self.assertIs(store_to_dict, core_to_dict)


class TestMemoryWriterInjection(unittest.IsolatedAsyncioTestCase):
    def test_factory_requires_writer(self):
        """必填：不给 writer 就是构造期错误，而不是运行期才发现（fail-fast）。"""
        with self.assertRaises(TypeError):
            make_write_memory_tool()  # type: ignore[call-arg]

    async def test_injected_writer_is_used(self):
        seen: list[tuple] = []

        def _fake_writer(content: str, topic, cwd) -> str:
            seen.append((content, topic, cwd))
            return "saved"

        tool = make_write_memory_tool(_fake_writer)
        result = await tool.run({"content": "记住 X", "topic": "t1"}, ToolContext(cwd="/x"))
        self.assertTrue(result.ok)
        self.assertEqual(result.output, "saved")
        self.assertEqual(seen, [("记住 X", "t1", "/x")])

    async def test_writer_error_becomes_readable_tool_error(self):
        def _boom(content, topic, cwd) -> str:
            raise OSError("disk full")

        tool = make_write_memory_tool(_boom)
        result = await tool.run({"content": "x"}, ToolContext(cwd="/x"))
        self.assertFalse(result.ok)
        self.assertIn("disk full", result.output)

    async def test_blank_content_is_rejected_without_calling_writer(self):
        def _writer(content, topic, cwd) -> str:
            raise AssertionError("writer 不该被调用")

        tool = make_write_memory_tool(_writer)
        result = await tool.run({"content": "   "}, ToolContext(cwd="/x"))
        self.assertFalse(result.ok)
        self.assertIn("content is required", result.output)


class TestBuiltinToolSetWithoutWriter(unittest.TestCase):
    def test_no_writer_means_tool_not_registered(self):
        """便利入口不传 writer → 不注册 write_memory（而不是注册一个必定报错的工具）。"""
        names = {t.name for t in create_builtin_tools()}
        self.assertNotIn("write_memory", names)
        self.assertIn("read_file", names)   # 其他工具不受影响

        reg = ToolRegistry()
        register_builtin_tools(reg)
        self.assertIsNone(reg.get("write_memory"))

    def test_writer_wires_tool_up(self):
        names = {t.name for t in create_builtin_tools(memory_writer=append_memory)}
        self.assertIn("write_memory", names)

    def test_bootstrap_registers_write_memory(self):
        """生产装配路径必须接上 writer，否则用户会静默失去 write_memory。"""
        config = AgentConfig(
            model=ModelConfig(name="mock", api_key="test-key"),
            system_prompt="s",
            tools=["read_file", "write_memory"],
        )
        loop = create_agent(
            config=config,
            run_config=RunConfig(),
            approval=AutoApproveHandler(),
            presenter=NullPresenter(),
        )
        self.assertIsNotNone(loop._registry.get("write_memory"))


class TestSkillCatalogProtocol(unittest.IsolatedAsyncioTestCase):
    async def test_source_works_with_any_catalog(self):
        """只要满足 as_context_item_text() 就能用 —— 不需要 SkillLibrary 实例。"""
        class _FakeCatalog:
            def as_context_item_text(self) -> str | None:
                return "# Skills\n- docx: 处理 Word 文档"

        source = SkillSource(_FakeCatalog())
        items = await source.collect("task", [])
        self.assertEqual(len(items), 1)
        self.assertIn("docx", items[0].text)

    async def test_empty_catalog_yields_nothing(self):
        class _EmptyCatalog:
            def as_context_item_text(self) -> str | None:
                return None

        self.assertEqual(await SkillSource(_EmptyCatalog()).collect("t", []), [])

    async def test_real_library_still_works(self):
        """SkillLibrary 结构化满足协议（不继承、不改动）。"""
        from mini_claude.tools.builtin.skill import SkillLibrary

        tmp = Path(tempfile.mkdtemp())
        skill_dir = tmp / "docx"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: docx\ndescription: 处理 Word\n---\n正文\n", encoding="utf-8"
        )
        source = SkillSource(SkillLibrary(dirs=[tmp]))
        items = await source.collect("t", [])
        self.assertEqual(len(items), 1)
        self.assertIn("docx", items[0].text)


if __name__ == "__main__":
    unittest.main()
