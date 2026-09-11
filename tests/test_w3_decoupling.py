"""W3-T2：切断 tools ↔ context 两条 peer 依赖边。

背景（B3）：`tools/builtin/memory.py` → `context.memory.append_memory`，
`context/skill_source.py` → `tools.builtin.skill.SkillLibrary`。两条边互为 peer 依赖，
两边都不能被单独 import / 单独测试，分层变成"看起来分层"。

解法（design.md 3.2 / 3.3）：
- memory：tools 侧改为注入回调 `MemoryWriter`（工厂必填，上级入口可省 → 省则**不注册**该工具）
- skill：context 侧只依赖 `SkillCatalog` 协议（实现由 bootstrap 注入）

本文件把两条规矩固化：① AST 断言两条边都不存在；② 两侧各自能被独立构造。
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
