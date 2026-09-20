"""系统提示词测试：模块化拼接 + CLAUDE.md 动态注入。"""
import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.system_prompt import build_system_prompt
from mini_claude.context.claude_md import ClaudeMdSource
from mini_claude.core.protocols import ContextItem


class TestSystemPrompt(unittest.TestCase):
    def test_build_contains_all_modules(self):
        p = build_system_prompt()
        for module in ("# System Rules", "# Doing Tasks", "# Actions and Risk",
                       "# Using Your Tools", "# Tone and Style", "# Output Efficiency",
                       "# Environment"):
            self.assertIn(module, p)

    def test_key_rule_repeated_head_and_tail(self):
        """关键规则首尾重申（Claude Code 模式）：'不重试被拒调用'在 Intro 和 Output 各一次。"""
        p = build_system_prompt()
        self.assertGreaterEqual(p.count("do not re-attempt the exact same call"), 2)

    def test_parallel_tools_encouraged(self):
        p = build_system_prompt()
        self.assertIn("run in parallel", p)

    def test_extra_sections_appended(self):
        p = build_system_prompt(extra_sections=["# MCP\n- use mcp servers"])
        self.assertIn("# MCP", p)
        # 附加 section 追加在 Environment 之后（不干扰核心模块）
        self.assertGreater(p.index("# MCP"), p.index("# Environment"))

    def test_environment_switchable(self):
        p_on = build_system_prompt(include_environment=True)
        p_off = build_system_prompt(include_environment=False)
        self.assertIn("# Environment", p_on)
        self.assertNotIn("# Environment", p_off)


class TestPlanningSections(unittest.TestCase):
    """能力相关的提示词模块与启用清单联动（有工具才有引导）。"""

    def test_有_todo_write_才追加规划段(self):
        from mini_claude.bootstrap.system_prompt import planning_sections

        self.assertEqual(planning_sections(["read_file"]), [])
        self.assertEqual(planning_sections([]), [])
        self.assertEqual(planning_sections(None), [])
        sections = planning_sections(["read_file", "todo_write"])
        self.assertEqual(len(sections), 1)
        self.assertIn("todo_write", sections[0])

    def test_缺省提示词不含规划段(self):
        """默认提示词与"没启用待办"的构建结果一致 —— 不会有人以为模型默认就会记待办。"""
        from mini_claude.bootstrap.system_prompt import DEFAULT_SYSTEM_PROMPT, planning_sections

        self.assertEqual(build_system_prompt(extra_sections=planning_sections([])),
                         DEFAULT_SYSTEM_PROMPT)

    def test_frozenset_也能传(self):
        from mini_claude.bootstrap.system_prompt import planning_sections

        self.assertEqual(len(planning_sections(frozenset({"todo_write"}))), 1)


class TestClaudeMdSource(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.user_md = str(Path(self.tmp) / "user.md")   # 不存在 → 隔离用户级

    def test_default_user_md_is_mini_claude_home(self):
        """用户级指令默认读 ~/.mini_claude/CLAUDE.md（不是 ~/.claude/）。"""
        src = ClaudeMdSource(cwd=self.tmp)
        self.assertEqual(src._user_md, Path.home() / ".mini_claude" / "CLAUDE.md")

    async def test_injects_claude_md(self):
        (Path(self.tmp) / "CLAUDE.md").write_text("## 编码规范\n- 用 4 空格缩进\n")
        src = ClaudeMdSource(cwd=self.tmp, user_md=self.user_md)
        items = await src.collect("task", [])
        self.assertEqual(len(items), 1)
        self.assertIsInstance(items[0], ContextItem)
        self.assertIn("4 空格缩进", items[0].text)
        self.assertIn("Project instructions", items[0].text)
        self.assertEqual(items[0].kind, "memory")

    async def test_no_claude_md_returns_empty(self):
        src = ClaudeMdSource(cwd=self.tmp, user_md=self.user_md)
        items = await src.collect("task", [])
        self.assertEqual(items, [])

    async def test_user_and_project_merged(self):
        """用户级 + 项目级合并注入一次（用户先、项目后，带标签）。"""
        Path(self.user_md).write_text("全局规则：回复用中文")
        (Path(self.tmp) / "CLAUDE.md").write_text("项目规则：用 4 空格")
        src = ClaudeMdSource(cwd=self.tmp, user_md=self.user_md)
        items = await src.collect("task", [])
        self.assertEqual(len(items), 1)
        text = items[0].text
        self.assertIn("全局规则", text)
        self.assertIn("项目规则", text)
        self.assertLess(text.index("Global"), text.index("Project"))

    async def test_import_expands_referenced_file(self):
        """@./docs/style.md 引用被展开注入。"""
        docs = Path(self.tmp) / "docs"
        docs.mkdir()
        (docs / "style.md").write_text("- 函数要写 docstring")
        (Path(self.tmp) / "CLAUDE.md").write_text("## 规范\n@./docs/style.md\n- 缩进 4")
        src = ClaudeMdSource(cwd=self.tmp, user_md=self.user_md)
        items = await src.collect("task", [])
        self.assertIn("docstring", items[0].text)
        self.assertIn("缩进 4", items[0].text)

    async def test_import_cycle_guarded(self):
        """CLAUDE.md 引用自身 → 防环，不无限递归。"""
        (Path(self.tmp) / "CLAUDE.md").write_text("## 规范\n@./CLAUDE.md\n- 内容")
        src = ClaudeMdSource(cwd=self.tmp, user_md=self.user_md)
        items = await src.collect("task", [])
        self.assertEqual(len(items), 1)
        self.assertIn("内容", items[0].text)

    async def test_assembler_injects_after_system(self):
        """CLAUDE.md 通过 ContextAssembler 注入到 system 消息后（Memory 层）。"""
        from mini_claude.context.assembler import ContextAssembler
        from mini_claude.core.messages import SystemMessage, UserMessage

        (Path(self.tmp) / "CLAUDE.md").write_text("项目规范：不要动 tests/")
        assembler = ContextAssembler()
        assembler.add_source(ClaudeMdSource(cwd=self.tmp, user_md=self.user_md))
        history = [SystemMessage(content="You are Mini Claude."), UserMessage(content="hi")]
        assembled = await assembler.assemble(history, "task")
        self.assertIn("项目规范", assembled[0].content)
        self.assertEqual(assembled[1], history[1])


if __name__ == "__main__":
    unittest.main()
