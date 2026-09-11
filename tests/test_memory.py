"""极简 memory 测试：注入 / 写入 / 同 topic 覆盖（冲突）/ 大小保护 / 工具。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.context.memory import MemorySource, append_memory
from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.tools.builtin.memory import make_write_memory_tool


class TestMemorySource(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()

    async def test_no_memory_file_returns_empty(self):
        src = MemorySource(cwd=self.tmp)
        self.assertEqual(await src.collect("t", []), [])

    async def test_injects_memory_file(self):
        (Path(self.tmp) / ".mini_claude").mkdir()
        (Path(self.tmp) / ".mini_claude" / "memory.md").write_text(
            "# Memory\n\n## 2026-08-31\n- [tech_stack] Java\n"
        )
        src = MemorySource(cwd=self.tmp)
        items = await src.collect("t", [])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].kind, "memory")
        self.assertIn("Java", items[0].text)

    async def test_truncates_oversized_memory(self):
        (Path(self.tmp) / ".mini_claude").mkdir()
        big = "\n".join(f"- line{i} " + "x" * 50 for i in range(300))  # 300 行
        (Path(self.tmp) / ".mini_claude" / "memory.md").write_text(big)
        src = MemorySource(cwd=self.tmp)
        items = await src.collect("t", [])
        self.assertIn("truncated", items[0].text)
        self.assertLessEqual(len(items[0].text.splitlines()), 205)


class TestAppendMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_append_creates_file(self):
        summary = append_memory("用 Java 写", cwd=self.tmp)
        self.assertIn("Java", summary)
        path = Path(self.tmp) / ".mini_claude" / "memory.md"
        self.assertTrue(path.exists())
        self.assertIn("Java", path.read_text())

    def test_same_topic_overwrites(self):
        """冲突：tech_stack Python → Java，同 topic 覆盖，不并存。"""
        append_memory("Python", topic="tech_stack", cwd=self.tmp)
        append_memory("Java", topic="tech_stack", cwd=self.tmp)
        text = (Path(self.tmp) / ".mini_claude" / "memory.md").read_text()
        self.assertIn("Java", text)
        self.assertNotIn("Python", text)      # 冲突解决：旧值被覆盖

    def test_different_topics_coexist(self):
        append_memory("Java", topic="tech_stack", cwd=self.tmp)
        append_memory("AI-Paper-agent", topic="project_name", cwd=self.tmp)
        text = (Path(self.tmp) / ".mini_claude" / "memory.md").read_text()
        self.assertIn("Java", text)
        self.assertIn("AI-Paper-agent", text)

    def test_exact_duplicate_skipped(self):
        append_memory("记住 X", cwd=self.tmp)
        summary = append_memory("记住 X", cwd=self.tmp)
        self.assertIn("duplicate", summary)
        text = (Path(self.tmp) / ".mini_claude" / "memory.md").read_text()
        self.assertEqual(text.count("记住 X"), 1)


class TestWriteMemoryTool(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.tool = make_write_memory_tool(append_memory)
        self.ctx = ToolContext(cwd=self.tmp)

    async def test_writes_memory(self):
        r = await self.tool.run({"content": "项目名 AI-Paper-agent", "topic": "project_name"}, self.ctx)
        self.assertTrue(r.ok)
        text = (Path(self.tmp) / ".mini_claude" / "memory.md").read_text()
        self.assertIn("AI-Paper-agent", text)

    async def test_requires_content(self):
        r = await self.tool.run({"content": "  "}, self.ctx)
        self.assertFalse(r.ok)
        self.assertIn("content is required", r.output)


class TestWriteMemoryCapability(unittest.TestCase):
    def test_write_memory_read_only(self):
        """write_memory 是 agent 自工作记忆 → 只读放行，default 模式不弹权限。"""
        from mini_claude.tools.builtin.memory import make_write_memory_tool
        tool = make_write_memory_tool(append_memory)
        self.assertTrue(tool.capabilities.read_only)
        self.assertTrue(tool.capabilities.plan_safe)


if __name__ == "__main__":
    unittest.main()
