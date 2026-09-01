"""工具层集成测试：registry + executor + builtin（含 cwd 与读前检查）。"""
import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_claude.core.protocols import ToolContext
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.registry import ToolRegistry


class TestToolLayer(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.work = Path(self.tmp) / "workspace"
        self.work.mkdir()
        self.ctx = ToolContext(cwd=str(self.work))
        self.reg = ToolRegistry()
        register_builtin_tools(self.reg)
        self.ex = ToolExecutor(self.reg)

    async def test_registry_lookup_and_filter(self):
        self.assertIsNotNone(self.reg.get("read_file"))
        self.assertEqual(
            [t.name for t in self.reg.list_enabled(["read_file", "run_shell"])],
            ["read_file", "run_shell"],
        )

    async def test_write_read_roundtrip_relative_to_cwd(self):
        r = await self.ex.execute("write_file", {"file_path": "a.py", "content": "x = 1\n"}, self.ctx)
        self.assertTrue(r.ok, r.output)
        self.assertTrue((self.work / "a.py").exists())
        r = await self.ex.execute("read_file", {"file_path": "a.py"}, self.ctx)
        self.assertTrue(r.ok)
        self.assertIn("x = 1", r.output)

    async def test_bash_uses_run_workspace_cwd(self):
        r = await self.ex.execute("run_shell", {"command": "echo hello > f.txt"}, self.ctx)
        self.assertTrue(r.ok, r.output)
        self.assertEqual((self.work / "f.txt").read_text().strip(), "hello")
        self.assertFalse((Path.cwd() / "f.txt").exists(), "bash 必须跑在 Run 工作区")

    async def test_bash_failure_returns_exit_code_and_stderr(self):
        r = await self.ex.execute(
            "run_shell",
            {"command": "python3 -c 'import sys; print(\"oops\"); sys.exit(2)'"},
            self.ctx,
        )
        self.assertFalse(r.ok)
        self.assertIn("exit code 2", r.output)
        self.assertIn("oops", r.output)

    async def test_read_before_edit_guardrail(self):
        (self.work / "ext.py").write_text("x = 1\n")
        r = await self.ex.execute("edit_file", {"file_path": "ext.py", "old_string": "x = 1", "new_string": "x = 2"}, self.ctx)
        self.assertFalse(r.ok)
        self.assertIn("must read this file before editing", r.output)
        await self.ex.execute("read_file", {"file_path": "ext.py"}, self.ctx)
        r = await self.ex.execute("edit_file", {"file_path": "ext.py", "old_string": "x = 1", "new_string": "x = 2"}, self.ctx)
        self.assertTrue(r.ok)

    async def test_edit_after_write_allowed(self):
        await self.ex.execute("write_file", {"file_path": "a.py", "content": "x = 1\n"}, self.ctx)
        r = await self.ex.execute("edit_file", {"file_path": "a.py", "old_string": "x = 1", "new_string": "x = 9"}, self.ctx)
        self.assertTrue(r.ok)

    async def test_unknown_tool_returns_result_not_exception(self):
        r = await self.ex.execute("no_such_tool", {}, self.ctx)
        self.assertFalse(r.ok)
        self.assertIn("Unknown tool", r.output)

    async def test_grep_and_glob(self):
        await self.ex.execute("write_file", {"file_path": "a.py", "content": "print(1)\n"}, self.ctx)
        r = await self.ex.execute("grep_search", {"pattern": "print"}, self.ctx)
        self.assertTrue(r.ok)
        self.assertIn("a.py", r.output)
        r = await self.ex.execute("list_files", {"pattern": "*.py"}, self.ctx)
        self.assertTrue(r.ok)
        self.assertIn("a.py", r.output)

    async def test_read_file_offset_limit(self):
        content = "\n".join(f"line{i}" for i in range(1, 11)) + "\n"
        await self.ex.execute("write_file", {"file_path": "big.py", "content": content}, self.ctx)

        # 全量读取：保持原格式
        r = await self.ex.execute("read_file", {"file_path": "big.py"}, self.ctx)
        self.assertTrue(r.ok)
        self.assertIn("line1", r.output)
        self.assertIn("line10", r.output)

        # 分段读取：offset=3, limit=4 → 只含 3-6 行，带头部
        r = await self.ex.execute(
            "read_file", {"file_path": "big.py", "offset": 3, "limit": 4}, self.ctx
        )
        self.assertTrue(r.ok)
        self.assertIn("Lines 3-6 of 10", r.output)
        self.assertIn("line3", r.output)
        self.assertIn("line6", r.output)
        self.assertNotIn("line2", r.output)
        self.assertNotIn("line7", r.output)

        # 只给 limit：从头读 N 行
        r = await self.ex.execute("read_file", {"file_path": "big.py", "limit": 2}, self.ctx)
        self.assertTrue(r.ok)
        self.assertIn("Lines 1-2 of 10", r.output)
        self.assertIn("line2", r.output)
        self.assertNotIn("line3", r.output)

        # offset 超出文件尾：报错而不是空结果
        r = await self.ex.execute("read_file", {"file_path": "big.py", "offset": 99}, self.ctx)
        self.assertFalse(r.ok)
        self.assertIn("beyond the end", r.output)

        # 分段读也算「已读」，edit 读前检查放行
        await self.ex.execute("read_file", {"file_path": "big.py", "offset": 1, "limit": 2}, self.ctx)
        r = await self.ex.execute(
            "edit_file",
            {"file_path": "big.py", "old_string": "line5", "new_string": "line5-edited"},
            self.ctx,
        )
        self.assertTrue(r.ok)

class TestWorkspaceBoundary(unittest.IsolatedAsyncioTestCase):
    """执行层物理边界：write/edit 越界直接拒（bypassPermissions 也拦不住）。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ws = Path(self.tmp) / "ws"
        self.ws.mkdir()
        self.out = Path(self.tmp) / "outside.txt"
        self.reg = ToolRegistry()
        register_builtin_tools(self.reg)
        self.ex = ToolExecutor(self.reg)

    async def test_write_outside_blocked_in_bypass(self):
        ctx = ToolContext(cwd=str(self.ws))
        r = await self.ex.execute("write_file",
                                  {"file_path": str(self.out), "content": "x"}, ctx)
        self.assertFalse(r.ok)
        self.assertIn("工作区外", r.output)
        self.assertFalse(self.out.exists())

    async def test_write_inside_ok(self):
        ctx = ToolContext(cwd=str(self.ws))
        r = await self.ex.execute("write_file",
                                  {"file_path": "a.py", "content": "print(1)"}, ctx)
        self.assertTrue(r.ok, r.output)
        self.assertTrue((self.ws / "a.py").exists())

    async def test_symlink_escape_blocked(self):
        import os
        os.symlink(self.out, self.ws / "alias.txt")   # 工作区内软链 → 外部
        ctx = ToolContext(cwd=str(self.ws))
        r = await self.ex.execute("write_file", {"file_path": "alias.txt", "content": "x"}, ctx)
        self.assertFalse(r.ok)
        self.assertIn("工作区外", r.output)


if __name__ == "__main__":
    unittest.main()
