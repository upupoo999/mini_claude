"""Checkpoint —— write/edit 前快照 + /undo 回滚（有界 FIFO）。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.core.protocols import ToolContext
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.checkpoint import CheckpointManager
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.registry import ToolRegistry


class TestCheckpointManager(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.work = Path(self.tmp) / "work"
        self.work.mkdir()
        self.mgr = CheckpointManager(root=Path(self.tmp) / "root", max_entries=3)

    def _write(self, name: str, content: str) -> Path:
        p = self.work / name
        p.write_text(content)
        return p

    def test_checkpoint_and_undo(self):
        f = self._write("a.txt", "v1")
        self.mgr.checkpoint(self.work, "a.txt", "edit_file")
        f.write_text("v2")

        entries = self.mgr.list(self.work)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["file"], str(f.resolve()))
        self.assertTrue(entries[0]["backup"])

        target = self.mgr.undo(self.work, 1)
        self.assertIsNotNone(target)
        self.assertEqual(f.read_text(), "v1")
        self.assertEqual(self.mgr.list(self.work), [])

    def test_undo_new_file_deletes(self):
        p = self.work / "new.txt"
        self.assertFalse(p.exists())
        self.mgr.checkpoint(self.work, "new.txt", "write_file")   # existed=False
        p.write_text("created")
        self.mgr.undo(self.work, 1)
        self.assertFalse(p.exists())

    def test_undo_multiple(self):
        f = self._write("a.txt", "v1")
        self.mgr.checkpoint(self.work, "a.txt", "edit_file")
        f.write_text("v2")
        self.mgr.checkpoint(self.work, "a.txt", "edit_file")
        f.write_text("v3")
        self.mgr.undo(self.work, 2)
        self.assertEqual(f.read_text(), "v1")
        self.assertEqual(self.mgr.list(self.work), [])

    def test_fifo_eviction(self):
        for i in range(5):
            f = self._write(f"f{i}.txt", f"v{i}")
            self.mgr.checkpoint(self.work, f.name, "write_file")
        entries = self.mgr.list(self.work)
        self.assertEqual(len(entries), 3)   # max_entries=3
        d = self.mgr._workspace_dir(self.work)
        for e in entries:
            if e["backup"]:
                self.assertTrue((d / e["backup"]).is_file())
        # 最旧保留的是 f2
        self.assertTrue(entries[-1]["file"].endswith("f2.txt"))

    def test_undo_invalid(self):
        self.assertIsNone(self.mgr.undo(self.work, 1))


class TestExecutorCheckpoint(unittest.IsolatedAsyncioTestCase):
    async def test_write_creates_checkpoint_and_undo(self):
        tmp = tempfile.mkdtemp()
        work = Path(tmp) / "w"
        work.mkdir()
        f = work / "a.txt"
        f.write_text("old")

        mgr = CheckpointManager(root=Path(tmp) / "root")
        reg = ToolRegistry()
        register_builtin_tools(reg)
        ex = ToolExecutor(reg, checkpoints=mgr)
        ctx = ToolContext(cwd=str(work))

        await ex.execute("read_file", {"file_path": "a.txt"}, ctx)          # 先读（写前检查）
        await ex.execute("write_file", {"file_path": "a.txt", "content": "new"}, ctx)
        await ex.execute("write_file", {"file_path": "a.txt", "content": "new2"}, ctx)
        self.assertEqual(len(mgr.list(str(work))), 2)

        mgr.undo(str(work), 1)
        self.assertEqual(f.read_text(), "new")
        mgr.undo(str(work), 1)
        self.assertEqual(f.read_text(), "old")


if __name__ == "__main__":
    unittest.main()
