"""eval 测试：任务发现 / prompt 构造 / 单任务端到端（MockModel 写正确实现 → 测试通过）。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.eval.metrics import summarize
from mini_claude.eval.runner import TaskResult, run_task
from mini_claude.eval.scenarios import TaskInfo, discover_tasks, task_prompt, test_command
from mini_claude.models.mock import MockModel


def _make_fake_bench(tmp: str) -> str:
    """构造一个小 benchmark：python/exercises/practice/add/。"""
    task = Path(tmp) / "python" / "exercises" / "practice" / "add"
    (task / ".docs").mkdir(parents=True)
    (task / ".docs" / "instructions.md").write_text("实现 add(a, b) 返回 a+b。")
    (task / "add.py").write_text("def add(a, b):\n    pass\n")
    (task / "add_test.py").write_text(
        "import unittest\nfrom add import add\n"
        "class AddTest(unittest.TestCase):\n"
        "    def test_add(self):\n        self.assertEqual(add(1, 2), 3)\n"
        "if __name__ == '__main__':\n    unittest.main()\n"
    )
    return tmp


class TestScenarios(unittest.TestCase):
    def test_discover_and_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_bench(tmp)
            tasks = discover_tasks(tmp)
            self.assertEqual(len(tasks), 1)
            t: TaskInfo = tasks[0]
            self.assertEqual(t.name, "add")
            prompt = task_prompt(t)
            self.assertIn("实现 add", prompt)
            self.assertIn("def add(a, b)", prompt)
            self.assertEqual(test_command(t), "python -m unittest add_test.py")


class TestCopyTask(unittest.TestCase):
    def test_excludes_meta_and_docs(self):
        """任务副本不能含 .meta/example.py（参考答案）和 .docs。"""
        import tempfile
        from mini_claude.eval.runner import copy_task
        from mini_claude.eval.scenarios import TaskInfo
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = Path(tmp) / "add"
            task_dir.mkdir()
            (task_dir / ".meta").mkdir()
            (task_dir / ".meta" / "example.py").write_text("ANSWER")
            (task_dir / ".docs").mkdir()
            (task_dir / ".docs" / "instructions.md").write_text("INS")
            (task_dir / "add.py").write_text("def add(a,b): pass")
            (task_dir / "add_test.py").write_text("x")
            task = TaskInfo(lang="python", name="add", task_dir=task_dir)
            dest = Path(tmp) / "work"
            copy_task(task, dest)
            self.assertFalse((dest / ".meta").exists())
            self.assertFalse((dest / ".docs").exists())
            self.assertTrue((dest / "add.py").exists())
            self.assertTrue((dest / "add_test.py").exists())


class TestRunner(unittest.IsolatedAsyncioTestCase):
    async def test_task_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench = _make_fake_bench(tmp)
            tasks = discover_tasks(bench)
            model = MockModel([
                [("read_file", {"file_path": "add.py"})],
                [("write_file", {"file_path": "add.py",
                                 "content": "def add(a, b):\n    return a + b\n"})],
                "done",
            ])
            r = await run_task(tasks[0], model=model, work_root=tmp)
            self.assertTrue(r.passed, r.error)
            self.assertGreater(r.tokens, 0)
            self.assertGreater(r.seconds, 0)


class TestMetrics(unittest.TestCase):
    def test_summarize(self):
        rs = [
            TaskResult(task="a", passed=True, seconds=10, tokens=100),
            TaskResult(task="b", passed=False, seconds=20, tokens=200, error="x"),
        ]
        s = summarize(rs)
        self.assertEqual(s["total"], 2)
        self.assertEqual(s["passed"], 1)
        self.assertEqual(s["pass_rate_1"], 50.0)
        self.assertEqual(s["failed"], ["b"])


if __name__ == "__main__":
    unittest.main()
