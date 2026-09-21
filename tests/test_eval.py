"""eval 测试：任务发现 / prompt 构造 / 单任务端到端（MockModel 写正确实现 → 测试通过）。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.eval.metrics import summarize
from mini_claude.eval.runner import TaskResult, run_task
from mini_claude.eval.runner import eval_run_config
from mini_claude.eval.scenarios import (
    TaskInfo,
    discover_tasks,
    select_tasks,
    task_prompt,
    test_command,
)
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


class TestSelectTasks(unittest.TestCase):
    """`--tasks` 过滤 + `--sample` 截断的顺序（重跑失败题依赖它）。"""

    @staticmethod
    def _tasks(*names: str) -> list[TaskInfo]:
        return [TaskInfo(lang="python", name=n, task_dir=Path("/bench") / n) for n in names]

    def test_按名字过滤且保持原顺序(self):
        picked = select_tasks(self._tasks("a", "b", "c"), names=["c", "a"])
        self.assertEqual([t.name for t in picked], ["a", "c"])

    def test_先过滤再采样(self):
        picked = select_tasks(self._tasks("a", "b", "c"), names=["c"], sample=1)
        self.assertEqual([t.name for t in picked], ["c"])

    def test_未指定名字时按采样截断(self):
        picked = select_tasks(self._tasks("a", "b", "c"), sample=2)
        self.assertEqual([t.name for t in picked], ["a", "b"])

    def test_名字不存在时返回空(self):
        self.assertEqual(select_tasks(self._tasks("a"), names=["nope"]), [])


class TestEvalRunConfig(unittest.TestCase):
    """评测必须和交互共用配置口径（回归：评测曾是 `RunConfig` 裸建，`[retry]` 静默失效）。"""

    @staticmethod
    def _app():
        from mini_claude.config.specs import parse_app_config
        return parse_app_config({
            "model": "m", "model_provider": "p",
            "model_providers": {"p": {"api_key": "sk-test"}},
            "retry": {"attempts": 3, "max_elapsed_s": 300},
        })

    def test_读配置里的重试预算(self):
        cfg = eval_run_config(self._app(), max_turns=7)
        self.assertEqual((cfg.retry_attempts, cfg.retry_max_elapsed_s), (3, 300.0))
        self.assertEqual(cfg.max_turns, 7)   # max_turns 由评测自己的参数决定

    def test_无配置时退回默认值(self):
        from mini_claude.config.run import RunConfig
        self.assertEqual(eval_run_config(None, max_turns=7), RunConfig(max_turns=7))


class TestRunTaskWiring(unittest.IsolatedAsyncioTestCase):
    async def test_run_task_把配置传进装配(self):
        from unittest.mock import patch
        from mini_claude.config.specs import parse_app_config

        app = parse_app_config({
            "model": "m", "model_provider": "p",
            "model_providers": {"p": {"api_key": "sk-test"}},
            "retry": {"attempts": 3, "max_elapsed_s": 300},
        })
        captured: dict = {}

        class _FakeLoop:
            async def run(self, *args, **kwargs):
                return None

        def _fake_create_agent(**kwargs):
            captured.update(kwargs)
            return _FakeLoop()

        with tempfile.TemporaryDirectory() as tmp:
            task = discover_tasks(_make_fake_bench(tmp))[0]
            with patch("mini_claude.eval.runner.load_app_config", return_value=app), \
                 patch("mini_claude.eval.runner.create_agent", _fake_create_agent):
                await run_task(task, work_root=tmp)
        self.assertEqual(captured["run_config"].retry_max_elapsed_s, 300.0)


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
