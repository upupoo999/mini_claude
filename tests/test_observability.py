"""可观测性测试：recorder 落盘 + tracing 渲染。"""
import json
import tempfile
import unittest
from pathlib import Path

from mini_claude.core.events import RunCompleted, RunStarted, ToolCallCompleted, ToolCallStarted
from mini_claude.core.run import RunStatus
from mini_claude.observability.recorder import JsonlRecorder, event_to_dict
from mini_claude.observability.tracing import render_trajectory_from_file


class TestObservability(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_recorder_new_layout_index_and_date_dir(self):
        """runs/<日期>/<run_id>.jsonl + index.jsonl（含 launch_id）。"""
        rec = JsonlRecorder(runs_dir=self.tmp, launch_id="s-test")
        rec(RunStarted(run_id="r1", task="implement solve()", cwd="/tmp"))
        rec(RunCompleted(run_id="r1", status=RunStatus.COMPLETED))

        # 轨迹在日期目录下
        path = rec.path_for("r1")
        self.assertTrue(path.exists())
        self.assertIn("index.jsonl", str(rec.index_path))
        self.assertTrue(rec.index_path.is_file())
        self.assertNotEqual(path.parent.name, "runs")  # 不是平铺，在日期子目录

        # index 内容
        entry = json.loads(rec.index_path.read_text().strip().split("\n")[0])
        self.assertEqual(entry["run_id"], "r1")
        self.assertEqual(entry["launch_id"], "s-test")
        self.assertEqual(entry["task"], "implement solve()")
        self.assertEqual(entry["file"], f"{path.parent.name}/r1.jsonl")

    def test_recorder_writes_jsonl_and_tracing_renders(self):
        rec = JsonlRecorder(runs_dir=self.tmp)
        rec(RunStarted(run_id="r1", task="implement solve()", cwd="/tmp"))
        rec(ToolCallStarted(run_id="r1", call_id="c1", name="run_shell", args={"command": "pytest"}))
        rec(ToolCallCompleted(run_id="r1", call_id="c1", name="run_shell", ok=False, result="Command failed (exit code 1)"))
        rec(RunCompleted(run_id="r1", status=RunStatus.COMPLETED))

        path = rec.path_for("r1")
        self.assertTrue(path.exists())
        lines = path.read_text().strip().split("\n")
        # 4 个事件 + 首行版本头（W6-T11）
        self.assertEqual(len(lines), 5)
        self.assertEqual(json.loads(lines[0])["type"], "header")

        trace = render_trajectory_from_file(path)
        self.assertIn("r1 started", trace)
        self.assertIn("run_shell", trace)
        self.assertIn("r1 completed", trace)
        self.assertIn("❌", trace)

    def test_event_to_dict_serializes_tool_call(self):
        e = ToolCallStarted(run_id="r1", call_id="c1", name="read_file", args={"file_path": "a.py"})
        d = event_to_dict(e)
        self.assertEqual(d["type"], "ToolCallStarted")
        self.assertEqual(d["name"], "read_file")
        self.assertEqual(d["args"]["file_path"], "a.py")


if __name__ == "__main__":
    unittest.main()
