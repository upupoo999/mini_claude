"""W6-T11：轨迹格式版本落盘（首行版本头 + index 行 `v`）+ 兼容读。

被钉住的规则（需求 §5.8）：
- 每个 `<run_id>.jsonl` 首行是**版本头记录**，它不是事件 → 读方必须跳过、不计入统计
- 旧轨迹（首行就是事件）按 v1 继续可读
- 版本比本机新 → 明确报错（不猜着解析）
"""
import json
import tempfile
import unittest
import unittest.mock as mock
import sys
from pathlib import Path

from mini_claude import __version__
from mini_claude.core.events import (
    EVENT_SCHEMA_VERSION,
    LEGACY_SCHEMA_VERSION,
    RunCompleted,
    RunStarted,
    ToolCallCompleted,
    ToolCallStarted,
    is_header,
)
from mini_claude.core.run import RunStatus
from mini_claude.observability.recorder import JsonlRecorder
from mini_claude.observability.tracing import (
    TrajectoryVersionError,
    format_header,
    load_events_from_file,
    read_trajectory,
    render_trajectory_from_file,
)


def lines_of(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_run(rec: JsonlRecorder, run_id: str = "r1", n_tools: int = 1) -> Path:
    rec(RunStarted(run_id=run_id, task="implement solve()", cwd="/tmp"))
    for i in range(n_tools):
        rec(ToolCallStarted(run_id=run_id, call_id=f"c{i}", name="run_shell", args={"command": "pytest"}))
        rec(ToolCallCompleted(run_id=run_id, call_id=f"c{i}", name="run_shell", ok=True, result="ok"))
    rec(RunCompleted(run_id=run_id, status=RunStatus.COMPLETED))
    return rec.path_for(run_id)


# ── 写入侧 ──────────────────────────────────────────────────

class TestHeaderOnDisk(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.rec = JsonlRecorder(runs_dir=self.tmp, launch_id="s-test")

    def test_first_line_is_header(self):
        path = write_run(self.rec)
        first = lines_of(path)[0]
        self.assertTrue(is_header(first))
        self.assertEqual(first["schema_version"], EVENT_SCHEMA_VERSION)
        self.assertEqual(first["cli_version"], __version__)
        self.assertIsInstance(first["created"], float)

    def test_header_is_written_once(self):
        """4 个事件 → 5 行，只有一行是版本头（不是每条事件都带）。"""
        path = write_run(self.rec, n_tools=1)
        rows = lines_of(path)
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(1 for r in rows if is_header(r)), 1)

    def test_second_recorder_instance_does_not_duplicate_header(self):
        """续写（同 run_id、新 recorder 实例）不该再写一条版本头。"""
        self.rec(RunStarted(run_id="r1", task="t", cwd="/tmp"))
        path = self.rec.path_for("r1")
        JsonlRecorder(runs_dir=self.tmp)(RunCompleted(run_id="r1", status=RunStatus.COMPLETED))
        rows = lines_of(path)
        self.assertEqual(sum(1 for r in rows if is_header(r)), 1)

    def test_each_run_gets_its_own_header(self):
        self.rec(RunStarted(run_id="r1", task="a", cwd="/tmp"))
        self.rec(RunStarted(run_id="r2", task="b", cwd="/tmp"))
        for rid in ("r1", "r2"):
            self.assertTrue(is_header(lines_of(self.rec.path_for(rid))[0]))

    def test_index_row_carries_version(self):
        write_run(self.rec)
        entry = json.loads(self.rec.index_path.read_text(encoding="utf-8").strip().split("\n")[0])
        self.assertEqual(entry["v"], EVENT_SCHEMA_VERSION)
        self.assertEqual(entry["run_id"], "r1")


# ── 读取侧 ──────────────────────────────────────────────────

class TestReaderCompat(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.rec = JsonlRecorder(runs_dir=self.tmp)

    def test_header_not_counted_as_event(self):
        path = write_run(self.rec, n_tools=2)      # RunStarted + 2*(Started/Completed) + RunCompleted
        tf = read_trajectory(path)
        self.assertEqual(tf.schema_version, EVENT_SCHEMA_VERSION)
        self.assertEqual(len(tf.events), 6)
        self.assertTrue(all(not is_header(e) for e in tf.events))
        self.assertEqual(len(load_events_from_file(path)), 6)

    def test_legacy_file_without_header(self):
        """旧文件（首行就是事件）→ 按 v1 读，事件一个不少。"""
        path = Path(self.tmp) / "old" / "r0.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("\n".join(json.dumps(r) for r in [
            {"type": "RunStarted", "run_id": "r0", "timestamp": 1.0, "task": "t", "cwd": "/tmp"},
            {"type": "RunCompleted", "run_id": "r0", "timestamp": 2.0, "status": "completed"},
        ]) + "\n", encoding="utf-8")
        tf = read_trajectory(path)
        self.assertEqual(tf.schema_version, LEGACY_SCHEMA_VERSION)
        self.assertIsNone(tf.header)
        self.assertEqual(len(tf.events), 2)
        self.assertIn("旧轨迹", format_header(tf))

    def test_future_version_is_refused(self):
        path = Path(self.tmp) / "future" / "r9.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "type": "header", "schema_version": EVENT_SCHEMA_VERSION + 1,
            "cli_version": "9.9.9", "created": 1.0,
        }) + "\n", encoding="utf-8")
        for fn in (read_trajectory, load_events_from_file, render_trajectory_from_file):
            with self.subTest(fn=fn.__name__), self.assertRaises(TrajectoryVersionError) as ctx:
                fn(path)
            self.assertIn("请升级", str(ctx.exception))

    def test_render_starts_with_version_line(self):
        path = write_run(self.rec)
        out = render_trajectory_from_file(path)
        head, _, rest = out.partition("\n")
        self.assertTrue(head.startswith("[traj] schema v2"), head)
        self.assertIn(__version__, head)
        self.assertIn("r1 started", rest)
        self.assertNotIn("schema_version", rest)   # 版本头不当事件渲染


# ── `--trace`（CLI 只读入口）────────────────────────────────

class TestTraceCli(unittest.TestCase):
    def _cli(self, argv, rec):
        from mini_claude.entrypoints import cli

        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(cli, "migrate_legacy_root", return_value=[]), \
             mock.patch.object(cli, "migration_hint", return_value=None), \
             mock.patch.object(cli, "JsonlRecorder", side_effect=lambda *a, **k: rec), \
             mock.patch.object(cli.Console, "print") as printed:
            try:                       # 成功路径是 return，失败路径是 sys.exit
                cli.run_cli()
            except SystemExit as e:
                return e.code, printed
        return 0, printed

    def test_prints_schema_line(self):
        tmp = tempfile.mkdtemp()
        rec = JsonlRecorder(runs_dir=tmp)
        write_run(rec)
        code, printed = self._cli(["mini-claude", "--trace", "r1"], rec)
        self.assertEqual(code, 0)
        self.assertIn("[traj] schema v2", str(printed.call_args))

    def test_refuses_future_version(self):
        tmp = tempfile.mkdtemp()
        rec = JsonlRecorder(runs_dir=tmp)
        rec._index(RunStarted(run_id="rf", task="t", cwd="/tmp"))
        # 轨迹按**事件当天**分目录（recorder 用 event.timestamp 算）——
        # 这里别写死日期，跨天就找不到文件（2026-09-21 踩过）。走 recorder 自己的定位。
        path = rec.path_for("rf")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "type": "header", "schema_version": EVENT_SCHEMA_VERSION + 1,
            "cli_version": "9.9.9", "created": 1.0,
        }) + "\n", encoding="utf-8")
        code, printed = self._cli(["mini-claude", "--trace", "rf"], rec)
        self.assertEqual(code, 1)
        self.assertIn("请升级", str(printed.call_args))


if __name__ == "__main__":
    unittest.main()
