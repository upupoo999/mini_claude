"""Session resume 测试：store 持久化 + manager.restore + 跨"进程"续聊。"""
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from mini_claude.config.paths import StoragePaths
from mini_claude.config.run import RunConfig
from mini_claude.core.messages import SystemMessage, UserMessage
from mini_claude.core.todos import parse_todos, render_reminder
from mini_claude.core.run import Run
from mini_claude.models.mock import MockModel
from mini_claude.entrypoints.cli import resolve_resume
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.session.store import (
    SESSION_SCHEMA_VERSION,
    list_sessions,
    load_session,
    load_session_data,
    save_session,
)
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry

CAPS = {
    "read_file": ToolCapabilities(read_only=True, plan_safe=True),
    "write_file": ToolCapabilities(plan_safe=True),
    "edit_file": ToolCapabilities(plan_safe=True),
    "run_shell": ToolCapabilities(),
    "grep_search": ToolCapabilities(read_only=True, plan_safe=True),
    "list_files": ToolCapabilities(read_only=True, plan_safe=True),
}
TOOL_NAMES = list(CAPS)


class AutoApprove:
    async def ask(self, d, t, a):
        return True


class TestSessionResume(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.paths = StoragePaths(root=Path(self.tmp) / "home")  # 会话存到临时目录
        self.work = Path(self.tmp) / "task"
        self.work.mkdir()

    def make_loop(self, model):
        registry = ToolRegistry()
        register_builtin_tools(registry)
        return AgentLoop(
            model=model, registry=registry, executor=ToolExecutor(registry),
            policy=DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS),
            approval=AutoApprove(), tool_names=TOOL_NAMES, run_config=RunConfig(),
            session_factory=SessionManager,
        )

    def test_store_roundtrip_and_restore(self):
        """save → load → restore：消息类型与内容保持一致。"""
        msgs = [SystemMessage(content="sys"), UserMessage(content="hi"), ]
        save_session("sess1", msgs, cwd=str(self.work), paths=self.paths)
        loaded = load_session("sess1", str(self.work), paths=self.paths)
        self.assertIsNotNone(loaded)
        self.assertEqual(len(loaded), 2)
        self.assertIsInstance(loaded[0], SystemMessage)
        self.assertIsInstance(loaded[1], UserMessage)
        self.assertEqual(loaded[0].content, "sys")

        manager = SessionManager("")
        manager.restore(loaded)
        self.assertEqual(len(manager.history), 2)
        self.assertEqual(manager.history[1].content, "hi")

    def test_元数据的轮数不算内部提醒(self):
        """提醒是我们注入的 user 消息：算进"N 轮 / 首句"会让 /resume 列表跟用户记得的对不上。"""
        reminder = render_reminder(
            parse_todos([{"content": "a", "activeForm": "A", "status": "pending"}]),
            stale_rounds=3,
        )
        msgs = [
            SystemMessage(content="sys"),
            UserMessage(content=reminder),          # 提醒排在真实的用户话之前（极端情形）
            UserMessage(content="真实提问"),
        ]
        save_session("sess-remind", msgs, cwd=str(self.work), paths=self.paths)

        entry = next(e for e in list_sessions(str(self.work), paths=self.paths)
                     if e["id"] == "sess-remind")
        self.assertEqual(entry["n_turns"], 1)
        self.assertEqual(entry["first_user"], "真实提问")

    def test_load_missing_returns_none(self):
        self.assertIsNone(load_session("nonexistent", str(self.work), paths=self.paths))

    async def test_repl_style_save_then_resume_keeps_history(self):
        """模拟进程重启：run1 保存 → 新 loop restore → run2 能看到 run1 的历史。"""
        # 进程 A：第一轮对话
        loop_a = self.make_loop(MockModel(["收到：我叫小明"]))
        session_a = SessionManager("You are a coding agent.")
        await loop_a.run(Run(run_id="a1", task="我叫小明，记住", cwd=self.work),
                         "我叫小明，记住", "You are a coding agent.", session=session_a)
        save_session("repl-test", loop_a.session.history, cwd=str(self.work), paths=self.paths)

        # 进程 B：恢复 + 第二轮
        loaded = load_session("repl-test", str(self.work), paths=self.paths)
        self.assertIsNotNone(loaded)
        session_b = SessionManager("")
        session_b.restore(loaded)
        # 替换 system（REPL 的做法）
        if session_b.history and isinstance(session_b.history[0], SystemMessage):
            session_b.history[0] = SystemMessage(content="You are a coding agent.")

        loop_b = self.make_loop(MockModel(["你叫小明"]))
        await loop_b.run(Run(run_id="b1", task="我叫什么？", cwd=self.work),
                         "我叫什么？", "You are a coding agent.", session=session_b)

        # 恢复后的历史包含 run1 的用户消息（跨进程记忆）
        texts = " ".join(m.content for m in loop_b.session.history if isinstance(m.content, str))
        self.assertIn("我叫小明", texts)
        self.assertEqual(loop_b.session.history[-1].content, "你叫小明")


    async def test_run_config_override_limits_turns(self):
        """--max-turns 只对单次 run 生效：run_config 覆盖默认预算。"""
        from mini_claude.runtime.loop import RunAborted
        from mini_claude.core.run import Run
        model = MockModel([
            [("read_file", {"file_path": "a.py"})],
            [("read_file", {"file_path": "b.py"})],
            "done",
        ])
        loop = self.make_loop(model)
        run = Run(run_id="rc1", task="t", cwd=self.work)
        with self.assertRaises(RunAborted) as ctx:
            await loop.run(run, "t", "s", run_config=RunConfig(max_turns=1))
        self.assertIn("turn limit", str(ctx.exception))
        self.assertEqual(run.status.value, "aborted")


class TestReplResumeCommand(unittest.TestCase):
    """回归：`/resume` 读会话时用了 UserMessage 却没 import → NameError，会话根本进不去。"""

    def test_resume_by_index_returns_restored_session(self):
        from mini_claude.entrypoints import commands

        msgs = [SystemMessage(content="old sys"), UserMessage(content="第一轮")]
        sessions = [{"id": "s-abc", "updated_at": 0, "first_user": "第一轮", "n_turns": 1}]
        from mini_claude.session.store import SessionData

        with mock.patch.object(commands, "list_sessions", return_value=sessions), \
             mock.patch.object(commands, "load_session_data",
                               return_value=SessionData(meta={}, messages=msgs)), \
             mock.patch.object(commands._console, "print"):
            got = commands.cmd_resume("/resume 1", "NEW SYSTEM")

        self.assertIsNotNone(got)
        sid, session = got
        self.assertEqual(sid, "s-abc")
        self.assertEqual(len(session.history), 2)
        # system 换成当前 prompt，用户消息原样恢复
        self.assertEqual(session.history[0].content, "NEW SYSTEM")
        self.assertEqual(session.history[1].content, "第一轮")

    def test_resume_reports_corrupt_reason(self):
        from mini_claude.entrypoints import commands
        from mini_claude.session.store import SessionData

        sessions = [{"id": "s-bad", "updated_at": 0, "first_user": "", "n_turns": 0}]
        with mock.patch.object(commands, "list_sessions", return_value=sessions), \
             mock.patch.object(commands, "load_session_data",
                               return_value=SessionData(status="corrupt")), \
             mock.patch.object(commands._console, "print") as pr:
            self.assertIsNone(commands.cmd_resume("/resume 1", "sys"))
        self.assertIn("文件损坏", str(pr.call_args_list))

    def test_resume_reports_unsupported_version(self):
        from mini_claude.entrypoints import commands
        from mini_claude.session.store import SessionData

        sessions = [{"id": "s-new", "updated_at": 0, "first_user": "", "n_turns": 0}]
        with mock.patch.object(commands, "list_sessions", return_value=sessions), \
             mock.patch.object(commands, "load_session_data",
                               return_value=SessionData(status="unsupported_version")), \
             mock.patch.object(commands._console, "print") as pr:
            self.assertIsNone(commands.cmd_resume("/resume 1", "sys"))
        self.assertIn("更新版本", str(pr.call_args_list))

    def test_resume_bad_index_cancels(self):
        from mini_claude.entrypoints import commands

        sessions = [{"id": "s-abc", "updated_at": 0, "first_user": "x", "n_turns": 1}]
        with mock.patch.object(commands, "list_sessions", return_value=sessions), \
             mock.patch.object(commands._console, "print"):
            self.assertIsNone(commands.cmd_resume("/resume 9", "sys"))



class TestReplResumeStartup(unittest.IsolatedAsyncioTestCase):
    """`--resume` 的启动路径（`run_repl(resume=True)`）。

    W6-T4 拆 `repl.py` 时才发现这条分支**没有任何用例**：搬迁时漏掉了 `UserMessage`
    的 import，如果它在测试里跑过，那一刻就会是 NameError 而不是"全绿"。
    """

    async def _run(self, data, *, session_prompt="NEW SYS"):
        from unittest import mock

        from mini_claude.core.messages import UserMessage
        from mini_claude.entrypoints import repl
        from mini_claude.session.manager import SessionManager

        printed: list[str] = []
        seen: dict = {}

        class FakeLoop:
            model_name = "mock"
            permission_mode = "default"
            _policy = None
            stats_ledger = None
            session = SessionManager("")

            async def run(self, run, task, prompt, session=None, run_config=None):
                seen["prompt"] = prompt
                seen["history"] = list(session.history)

        with mock.patch.object(repl, "_HAS_PT", False), \
             mock.patch.object(repl, "_stdin_is_tty", return_value=False), \
             mock.patch("mini_claude.entrypoints.ui.render_logo"), \
             mock.patch.object(repl, "load_session_data", return_value=data), \
             mock.patch.object(repl, "save_session"), \
             mock.patch.object(repl._console, "print",
                               side_effect=lambda *a, **k: printed.append(str(a[0]) if a else "")), \
             mock.patch("builtins.input", side_effect=EOFError):
            await repl.run_repl(FakeLoop(), session_prompt, session_id="s-1", resume=True)
        return printed, seen

    async def test_恢复成功后提示并换掉system(self):
        from mini_claude.core.messages import SystemMessage, UserMessage
        from mini_claude.session.store import SessionData

        msgs = [SystemMessage(content="old sys"), UserMessage(content="第一轮")]
        printed, _ = await self._run(SessionData(meta={}, messages=msgs))

        self.assertTrue(any("Resumed session" in line for line in printed), printed)
        self.assertTrue(any("1 轮" in line for line in printed), printed)

    async def test_损坏会话给出原因(self):
        from mini_claude.session.store import SessionData

        printed, _ = await self._run(SessionData(status="corrupt"))
        self.assertTrue(any("文件损坏" in line for line in printed), printed)

    async def test_没有这个会话就开新的(self):
        printed, _ = await self._run(None)
        self.assertTrue(any("No saved session" in line for line in printed), printed)

class TestResumeIdResolution(unittest.TestCase):
    """--resume 解析：唯一默认 id / 无参=最近 / 指定 id。"""

    def _args(self, resume):
        return type("Args", (), {"resume": resume})()

    def test_no_resume_starts_fresh_unique_id(self):
        session_id, flag = resolve_resume(self._args(None))
        self.assertTrue(session_id.startswith("s-"))
        self.assertFalse(flag)

    def test_resume_bare_means_most_recent(self):
        session_id, flag = resolve_resume(self._args(""))
        self.assertEqual((session_id, flag), ("", True))

    def test_resume_custom_id(self):
        session_id, flag = resolve_resume(self._args("mytask"))
        self.assertEqual((session_id, flag), ("mytask", True))


class TestSessionStoreMetadata(unittest.TestCase):
    def test_save_metadata_and_list_sorted(self):
        import time as _t
        tmp = tempfile.mkdtemp()
        cwd = tmp
        paths = StoragePaths(root=Path(tmp) / "home")
        save_session("s-aaa", [SystemMessage("s"), UserMessage("第一条消息")],
                     cwd=cwd, paths=paths)
        _t.sleep(0.05)
        save_session("s-bbb", [SystemMessage("s"), UserMessage("第二条消息")],
                     cwd=cwd, paths=paths)
        sessions = list_sessions(cwd, paths=paths)
        self.assertEqual([s["id"] for s in sessions], ["s-bbb", "s-aaa"])
        self.assertEqual(sessions[0]["first_user"], "第二条消息")
        self.assertEqual(sessions[0]["n_messages"], 2)
        self.assertEqual(sessions[0]["n_turns"], 1)   # 只有一条 UserMessage
        self.assertIsNotNone(sessions[0]["updated_at"])


class TestSessionFileRobustness(unittest.TestCase):
    """W4-T3：会话文件带 version；损坏 / 版本不兼容 / 不存在可区分。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.paths = StoragePaths(root=self.tmp / "home")
        self.cwd = str(self.tmp / "workspace")
        self.session_file = self.paths.sessions_dir(self.cwd) / "s-x.json"

    def _write(self, text: str) -> None:
        self.session_file.parent.mkdir(parents=True, exist_ok=True)
        self.session_file.write_text(text, encoding="utf-8")

    def test_saved_file_carries_version(self):
        import json
        save_session("s-x", [SystemMessage("s"), UserMessage("hi")],
                     cwd=self.cwd, paths=self.paths)
        data = json.loads(self.session_file.read_text())
        self.assertEqual(data["version"], SESSION_SCHEMA_VERSION)

    def test_missing_file_returns_none(self):
        self.assertIsNone(load_session_data("s-x", self.cwd, paths=self.paths))

    def test_legacy_file_without_version_still_reads(self):
        """旧文件（没有 version 字段）按 v1 读，不当作损坏。"""
        self._write('{"metadata": {"n_turns": 1}, "messages": ['
                    '{"role": "system", "content": "s"},'
                    '{"role": "user", "content": "hi"}]}')
        data = load_session_data("s-x", self.cwd, paths=self.paths)
        self.assertIsNotNone(data)
        self.assertTrue(data.ok)
        self.assertEqual(data.status, "ok")
        self.assertEqual(len(data.messages), 2)
        self.assertEqual(data.meta["n_turns"], 1)
        self.assertEqual(len(load_session("s-x", self.cwd, paths=self.paths)), 2)

    def test_corrupt_file_reports_corrupt(self):
        self._write("{ broken json")
        data = load_session_data("s-x", self.cwd, paths=self.paths)
        self.assertIsNotNone(data)
        self.assertEqual(data.status, "corrupt")
        self.assertFalse(data.ok)
        self.assertIsNone(load_session("s-x", self.cwd, paths=self.paths))

    def test_bad_structure_reports_corrupt(self):
        self._write('{"version": 1, "messages": {"not": "a list"}}')
        self.assertEqual(
            load_session_data("s-x", self.cwd, paths=self.paths).status, "corrupt"
        )

    def test_unknown_role_reports_corrupt(self):
        self._write('{"version": 1, "messages": [{"role": "robot", "content": "x"}]}')
        self.assertEqual(
            load_session_data("s-x", self.cwd, paths=self.paths).status, "corrupt"
        )

    def test_future_version_reports_unsupported(self):
        self._write('{"version": 99, "messages": []}')
        data = load_session_data("s-x", self.cwd, paths=self.paths)
        self.assertEqual(data.status, "unsupported_version")
        self.assertIsNone(load_session("s-x", self.cwd, paths=self.paths))

    def test_last_usage_persisted(self):
        save_session(
            "s-x", [SystemMessage("s"), UserMessage("hi")],
            cwd=self.cwd, paths=self.paths,
            metadata={"last_usage": {"prompt_tokens": 123, "completion_tokens": 4}},
        )
        data = load_session_data("s-x", self.cwd, paths=self.paths)
        self.assertEqual(data.meta["last_usage"]["prompt_tokens"], 123)

    def test_list_sessions_survives_corrupt_file(self):
        """单个坏文件不能让 /resume 列表整体失败。"""
        save_session("s-good", [SystemMessage("s"), UserMessage("ok")],
                     cwd=self.cwd, paths=self.paths)
        self._write("{ broken json")
        ids = [s["id"] for s in list_sessions(self.cwd, paths=self.paths)]
        self.assertEqual(ids, ["s-good"])


if __name__ == "__main__":
    unittest.main()
