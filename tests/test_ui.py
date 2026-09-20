"""UI 批：工具卡片化 / 耗时 / /help /status /verbose / 折叠。"""
import unittest
from unittest import mock

from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.core.events import (
    RunCompleted, RunStarted, ToolCallCompleted, ToolCallStarted,
)
from mini_claude.core.run import RunStatus
from mini_claude.entrypoints.commands import cmd_status, handle_repl_command
from mini_claude.models.mock import MockModel
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import (
    NullPresenter, RichPresenter, _brief, _fmt_elapsed, _friendly_name,
)
from mini_claude.transport.screen import Screen
from tests.terminal import Terminal, TerminalFile

from rich.console import Console


class TestPresenterHelpers(unittest.TestCase):
    def test_friendly_name(self):
        self.assertEqual(_friendly_name("run_shell"), "Bash")
        self.assertEqual(_friendly_name("read_file"), "Read")
        self.assertEqual(_friendly_name("mcp__codegraph__codegraph_explore"), "MCP:codegraph")
        self.assertEqual(_friendly_name("unknown_tool"), "unknown_tool")

    def test_brief(self):
        self.assertEqual(_brief({"file_path": "a.py"}), " (a.py)")
        self.assertEqual(_brief({"command": "pytest -q"}), " (pytest -q)")
        self.assertEqual(_brief({"task": "explore auth"}), " (explore auth)")
        self.assertEqual(_brief({}), "")

    def test_fmt_elapsed(self):
        self.assertEqual(_fmt_elapsed(1.23), "  (1.2s)")
        self.assertEqual(_fmt_elapsed(0.01), "")

class TestStreamingRender(unittest.TestCase):
    def test_render_delta_non_tty_raw(self):
        """非 TTY：流式保持原文（测试/管道安全，不触发 rich Live）。"""
        import io
        from contextlib import redirect_stdout
        from mini_claude.core.protocols import Delta
        p = RichPresenter()
        buf = io.StringIO()
        with redirect_stdout(buf):
            p.render_delta(Delta(text="**bold** `code`"))
        self.assertIn("**bold** `code`", buf.getvalue())

    def test_stop_stream_no_crash(self):
        from mini_claude.core.protocols import Delta
        p = RichPresenter()
        p._stop_stream()   # 没开 Live 也不报错


class TestStreamingWindow(unittest.TestCase):
    """B13 回归（presenter 侧）：流式走 Screen，Live 必须能建起来也能收干净。

    窗口本身（"renderable 永远不高于终端"）的断言在 `tests/test_screen.py`；
    这里锁住"presenter 真的通过 Screen 渲染、且不留残留 Live"。
    """

    @staticmethod
    def _presenter(rows: int) -> RichPresenter:
        import io
        from rich.console import Console
        from mini_claude.transport.screen import Screen
        console = Console(file=io.StringIO(), force_terminal=True, width=60,
                          height=rows, legacy_windows=False, no_color=True)
        return RichPresenter(screen=Screen(console, interactive=True))

    def test_流式经_Screen_建Live_且用crop兜底(self):
        """即使万一被折行撑高，crop 也不会溢出到回滚区。"""
        from mini_claude.core.protocols import Delta
        p = self._presenter(rows=12)
        p.render_delta(Delta(text="hello"))
        self.assertEqual(p._screen.live.vertical_overflow, "crop")
        self.assertEqual(p._screen.stream_text, "hello")
        p._stop_stream()
        self.assertIsNone(p._screen.live, "流结束后不能留下 Live")
        self.assertEqual(p._screen.stream_text, "", "流结束后缓冲区要清空")


class TestModeCommand(unittest.IsolatedAsyncioTestCase):
    async def test_mode_switch(self):
        from mini_claude.entrypoints.commands import cmd_mode
        config = AgentConfig(
            model=ModelConfig(name="mock"), system_prompt="s",
            tools=["run_shell"], permission_mode="default",
        )
        loop = create_agent(
            config=config, run_config=RunConfig(),
            approval=AutoApproveHandler(), presenter=NullPresenter(),
            model=MockModel(["done"]),
        )
        policy = loop._policy
        self.assertEqual(policy._mode, "default")
        self.assertTrue(await handle_repl_command(loop, None, "/mode"))
        self.assertTrue(await handle_repl_command(loop, None, "/mode acceptEdits"))
        self.assertEqual(policy._mode, "acceptEdits")
        self.assertTrue(await handle_repl_command(loop, None, "/mode bypassPermissions"))
        self.assertEqual(policy._mode, "bypassPermissions")
        self.assertTrue(await handle_repl_command(loop, None, "/mode invalid"))  # 无效不崩
        self.assertEqual(policy._mode, "bypassPermissions")
        await handle_repl_command(loop, None, "/mode default")


class TestUnknownCommand(unittest.TestCase):
    def test_looks_like_command(self):
        from mini_claude.entrypoints.commands import looks_like_command as _looks_like_command
        self.assertTrue(_looks_like_command("/excute"))     # 拼错的命令 → 应本地拒绝
        self.assertTrue(_looks_like_command("/foo"))
        self.assertFalse(_looks_like_command("/tmp 是什么"))  # 正常提问 → 发给模型
        self.assertFalse(_looks_like_command("读一下 /tmp"))
        # 带参数的未知命令也要拦住（实测 `/model default` 原来被当普通消息发给模型）
        self.assertTrue(_looks_like_command("/model default"))
        self.assertTrue(_looks_like_command("/permissions"))
        self.assertFalse(_looks_like_command("/home/xiqian/proj 看一下"))  # 路径 → 发给模型
        self.assertFalse(_looks_like_command("/etc 里有什么"))             # 路径 → 发给模型

    def test_suggest_command(self):
        from mini_claude.entrypoints.commands import suggest_command as _suggest_command
        self.assertIn("/mode", _suggest_command("/model default"))
        self.assertIn("/execute", _suggest_command("/excute"))
        self.assertEqual(_suggest_command("/nonexistentcmd"), "")  # 差太远 → 不乱猜
        self.assertEqual(_suggest_command("/tmp"), "")             # 真实路径 → 不联想


class TestApprovalPreview(unittest.TestCase):
    def test_action_preview(self):
        from mini_claude.transport.approval import _action_preview
        self.assertEqual(_action_preview("run_shell", {"command": "pytest -q"}), "pytest -q")
        self.assertEqual(_action_preview("write_file", {"file_path": "a.py"}), "file_path: a.py")
        self.assertEqual(_action_preview("run_shell", {}), "")


class TestMarkupSafety(unittest.TestCase):
    def test_result_panel_escapes_markup(self):
        """含方括号的结果不应触发 rich MarkupError。"""
        from mini_claude.transport.presenter import _result_panel
        panel = _result_panel("[ERROR] line [x] and [/* c */]", "red")
        self.assertIsNotNone(panel)

    def test_presenter_renders_brackets_in_results(self):
        p = RichPresenter()
        p(ToolCallStarted(run_id="r1", call_id="c1", name="run_shell", args={"command": "echo"}))
        p(ToolCallCompleted(run_id="r1", call_id="c1", name="run_shell", ok=False,
                            result="[ERROR] [x] [/* content */]"))
        # 不抛异常即可


class TestRichPresenterSmoke(unittest.TestCase):
    def test_render_event_stream(self):
        p = RichPresenter()
        p(RunStarted(run_id="r1", task="task", cwd="/tmp"))
        p(ToolCallStarted(run_id="r1", call_id="c1", name="read_file", args={"file_path": "a.py"}))
        p(ToolCallCompleted(run_id="r1", call_id="c1", name="read_file", ok=True, result="content"))
        p(RunCompleted(run_id="r1", status=RunStatus.COMPLETED))
        # 事件流渲染不抛异常即可（输出走 rich console）


class TestReplUICommands(unittest.IsolatedAsyncioTestCase):
    async def _loop(self):
        config = AgentConfig(
            model=ModelConfig(name="mock"), system_prompt="s",
            tools=["run_shell"], permission_mode="default",
        )
        return create_agent(
            config=config, run_config=RunConfig(),
            approval=AutoApproveHandler(), presenter=NullPresenter(),
            model=MockModel(["done"]),
        )

    async def test_help(self):
        loop = await self._loop()
        self.assertTrue(await handle_repl_command(loop, None, "/help"))

    async def test_commands_without_session(self):
        """未聊过（session=None）时 / 命令也能用，且不崩（之前被误发到模型）。"""
        loop = await self._loop()
        self.assertTrue(await handle_repl_command(loop, None, "/help"))
        self.assertTrue(await handle_repl_command(loop, None, "/compact"))
        self.assertTrue(await handle_repl_command(loop, None, "/restore 1"))
        self.assertTrue(await handle_repl_command(loop, None, "/stats"))

    async def test_verbose_toggle(self):
        """/verbose 切换工具结果展开/折叠（默认折叠，对齐 Codex）。"""
        presenter = RichPresenter()
        config = AgentConfig(
            model=ModelConfig(name="mock"), system_prompt="s",
            tools=["run_shell"], permission_mode="default",
        )
        loop = create_agent(
            config=config, run_config=RunConfig(),
            approval=AutoApproveHandler(), presenter=presenter,
            model=MockModel(["done"]),
        )
        self.assertFalse(presenter._show_results)      # 默认折叠
        self.assertTrue(await handle_repl_command(loop, None, "/verbose"))
        self.assertTrue(presenter._show_results)
        self.assertTrue(await handle_repl_command(loop, None, "/verbose"))
        self.assertFalse(presenter._show_results)

    async def test_status(self):
        loop = await self._loop()

        class _Plan:
            is_active = False
            path = None

        cmd_status(loop, None, _Plan())   # 不抛异常


class TestWaitIndicator(unittest.TestCase):
    """等待提示（W6-T2）：模型调用的静默期必须有反馈，且任何收尾路径都不留残影。

    用最小终端模拟器断言"屏幕上现在有什么"——渲染问题在沙箱里没法用眼睛看，
    只能这样离线验证（与 B13 的复现方式一致）。
    """

    def setUp(self):
        self._presenters = []

    def tearDown(self):
        # Live 活动时 Rich 会劫持 sys.stdout；测试不能把它留给下一个用例
        for p in self._presenters:
            p._screen.end_stream()
            p._screen.set_busy(None)

    def _presenter(self, rows: int = 8, width: int = 40):
        term = Terminal(width=width, height=rows)
        console = Console(file=TerminalFile(term), force_terminal=True, width=width,
                          height=rows, no_color=True)
        p = RichPresenter(screen=Screen(console, interactive=True))
        self._presenters.append(p)
        return term, p

    def test_模型调用期间出现提示(self):
        from mini_claude.core.events import ModelCallCompleted, ModelCallStarted
        term, p = self._presenter()
        self.assertEqual([ln for ln in term.visible if ln], [], "开始时屏幕应当是空的")
        p(ModelCallStarted(run_id="r1"))
        self.assertEqual(len(term.lines_with("等待模型…")), 1)
        p(ModelCallCompleted(run_id="r1", content=None))
        self.assertEqual([ln for ln in term.visible if ln], [], "结束后不留残影")

    def test_首个delta让位给流式(self):
        from mini_claude.core.events import ModelCallStarted
        from mini_claude.core.protocols import Delta
        term, p = self._presenter()
        p(ModelCallStarted(run_id="r1"))
        p.render_delta(Delta(text="hello"))
        self.assertEqual([ln for ln in term.visible if ln], ["hello"])
        self.assertIsNone(p._screen.busy, "有内容了，提示必须让位")
        p._stop_stream()

    def test_重试期间提示留着(self):
        """退避也是"在等"：重试行打上方，提示继续转。"""
        from mini_claude.core.events import ModelCallCompleted, ModelCallRetried, ModelCallStarted
        term, p = self._presenter()
        p(ModelCallStarted(run_id="r1"))
        p(ModelCallRetried(run_id="r1", attempt=1, max_attempts=2, delay_s=4.2,
                           category="rate_limit", status_code=429))
        visible = [ln for ln in term.visible if ln]
        self.assertTrue(any("限流(429)" in ln for ln in visible))
        self.assertEqual(len(term.lines_with("等待模型…")), 1, "退避期间仍在等")
        p(ModelCallCompleted(run_id="r1", content=None))
        self.assertEqual(term.lines_with("等待模型…"), [])

    def test_失败收尾不留残影(self):
        from mini_claude.core.events import ModelCallStarted, RunCompleted
        term, p = self._presenter()
        p(ModelCallStarted(run_id="r1"))
        p(RunCompleted(run_id="r1", status=RunStatus.FAILED, error="boom"))
        self.assertEqual(term.lines_with("等待模型…"), [])

    def test_中止收尾不留残影(self):
        from mini_claude.core.events import ModelCallStarted, RunCompleted
        term, p = self._presenter()
        p(ModelCallStarted(run_id="r1"))
        p(RunCompleted(run_id="r1", status=RunStatus.ABORTED, error="interrupted"))
        self.assertEqual(term.lines_with("等待模型…"), [])

    def test_非TTY不发提示(self):
        import io
        from contextlib import redirect_stdout
        from mini_claude.core.events import ModelCallStarted
        console = Console(file=io.StringIO(), force_terminal=False, width=40)
        p = RichPresenter(screen=Screen(console, interactive=False))
        buf = io.StringIO()
        with redirect_stdout(buf):
            p(ModelCallStarted(run_id="r1"))
        self.assertEqual(buf.getvalue(), "", "管道/CI 下不该有动画")


class TestRunAbortRendering(unittest.TestCase):
    """收尾行要带中止原因（不然用户只能靠 "Error:" 那行才知道为什么停）。"""

    def test_aborted_line_shows_reason(self):
        from mini_claude.core.events import RunCompleted

        presenter = RichPresenter(streaming=False)
        event = RunCompleted(
            run_id="r1", status=RunStatus.ABORTED, error="turn limit reached (2/2)"
        )
        with mock.patch.object(presenter._console, "print") as printed:
            presenter(event)
        out = " ".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("aborted", out)
        self.assertIn("turn limit reached (2/2)", out)

    def test_completed_line_has_no_reason(self):
        from mini_claude.core.events import RunCompleted

        presenter = RichPresenter(streaming=False)
        with mock.patch.object(presenter._console, "print") as printed:
            presenter(RunCompleted(run_id="r1", status=RunStatus.COMPLETED))
        out = " ".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("completed", out)
        self.assertNotIn("—", out)


class TestReplEmptyInput(unittest.IsolatedAsyncioTestCase):
    """回归：空回车不能把 REPL 关掉（实测误触 Enter 就退出了会话）。"""

    async def test_empty_enter_does_not_quit(self):
        from mini_claude.entrypoints import repl
        from mini_claude.session.manager import SessionManager

        tasks = []

        class FakeLoop:
            model_name = "mock"
            permission_mode = "default"
            _policy = None
            stats_ledger = None

            def __init__(self):
                self.session = SessionManager("")

            async def run(self, run, task, prompt, session=None, run_config=None):
                tasks.append(task)
                self.session.add_user(task)

        answers = iter(["", "   ", "做点事"])

        def fake_input(_prompt=""):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError

        with mock.patch.object(repl, "_HAS_PT", False), \
             mock.patch("mini_claude.entrypoints.ui.render_logo"), \
             mock.patch.object(repl, "save_session"), \
             mock.patch.object(repl, "load_session_data", return_value=None), \
             mock.patch.object(repl._console, "print"), \
             mock.patch("builtins.input", side_effect=fake_input):
            await repl.run_repl(FakeLoop(), "sys")

        # 两次空回车之后，第三句仍然被执行 → 说明前面没退出
        self.assertEqual(tasks, ["做点事"])


class TestReplExitKeys(unittest.IsolatedAsyncioTestCase):
    """退出键：Ctrl+C 一次即退（对齐 Codex）；Ctrl+D 在终端里不再退出；管道 EOF 仍结束。"""

    async def _run(self, answers, *, tty):
        from mini_claude.entrypoints import repl
        from mini_claude.session.manager import SessionManager

        tasks = []

        class FakeLoop:
            model_name = "mock"
            permission_mode = "default"
            _policy = None
            stats_ledger = None

            def __init__(self):
                self.session = SessionManager("")

            async def run(self, run, task, prompt, session=None, run_config=None):
                tasks.append(task)
                self.session.add_user(task)

        queue = iter(answers)

        def fake_input(_prompt=""):
            try:
                nxt = next(queue)
            except StopIteration:
                raise EOFError
            if isinstance(nxt, type) and issubclass(nxt, BaseException):
                raise nxt
            return nxt

        # 必须在 patch 生效的 with 里 await：协程体是在 await 时才执行的
        with mock.patch.object(repl, "_HAS_PT", False), \
             mock.patch.object(repl, "_stdin_is_tty", return_value=tty), \
             mock.patch("mini_claude.entrypoints.ui.render_logo"), \
             mock.patch.object(repl, "save_session"), \
             mock.patch.object(repl, "load_session_data", return_value=None), \
             mock.patch.object(repl._console, "print"), \
             mock.patch("builtins.input", side_effect=fake_input):
            await repl.run_repl(FakeLoop(), "sys")
        return tasks

    async def test_ctrl_c_exits_immediately(self):
        tasks = await self._run([KeyboardInterrupt, "不该被执行"], tty=True)
        self.assertEqual(tasks, [])          # 一次 Ctrl+C 就退出了

    async def test_ctrl_d_at_tty_does_not_exit(self):
        tasks = await self._run([EOFError, "做点事", "exit"], tty=True)
        self.assertEqual(tasks, ["做点事"])   # Ctrl+D 之后还能继续用

    async def test_eof_on_pipe_exits(self):
        """管道/重定向：EOF = 输入真的没了，必须结束（否则会空转）。"""
        tasks = await self._run(["做点事"], tty=False)
        self.assertEqual(tasks, ["做点事"])

    async def test_exit_command(self):
        tasks = await self._run(["/exit", "不该被执行"], tty=True)
        self.assertEqual(tasks, [])


class TestReplSurvivesRunAbort(unittest.IsolatedAsyncioTestCase):
    """回归：保护性中止（预算/超时）不能把整个 REPL 带崩 —— 必须回到提示符，下一轮还能跑。

    背景：`loop.run()` 对中止抛 RunAborted；这条异常一路逃到 run_cli 的兜底
    `except Exception` → 整个 REPL 直接退出（实测 `--max-turns 2` 触发）。
    """

    async def test_abort_returns_to_prompt_and_next_turn_runs(self):
        from mini_claude.entrypoints import repl
        from mini_claude.runtime.loop import RunAborted
        from mini_claude.session.manager import SessionManager

        tasks = []

        class FakeLoop:
            model_name = "mock"
            permission_mode = "default"
            _policy = None
            stats_ledger = None

            def __init__(self):
                self.session = SessionManager("")

            async def run(self, run, task, prompt, session=None, run_config=None):
                tasks.append(task)
                raise RunAborted("turn limit reached (2/2)")

        answers = iter(["做点事", "再试一次"])

        def fake_input(_prompt=""):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError

        printed: list[str] = []
        with mock.patch.object(repl, "_HAS_PT", False), \
             mock.patch("mini_claude.entrypoints.ui.render_logo"), \
             mock.patch.object(repl, "save_session") as saved, \
             mock.patch.object(repl, "load_session_data", return_value=None), \
             mock.patch.object(repl._console, "print",
                               side_effect=lambda *a, **k: printed.append(str(a[0]) if a else "")), \
             mock.patch("builtins.input", side_effect=fake_input):
            await repl.run_repl(FakeLoop(), "sys")

        self.assertEqual(tasks, ["做点事", "再试一次"])   # 中止后还能再跑一轮
        self.assertTrue(saved.called)                    # 中止的历史照常落盘
        self.assertTrue(any("已中止" in line for line in printed), printed)


if __name__ == "__main__":
    unittest.main()
