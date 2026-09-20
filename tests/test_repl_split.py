"""入口层：模块边界（W6-T4）+ 输入循环 / 退出键 / `/` 命令的行为。

为什么要测"文件结构"：拆分本身没有行为，靠功能用例守不住 —— 下次有人顺手把
一个命令实现塞回 `repl.py`，用例全绿而拆分白做。所以这里锁两条：
1. **预算**：`repl.py` 不再长回单体（design 定的是 ≤ 400 行）；
2. **依赖方向**：`ui` 不反向 import `commands` / `repl`（呈现层依赖命令层就会成环）。

顺带锁住拆分后新暴露的 `ui.toolbar_text` —— 它是常驻在屏幕底部的状态栏文案，
改坏了不容易被发现，正好在这里做离线断言。

后半部分（原 `test_ui.py` 的「REPL 批」）是同一个模块的行为面：REPL 在哪结束
（空回车 / Ctrl+C / Ctrl+D / 管道 EOF）、中止之后能不能接着聊、`/` 命令认不认。
它们都通过 `tests.harness.run_repl_once` 跑，终端交互全被截流，不会漏到真 stdout。
"""
import io
import unittest
from pathlib import Path
from unittest import mock

from rich.console import Console

from mini_claude.entrypoints import ui
from mini_claude.transport.screen import Screen
from tests import harness

_ENTRYPOINTS = Path(ui.__file__).parent


def _quiet_screen() -> Screen:
    """不往真 stdout 写的 Screen —— 命令/呈现的输出走它，测试输出才干净。"""
    return Screen(Console(file=io.StringIO(), force_terminal=False, width=60))


def _lines(name: str) -> int:
    return len((_ENTRYPOINTS / name).read_text(encoding="utf-8").splitlines())


class TestReplModuleSplit(unittest.TestCase):
    def test_主循环在预算内(self):
        n = _lines("repl.py")
        self.assertLessEqual(n, 400, f"repl.py 又长回 {n} 行了：新逻辑该进 commands/ui 或新模块")

    def test_命令与呈现各自成模块(self):
        self.assertGreater(_lines("commands.py"), 100, "命令实现应当集中在这里")
        self.assertGreater(_lines("ui.py"), 50, "banner/状态栏/计划指引应当集中在这里")

    def test_ui_不反向依赖(self):
        src = (_ENTRYPOINTS / "ui.py").read_text(encoding="utf-8")
        self.assertNotIn("entrypoints.commands", src, "呈现层不许依赖命令层（会成环）")
        self.assertNotIn("entrypoints.repl", src, "呈现层不许依赖主循环")

    def test_命令实现在commands里_主循环只剩接线(self):
        from mini_claude.entrypoints import commands, repl

        src = (_ENTRYPOINTS / "repl.py").read_text(encoding="utf-8")
        self.assertNotIn("\ndef cmd_", src, "命令实现不该在主循环里定义")
        self.assertNotIn("\nasync def handle_repl_command", src)
        # 主循环 import 的是同一个函数对象（不是复制一份、也不是包了一层）
        self.assertIs(repl.cmd_status, commands.cmd_status)
        self.assertIs(repl.handle_repl_command, commands.handle_repl_command)

    def test_主循环对外只有_run_repl(self):
        """`cli.py` 只 import 这一个入口；其余名字变化不该惊动调用方。"""
        from mini_claude.entrypoints import repl

        self.assertTrue(callable(repl.run_repl))


class _FakeLedger:
    def summary(self):
        return {"total_tokens": 1234}


class _FakeLoop:
    model_name = "mock"
    permission_mode = "default"
    _policy = None
    stats_ledger = None


class TestToolbarText(unittest.TestCase):
    """底部状态栏文案：`<b>mode</b> [PLAN] | model 1234 tok`。"""

    def _plan(self, active: bool = False):
        from mini_claude.entrypoints.plan import PlanState

        plan = PlanState("sys")
        plan.active = active
        return plan

    def test_无账本时只有模式与模型(self):
        self.assertEqual(
            ui.toolbar_text(_FakeLoop(), self._plan(), default_mode="default", default_model="mock"),
            "<b>default</b> | mock",
        )

    def test_带token与plan标记(self):
        loop = _FakeLoop()
        loop.stats_ledger = _FakeLedger()
        self.assertEqual(
            ui.toolbar_text(loop, self._plan(active=True), default_mode="default", default_model="mock"),
            "<b>default</b> [PLAN] | mock 1234 tok",
        )

    def test_有板子时面板排在状态行之前(self):
        from mini_claude.core.todos import TodoBoard, parse_todos

        loop = _FakeLoop()
        board = TodoBoard()
        board.update(parse_todos([
            {"content": "fix <a> bug", "activeForm": "Fixing", "status": "in_progress"},
        ]))
        loop.todo_board = board

        lines = ui.toolbar_text(
            loop, self._plan(), default_mode="default", default_model="mock"
        ).splitlines()
        self.assertEqual(lines[0], "☑ 0/1 completed · fix &lt;a&gt; bug", "面板在前")
        self.assertEqual(lines[-1], "<b>default</b> | mock", "状态行永远在最后")
        self.assertNotIn("<a>", "\n".join(lines),
                         "待办是模型写的：< > 必须转义，否则被 prompt_toolkit 当标签解析")

    def test_面板行数有上限(self):
        from mini_claude.core.todos import TodoBoard, parse_todos

        loop = _FakeLoop()
        board = TodoBoard()
        board.update(parse_todos([
            {"content": f"t{i}", "activeForm": f"T{i}", "status": "pending"} for i in range(9)
        ]))
        loop.todo_board = board

        lines = ui.toolbar_text(
            loop, self._plan(), default_mode="default", default_model="mock"
        ).splitlines()
        self.assertEqual(len(lines), 1 + ui.TOOLBAR_TODO_LINES + 1, "摘要 + 待办行 + 状态行")
        self.assertEqual(lines[-2], "... (+6 more)", "超出的收成一行提示")

    def test_push_todos_没有屏幕时静默(self):
        """没接屏幕（headless / 未接线）时推待办 = 空操作：不抛，也不往终端写任何东西。"""
        import io

        from mini_claude.core.todos import TodoBoard, parse_todos

        loop = _FakeLoop()
        board = TodoBoard()
        board.update(parse_todos([{"content": "a", "activeForm": "A", "status": "pending"}]))
        loop.todo_board = board
        written = io.StringIO()
        with mock.patch.object(
            ui._console, "print", side_effect=lambda *a, **k: written.write(str(a[0]))
        ):
            ui.push_todos(loop)          # 没有 screen → 不抛
            ui.push_todos(loop, ())      # 显式传空也走同一路径
        self.assertEqual(written.getvalue(), "", "拿不到屏幕时不该往真终端写")

    def test_push_todos_把板子推给屏幕(self):
        from mini_claude.core.todos import TodoBoard, parse_todos

        pushed: list = []

        class _Screen:
            def set_todos(self, todos):
                pushed.append(tuple(todos))

        loop = _FakeLoop()
        board = TodoBoard()
        board.update(parse_todos([{"content": "a", "activeForm": "A", "status": "pending"}]))
        loop.todo_board = board
        loop.screen = _Screen()

        ui.push_todos(loop)                      # 默认读板子
        ui.push_todos(loop, board.todos)         # 显式传值
        ui.push_todos(loop, ())                  # 清面板
        self.assertEqual([len(p) for p in pushed], [1, 1, 0])

    def test_模式取运行中的实时值而非启动值(self):
        class _Policy:
            _mode = "bypassPermissions"

        loop = _FakeLoop()
        loop._policy = _Policy()
        self.assertIn("<b>bypassPermissions</b>", ui.toolbar_text(
            loop, self._plan(), default_mode="default", default_model="mock",
        ))


# ── 入口层：输入循环 / 退出键 / 命令 ────────────────────────────
# 原 `test_ui.py` 的「REPL 批」按主题并进来：它们测的都是 `entrypoints/repl.py`
# 的行为（在哪结束、中断后能不能接着聊、`/` 命令认不认），与上面的模块边界同属入口层。

class TestReplEmptyInput(unittest.IsolatedAsyncioTestCase):
    """回归：空回车不能把 REPL 关掉（实测误触 Enter 就退出了会话）。"""

    async def test_empty_enter_does_not_quit(self):
        result = await harness.run_repl_once(["", "   ", "做点事"])

        # 两次空回车之后，第三句仍然被执行 → 说明前面没退出
        self.assertEqual(result.tasks, ["做点事"])


class TestReplExitKeys(unittest.IsolatedAsyncioTestCase):
    """退出键：Ctrl+C 一次即退（对齐 Codex）；Ctrl+D 在终端里不再退出；管道 EOF 仍结束。"""

    async def test_ctrl_c_exits_immediately(self):
        result = await harness.run_repl_once([KeyboardInterrupt, "不该被执行"], tty=True)
        self.assertEqual(result.tasks, [])          # 一次 Ctrl+C 就退出了

    async def test_ctrl_d_at_tty_does_not_exit(self):
        result = await harness.run_repl_once([EOFError, "做点事", "exit"], tty=True)
        self.assertEqual(result.tasks, ["做点事"])   # Ctrl+D 之后还能继续用

    async def test_eof_on_pipe_exits(self):
        """管道/重定向：EOF = 输入真的没了，必须结束（否则会空转）。"""
        result = await harness.run_repl_once(["做点事"], tty=False)
        self.assertEqual(result.tasks, ["做点事"])

    async def test_exit_command(self):
        result = await harness.run_repl_once(["/exit", "不该被执行"], tty=True)
        self.assertEqual(result.tasks, [])


class TestReplSurvivesRunAbort(unittest.IsolatedAsyncioTestCase):
    """回归：保护性中止（预算/超时）不能把整个 REPL 带崩 —— 必须回到提示符，下一轮还能跑。

    背景：`loop.run()` 对中止抛 RunAborted；这条异常一路逃到 run_cli 的兜底
    `except Exception` → 整个 REPL 直接退出（实测 `--max-turns 2` 触发）。
    """

    async def test_abort_returns_to_prompt_and_next_turn_runs(self):
        from mini_claude.runtime.loop import RunAborted

        async def _abort(loop, task, session):
            raise RunAborted("turn limit reached (2/2)")

        result = await harness.run_repl_once(["做点事", "再试一次"], on_run=_abort)

        self.assertEqual(result.tasks, ["做点事", "再试一次"])   # 中止后还能再跑一轮
        self.assertTrue(result.saved.called)                   # 中止的历史照常落盘
        self.assertTrue(
            any("已中止" in line for line in result.printed), result.printed
        )


class TestReplCommands(unittest.IsolatedAsyncioTestCase):
    """`/` 命令的接线：`/mode` / `/help` / `/verbose` / `/status` 与未知命令的本地拒绝。

    这些命令由 `entrypoints/commands.py` 实现、`repl` 只做接线（见
    `TestReplModuleSplit`）；这里锁的是"接上了、生效了、且不崩"。
    """

    def setUp(self):
        # 命令都往 `ui._console` 打（repl / ui / commands 共用同一个实例）——
        # 截流下来，测试输出里才不会混进 `/help` 的正文
        self.printed: list[str] = []
        patcher = mock.patch.object(
            ui._console, "print",
            side_effect=lambda *a, **k: self.printed.append(str(a[0]) if a else ""),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def _loop(self, presenter=None):
        from mini_claude.bootstrap.agent_factory import create_agent
        from mini_claude.config.agent import AgentConfig, ModelConfig
        from mini_claude.config.run import RunConfig
        from mini_claude.models.mock import MockModel
        from mini_claude.transport.approval import AutoApproveHandler
        from mini_claude.transport.presenter import NullPresenter

        config = AgentConfig(
            model=ModelConfig(name="mock"), system_prompt="s",
            tools=["run_shell"], permission_mode="default",
        )
        return create_agent(
            config=config, run_config=RunConfig(),
            approval=AutoApproveHandler(), presenter=presenter or NullPresenter(),
            model=MockModel(["done"]),
        )

    async def test_mode_switch(self):
        from mini_claude.entrypoints.commands import handle_repl_command

        loop = await self._loop()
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

    async def test_commands_without_session(self):
        """未聊过（session=None）时 / 命令也能用，且不崩（之前被误发到模型）。"""
        from mini_claude.entrypoints.commands import handle_repl_command

        loop = await self._loop()
        self.assertTrue(await handle_repl_command(loop, None, "/help"))
        self.assertTrue(await handle_repl_command(loop, None, "/compact"))
        self.assertTrue(await handle_repl_command(loop, None, "/restore 1"))
        self.assertTrue(await handle_repl_command(loop, None, "/stats"))

    async def test_verbose_toggle(self):
        """/verbose 切换工具结果展开/折叠（默认折叠，对齐 Codex）。"""
        from mini_claude.entrypoints.commands import handle_repl_command
        from mini_claude.transport.presenter import RichPresenter

        presenter = RichPresenter(streaming=False, screen=_quiet_screen())
        loop = await self._loop(presenter=presenter)

        self.assertFalse(presenter._show_results)      # 默认折叠
        self.assertTrue(await handle_repl_command(loop, None, "/verbose"))
        self.assertTrue(presenter._show_results)
        self.assertTrue(await handle_repl_command(loop, None, "/verbose"))
        self.assertFalse(presenter._show_results)

    async def test_status(self):
        from mini_claude.entrypoints.commands import cmd_status

        loop = await self._loop()

        class _Plan:
            is_active = False
            path = None

        cmd_status(loop, None, _Plan())

        self.assertIn("Status", self.printed[0])
        self.assertTrue(any("mode" in line for line in self.printed), self.printed)


class TestUnknownCommand(unittest.TestCase):
    """拼错的 `/` 命令本地拒绝（不能当成提问发给模型 → 模型误执行）。"""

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


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
