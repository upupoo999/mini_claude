"""审批 × Live：真机渲染 bug 的回归（2026-09-21）。

现象（用户真机截图，当时 Run 期还有待办面板）：审批框被印到 Live 行**同一行**上，
之后那一块内容在回滚区里连刷十几份。根因是 `approval.py` 绕过了 Screen 这个"终端唯一写入者"：
它用自己的模块级 Console 打印审批框，又直接在 Live 活动期间调 `input()` ——
提示行与 tty 回声顶偏了 Live 的区域，Rich 之后每次刷新都只能重画第一行，
其余行被提交进回滚区（`tests/terminal.py` 回放 + pty 实测确认过损坏方向）。

修法两条，缺一不可：
1. 审批输出走 Screen（`screen.print`）；
2. `input()` 期间把 Live 停掉（`Screen.pause()` / `resume()`），结束后按当前状态重画一份。
"""
import asyncio
import io
import unittest
from unittest import mock

from rich.console import Console

from mini_claude.core.protocols import PermissionDecision
from mini_claude.tools.builtin import make_bash_tool
from mini_claude.transport import approval as approval_mod
from mini_claude.transport.approval import CLIApprovalHandler
from mini_claude.transport.screen import Screen
from tests.terminal import Terminal, TerminalFile


def _emu(rows: int = 14, width: int = 60):
    term = Terminal(width=width, height=rows)
    console = Console(
        file=TerminalFile(term), force_terminal=True, width=width, height=rows,
        no_color=True,
    )
    return term, Screen(console, interactive=True)


class _NoRaw:
    """替身：真 terminal_interrupt 会去动 stdin 的 termios（真终端下会起读线程）。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def unset_raw(self) -> None:
        self.calls.append("unset")

    def set_raw(self) -> None:
        self.calls.append("set")


class TestApprovalKeepsLiveSane(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.term, self.screen = _emu()
        self.term2 = None
        # 用**等待提示**把 Live 支起来：2026-09-21 起待办不再进 Live（只走状态栏），
        # 提示是 Live 现在唯一"平时不在、需要才出现"的内容。
        self.screen.set_busy("等待模型…")
        self.addCleanup(lambda: (self.screen.set_busy(None), self.screen.end_stream()))
        self.raw = _NoRaw()
        patcher = mock.patch.object(approval_mod, "terminal_interrupt", self.raw)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def _ask(self, answers, screen=None):
        handler = CLIApprovalHandler(screen=screen if screen is not None else self.screen)
        self.seen: list[bool] = []

        def fake_input(_prompt=""):
            # 拍下 input() 那一刻的 Live 状态 —— 这正是 bug 的核心断言
            self.seen.append(self.screen.live is None)
            return next(answers)

        with mock.patch("builtins.input", side_effect=fake_input):
            ok = await handler.ask(
                PermissionDecision(action="ask", reason="run_shell requires approval"),
                make_bash_tool(),
                {"command": "make test"},
            )
        return handler, ok

    async def test_input期间Live必须停_结束后恢复(self):
        _, ok = await self._ask(iter(["y"]))
        self.assertTrue(ok)
        self.assertEqual(self.seen, [True], "input() 期间 Live 必须是停的（否则回声顶偏区域）")
        self.assertIsNotNone(self.screen.live, "审批结束要把 Live 画回来")
        self.assertEqual(len(self.term.lines_with("等待模型…")), 1, "提示只许一份")

    async def test_审批框走Screen的唯一写入者(self):
        await self._ask(iter(["y"]))
        text = self.term.text()
        self.assertIn("run_shell requires approval", text)
        self.assertIn("make test", text)

    async def test_拒绝路径也要恢复Live(self):
        handler, ok = await self._ask(iter(["n", "别硬删，换个安全的写法"]))
        self.assertFalse(ok)
        self.assertEqual(handler.last_note, "别硬删，换个安全的写法")
        self.assertEqual(self.seen, [True, True], "追问说明时 Live 同样要停着")
        self.assertIsNotNone(self.screen.live)

    async def test_中断也恢复Live(self):
        """ESC/Ctrl+C 打断审批：finally 必须把 Live 画回来，否则 Live 内容就此消失。"""
        with mock.patch("builtins.input", side_effect=KeyboardInterrupt):
            ok = await CLIApprovalHandler(screen=self.screen).ask(
                PermissionDecision(action="ask", reason="x"), make_bash_tool(), {}
            )
        self.assertFalse(ok)
        self.assertIsNotNone(self.screen.live)

    async def test_没有要问的屏也能用(self):
        """向后兼容：不传 Screen（benchmark / 老调用点）仍走模块 Console，不炸。"""
        buf = Console(file=io.StringIO(), force_terminal=False, width=60)
        with mock.patch.object(approval_mod, "_console", buf), \
             mock.patch("builtins.input", return_value="y"):
            ok = await CLIApprovalHandler().ask(
                PermissionDecision(action="ask", reason="x"), make_bash_tool(), {}
            )
        self.assertTrue(ok)
        self.assertIn("x", buf.file.getvalue())


if __name__ == "__main__":
    unittest.main()
