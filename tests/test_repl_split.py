"""入口层分家（W6-T4）—— 主循环 / 命令 / 呈现三个模块的边界。

为什么要测"文件结构"：拆分本身没有行为，靠功能用例守不住 —— 下次有人顺手把
一个命令实现塞回 `repl.py`，用例全绿而拆分白做。所以这里锁两条：
1. **预算**：`repl.py` 不再长回单体（design 定的是 ≤ 400 行）；
2. **依赖方向**：`ui` 不反向 import `commands` / `repl`（呈现层依赖命令层就会成环）。

顺带锁住拆分后新暴露的 `ui.toolbar_text` —— 它是常驻在屏幕底部的状态栏文案，
改坏了不容易被发现，正好在这里做离线断言。
"""
import unittest
from pathlib import Path

from mini_claude.entrypoints import ui

_ENTRYPOINTS = Path(ui.__file__).parent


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
        from mini_claude.core.todos import TodoBoard, parse_todos

        loop = _FakeLoop()
        board = TodoBoard()
        board.update(parse_todos([{"content": "a", "activeForm": "A", "status": "pending"}]))
        loop.todo_board = board
        ui.push_todos(loop)          # 没有 screen → 不抛
        ui.push_todos(loop, ())      # 显式传空也走同一路径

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


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
