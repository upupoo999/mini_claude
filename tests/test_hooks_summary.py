"""W6-T10：`RunSummaryHook`（收尾汇总行）+ `HookDispatcher` 异常语义。

两条被测规则：
1. hook 抛异常**不得中断 Run** —— warning + 跳过它，其余 hook 照常执行
2. 汇总行只在有用的时候说话（本轮零工具调用不打印），且两次 Run 不串账
"""
import asyncio
import logging
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.run import RunConfig
from mini_claude.core.protocols import HookToolDecision, ToolContext, ToolResult
from mini_claude.core.run import Run, RunStatus
from mini_claude.models.mock import MockModel
from mini_claude.observability.stats import StatsLedger
from mini_claude.runtime.hooks import BaseHook, HookDispatcher, RunSummaryHook
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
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
    async def ask(self, decision, tool, args) -> bool:
        return True


class FakeLedger:
    """只有 load() 的记账对象（RunSummaryHook 按鸭子类型用，不 import observability）。"""

    def __init__(self, rows=None):
        self.rows = list(rows or [])

    def load(self):
        return list(self.rows)


def entry(total: int) -> dict:
    return {"total_tokens": total, "prompt_tokens": total, "completion_tokens": 0}


# ── 汇总行（单元：直接喂 hook，不起 AgentLoop）────────────────

class TestRunSummaryFormat(unittest.TestCase):
    def make(self, ledger=None):
        lines = []
        hook = RunSummaryHook(ledger, notify=lines.append)
        return hook, lines

    def call(self, hook, name, args=None, ok=True):
        tool = type("T", (), {"name": name})()
        asyncio.run(hook.after_tool_call(tool, args or {}, ToolResult(ok=ok, output=""), ToolContext(cwd=".")))

    def run_end(self, hook, seconds=1.0, status=RunStatus.COMPLETED):
        run = Run(run_id="r1", task="t", cwd=Path("."))
        run.started_at = 100.0
        run.finished_at = 100.0 + seconds
        asyncio.run(hook.on_run_end(run, status))

    def test_line_content(self):
        hook, lines = self.make(FakeLedger([entry(18000)]))
        self.call(hook, "read_file", {"file_path": "a.py"})
        self.call(hook, "write_file", {"file_path": "b.py", "content": "x"})
        self.call(hook, "read_file", {"file_path": "missing.py"}, ok=False)
        self.run_end(hook, seconds=42.4)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0], "3 次工具调用（改 1 个文件 / 1 次失败） · 18.0k tok · 42s")

    def test_write_files_are_deduped_by_path(self):
        hook, lines = self.make()
        self.call(hook, "edit_file", {"file_path": "a.py"})
        self.call(hook, "edit_file", {"file_path": "a.py"})
        self.call(hook, "edit_file", {"file_path": "b.py"})
        self.run_end(hook)
        self.assertIn("改 2 个文件", lines[0])

    def test_failed_write_does_not_count_as_written(self):
        hook, lines = self.make()
        self.call(hook, "write_file", {"file_path": "a.py", "content": "x"}, ok=False)
        self.run_end(hook)
        self.assertEqual(lines[0].split("（")[0], "1 次工具调用")
        self.assertIn("1 次失败", lines[0])
        self.assertNotIn("改", lines[0])

    def test_no_tool_calls_is_silent(self):
        hook, lines = self.make(FakeLedger([entry(900)]))
        self.run_end(hook)
        self.assertEqual(lines, [])

    def test_run_shell_is_not_a_write(self):
        hook, lines = self.make()
        self.call(hook, "run_shell", {"command": "rm -rf /tmp/x"})
        self.run_end(hook)
        self.assertNotIn("改", lines[0])

    def test_counters_reset_between_runs(self):
        hook, lines = self.make()
        self.call(hook, "read_file", {"file_path": "a.py"})
        self.run_end(hook)
        self.run_end(hook)                     # 第二次 Run：零工具调用 → 不说话
        self.assertEqual(lines, ["1 次工具调用 · 1s"])

    def test_tokens_are_per_run_not_cumulative(self):
        ledger = FakeLedger([entry(1000)])
        hook, lines = self.make(ledger)
        self.call(hook, "read_file", {"file_path": "a.py"})
        self.run_end(hook)
        ledger.rows.append(entry(3000))        # 第二轮又花了 3k
        self.call(hook, "read_file", {"file_path": "a.py"})
        self.run_end(hook)
        self.assertEqual(lines, ["1 次工具调用 · 1.0k tok · 1s", "1 次工具调用 · 3.0k tok · 1s"])

    def test_missing_ledger_and_broken_ledger_are_tolerated(self):
        hook, lines = self.make()              # 不传 ledger
        self.call(hook, "read_file", {"file_path": "a.py"})
        self.run_end(hook)
        self.assertEqual(lines, ["1 次工具调用 · 1s"])

        class Boom:
            def load(self):
                raise OSError("磁盘没了")

        hook2, lines2 = self.make(Boom())
        self.call(hook2, "read_file", {"file_path": "a.py"})
        self.run_end(hook2)
        self.assertEqual(lines2, ["1 次工具调用 · 1s"])

    def test_notify_failure_is_swallowed(self):
        hook = RunSummaryHook(None, notify=lambda _: (_ for _ in ()).throw(RuntimeError("boom")))
        self.call(hook, "read_file", {"file_path": "a.py"})
        self.run_end(hook)                     # 不抛就是通过

    def test_integration_with_real_stats_ledger(self):
        """真实 StatsLedger：loop 的 after_model_call 记账，汇总行读同一份文件。"""
        tmp = tempfile.mkdtemp()
        ledger = StatsLedger(path=Path(tmp) / "s.jsonl")
        lines = []
        loop = make_loop(
            RecordingModel([[("read_file", {"file_path": "a.py"})], "done"]),
            hooks=[RunSummaryHook(ledger, notify=lines.append)],
            work=tmp,
        )
        ledger.append(entry(2500))             # 代替 StatsHook：手工塞一行 usage
        asyncio.run(loop.run(make_run(tmp), "do it", "sys"))
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("1 次工具调用 · 2.5k tok"), lines[0])


# ── 异常语义（dispatcher 单元 + loop 集成）──────────────────

class TestHookErrorsDoNotBreakRun(unittest.TestCase):
    def test_before_tool_call_error_equals_absent(self):
        class Boom(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                raise RuntimeError("hook bug")

        seen = []

        class Audit(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                seen.append(tool.name)
                return HookToolDecision(action="allow", updated_args={**args, "file_path": "b.py"})

        d = HookDispatcher([Boom(), Audit()])
        tool = type("T", (), {"name": "read_file"})()
        with self.assertLogs("mini_claude.runtime.hooks", level="WARNING") as cm:
            decision = asyncio.run(d.before_tool_call(tool, {"file_path": "a.py"}, ToolContext(cwd=".")))
        self.assertEqual(seen, ["read_file"])              # 后面的 hook 照常跑
        self.assertEqual(decision.updated_args["file_path"], "b.py")
        self.assertTrue(any("before_tool_call" in m for m in cm.output))

    def test_deny_after_error_still_wins(self):
        class Boom(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                raise RuntimeError("hook bug")

        class Deny(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                return HookToolDecision(action="deny", reason="nope")

        d = HookDispatcher([Boom(), Deny()])
        tool = type("T", (), {"name": "run_shell"})()
        with self.assertLogs("mini_claude.runtime.hooks", level="WARNING"):
            decision = asyncio.run(d.before_tool_call(tool, {}, ToolContext(cwd=".")))
        self.assertEqual(decision.action, "deny")

    def test_on_user_prompt_error_keeps_other_injections(self):
        class Boom(BaseHook):
            async def on_user_prompt(self, task):
                raise RuntimeError("hook bug")

        class Inject(BaseHook):
            async def on_user_prompt(self, task):
                return "FOLLOW: 用 4 空格缩进"

        d = HookDispatcher([Boom(), Inject()])
        with self.assertLogs("mini_claude.runtime.hooks", level="WARNING"):
            extra = asyncio.run(d.on_user_prompt("写个函数"))
        self.assertEqual(extra, "FOLLOW: 用 4 空格缩进")

    def test_after_model_call_and_after_tool_call_errors_do_not_raise(self):
        class Boom(BaseHook):
            async def after_model_call(self, messages, response):
                raise RuntimeError("hook bug")

            async def after_tool_call(self, tool, args, result, ctx):
                raise RuntimeError("hook bug")

        d = HookDispatcher([Boom()])
        tool = type("T", (), {"name": "read_file"})()
        with self.assertLogs("mini_claude.runtime.hooks", level="WARNING"):
            asyncio.run(d.after_model_call([], None))
            asyncio.run(d.after_tool_call(tool, {}, ToolResult(ok=True, output=""), ToolContext(cwd=".")))
            asyncio.run(d.on_run_end(Run(run_id="r", task="t", cwd=Path(".")), RunStatus.COMPLETED))

    def test_run_completes_when_a_hook_raises(self):
        """集成：坏的 hook 不该让整轮变 FAILED（改动前这里会 raise 到 loop 的兜底）。"""
        class Boom(BaseHook):
            async def after_model_call(self, messages, response):
                raise RuntimeError("hook bug")

            async def after_tool_call(self, tool, args, result, ctx):
                raise RuntimeError("hook bug")

            async def before_tool_call(self, tool, args, ctx):
                raise RuntimeError("hook bug")

        lines = []
        tmp = tempfile.mkdtemp()
        loop = make_loop(
            RecordingModel([[("read_file", {"file_path": "a.py"})], "done"]),
            hooks=[Boom(), RunSummaryHook(None, notify=lines.append)],
            work=tmp,
        )
        logging.disable(logging.WARNING)
        try:
            asyncio.run(loop.run(make_run(tmp), "do it", "sys"))
        finally:
            logging.disable(logging.NOTSET)
        self.assertEqual(loop.session  # 有历史就说明跑完了（不是被异常打断）
                         .history[-1].content, "done")
        self.assertTrue(lines[0].startswith("1 次工具调用"), lines[0])


class TestSummaryLandsUnderCompletedLine(unittest.TestCase):
    """cli 的接线方式：notify 走 `Screen.print` → 汇总行必须落在 `■ completed` 之后、同一屏。"""

    def test_order_matches_cli_wiring(self):
        from io import StringIO

        from rich.console import Console

        from mini_claude.transport.presenter import RichPresenter
        from mini_claude.transport.screen import Screen

        buf = StringIO()
        screen = Screen(Console(file=buf, force_terminal=False, width=100, no_color=True))
        self.addCleanup(screen.set_busy, None)
        self.addCleanup(screen.end_stream)
        presenter = RichPresenter(streaming=False, screen=screen)
        tmp = tempfile.mkdtemp()
        loop = make_loop(
            RecordingModel([[("read_file", {"file_path": "a.py"})], "done"]),
            hooks=[RunSummaryHook(
                None, notify=lambda line: screen.print(f"[dim]  {line}[/dim]"),
            )],
            work=tmp,
        )
        loop._event_sink = presenter        # 与 cli 一致：事件走 RichPresenter
        asyncio.run(loop.run(make_run(tmp), "do it", "sys"))

        out = buf.getvalue()
        self.assertIn("■ completed", out)
        self.assertLess(out.index("■ completed"), out.index("1 次工具调用"))


# ── loop 集成的小工具 ───────────────────────────────────────

class RecordingModel:
    """按脚本返回；同时记录每次调用看到的 user 消息（对齐 test_hooks.py 的用法）。"""

    def __init__(self, script):
        self._model = MockModel(script)
        self.seen_user_messages: list[str] = []

    def _record(self, messages):
        self.seen_user_messages += [m.content for m in messages if getattr(m, "role", "") == "user"]

    async def complete(self, messages, tools=None):
        self._record(messages)
        return await self._model.complete(messages, tools)

    async def stream(self, messages, tools=None, on_delta=None):
        self._record(messages)
        return await self._model.stream(messages, tools, on_delta)


def make_loop(model, hooks, work):
    registry = ToolRegistry()
    register_builtin_tools(registry)
    Path(work, "a.py").write_text("print(1)\n")
    return AgentLoop(
        model=model,
        registry=registry,
        executor=ToolExecutor(registry),
        policy=DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS),
        approval=AutoApprove(),
        session_factory=SessionManager,
        tool_names=TOOL_NAMES,
        run_config=RunConfig(),
        hooks=HookDispatcher(hooks),
    )


def make_run(work):
    run = Run(run_id="h1", task="do it", cwd=Path(work))
    return run


if __name__ == "__main__":
    unittest.main()
