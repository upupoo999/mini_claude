"""重试可观测性：事件落盘 / REPL 一行 / loop 计数 / /stats。

用**真实的 `RetryingModelProvider`**（假时钟）驱动真实 `AgentLoop`：
这一条同时锁住"装饰器 → 上报回调 → 事件 → 计数"的整条接线，
而不只是各部件单测。
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from rich.console import Console

from mini_claude.config.paths import StoragePaths
from mini_claude.config.run import RunConfig
from mini_claude.core.errors import NetworkModelError, RateLimitedModelError
from mini_claude.core.events import ModelCallRetried, RunCompleted
from mini_claude.core.protocols import Delta, ModelResponse, Usage
from mini_claude.core.run import Run, RunStatus
from mini_claude.models.mock import MockModel
from mini_claude.models.retry import RetryingModelProvider
from mini_claude.observability.recorder import JsonlRecorder, event_to_dict
from mini_claude.observability.tracing import load_events_from_file
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry
from mini_claude.transport.presenter import RichPresenter, _retry_text
from mini_claude.transport.screen import Screen

CAPS = {"read_file": ToolCapabilities(read_only=True, plan_safe=True)}
TOOL_NAMES = ["read_file"]


def _event(**kw) -> ModelCallRetried:
    base = dict(
        run_id="r1", attempt=1, max_attempts=2, delay_s=4.2,
        category="rate_limit", status_code=429,
    )
    base.update(kw)
    return ModelCallRetried(**base)


class TestRetryEvent(unittest.TestCase):
    def test_字段齐全(self):
        e = _event()
        self.assertEqual((e.attempt, e.max_attempts, e.delay_s), (1, 2, 4.2))
        self.assertEqual((e.category, e.status_code), ("rate_limit", 429))

    def test_落盘到轨迹(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = JsonlRecorder(paths=StoragePaths(root=Path(tmp)))
            recorder(_event())
            # 读方入口：跳过首行版本头（W6-T11）
            rows = load_events_from_file(recorder.path_for("r1"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["type"], "ModelCallRetried")
        self.assertEqual(rows[0]["run_id"], "r1")
        for field in ("attempt", "max_attempts", "delay_s", "category", "status_code"):
            self.assertIn(field, rows[0])

    def test_序列化不带密钥(self):
        """事件里只有分类与参数，没有请求体 —— 轨迹文件可以放心分享。"""
        row = event_to_dict(_event())
        self.assertNotIn("api_key", json.dumps(row, ensure_ascii=False))


class TestPresenterLine(unittest.TestCase):
    def _presenter(self, *, interactive: bool = False) -> RichPresenter:
        # highlight=False：与 RichPresenter 自身一致，否则 rich 会给数字自动加粗，
        # 断言"限流(429)"这种连在一起的文本就会被打断
        console = Console(
            file=io.StringIO(), force_terminal=True, width=80,
            no_color=True, highlight=False,
        )
        return RichPresenter(screen=Screen(console, interactive=interactive))

    def test_渲染一行(self):
        p = self._presenter()
        p(_event())
        out = p._console.file.getvalue()
        self.assertIn("⟳", out)
        self.assertIn("限流(429)", out)
        self.assertIn("4.2s 后重试", out)
        self.assertIn("第 2/3 次", out)

    def test_次数按总尝试数说(self):
        """attempt=2 / max=3 → 这是第 3 次，共 4 次机会。"""
        self.assertIn("第 3/4 次", _retry_text(_event(attempt=2, max_attempts=3, delay_s=0.5)))

    def test_无状态码时不写括号(self):
        text = _retry_text(_event(category="network", status_code=None, delay_s=0.5))
        self.assertIn("网络错误，0.5s 后重试", text)
        self.assertNotIn("(", text)

    def test_渲染前先收尾流式(self):
        """重试行不能和 Live 抢屏（B13 的同类问题）。"""
        p = self._presenter(interactive=True)
        p._streaming = True
        p.render_delta(Delta(text="半截内容"))
        self.assertIsNotNone(p._screen.live, "前置条件：流式期间应该有 Live")
        p(_event())
        self.assertEqual(p._screen.stream_text, "")
        self.assertIsNone(p._screen.live, "提示行前必须先把 Live 收掉")


class _FlakyInner:
    """第一次失败、之后成功的 provider（被装饰器包住）。"""

    def __init__(self, fail_on=(1,), exc: BaseException | None = None):
        self.fail_on = set(fail_on)
        self.exc = exc or NetworkModelError("boom", status_code=503)
        self.calls = 0

    async def complete(self, messages, tools=None) -> ModelResponse:
        self.calls += 1
        if self.calls in self.fail_on:
            raise self.exc
        return ModelResponse(
            content="done", tool_calls=(), finish_reason="stop", usage=Usage(1, 2, 3)
        )

    async def stream(self, messages, tools=None, on_delta=None) -> ModelResponse:
        return await self.complete(messages, tools)


def _wrapped(fail_on=(1,), *, attempts: int = 2, exc: BaseException | None = None):
    """真实装饰器 + 假时钟（sleep 立即返回，测试零等待）。"""
    calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        calls.append(seconds)

    inner = _FlakyInner(fail_on, exc)
    provider = RetryingModelProvider(
        inner, attempts=attempts, max_elapsed_s=60.0,
        sleep=fake_sleep, monotonic=lambda: 0.0, jitter=lambda: 1.0,
    )
    return provider, inner, calls


class TestLoopCounter(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)
        self.executor = ToolExecutor(self.registry)
        self.policy = DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS)

    class _AutoApprove:
        async def ask(self, decision, tool, args) -> bool:
            return True

    def _loop(self, model, events: list | None = None) -> AgentLoop:
        return AgentLoop(
            model=model,
            registry=self.registry,
            executor=self.executor,
            policy=self.policy,
            approval=self._AutoApprove(),
            session_factory=SessionManager,
            tool_names=TOOL_NAMES,
            run_config=RunConfig(max_turns=5),
            event_sink=(events.append if events is not None else None),
        )

    async def test_重试上报进入事件与计数(self):
        provider, inner, slept = _wrapped()
        events: list = []
        loop = self._loop(provider, events)
        run = Run(run_id="r1", task="t", cwd=Path.cwd())
        await loop.run(run, "t", "sys")

        self.assertEqual(inner.calls, 2)
        self.assertEqual(slept, [0.5])
        self.assertEqual(loop.retry_count, 1)
        retried = [e for e in events if isinstance(e, ModelCallRetried)]
        self.assertEqual(len(retried), 1)
        self.assertEqual(retried[0].run_id, "r1")
        self.assertEqual((retried[0].attempt, retried[0].delay_s), (1, 0.5))
        self.assertEqual(retried[0].status_code, 503)
        self.assertEqual(run.status, RunStatus.COMPLETED)

    async def test_每次_run_重新绑定_run_id(self):
        # 第 1、3 次调用失败 → 两次 run 各重试一次
        provider, _, _ = _wrapped(fail_on=(1, 3))
        events: list = []
        loop = self._loop(provider, events)
        await loop.run(Run(run_id="r1", task="t", cwd=Path.cwd()), "t", "sys")
        await loop.run(Run(run_id="r2", task="t", cwd=Path.cwd()), "t", "sys")

        self.assertEqual(loop.retry_count, 2)          # 跨 run 累计（/stats 读它）
        ids = [e.run_id for e in events if isinstance(e, ModelCallRetried)]
        self.assertEqual(ids, ["r1", "r2"])            # 事件归属到各自的 run

    async def test_没有装饰器时不报错且计数为零(self):
        loop = self._loop(MockModel(["done"]))
        await loop.run(Run(run_id="r1", task="t", cwd=Path.cwd()), "t", "sys")
        self.assertEqual(loop.retry_count, 0)

    async def test_重试耗尽_run_以_FAILED_收尾且历史完好(self):
        provider, inner, _ = _wrapped(
            fail_on=(1, 2, 3), attempts=2,
            exc=RateLimitedModelError("429", status_code=429),
        )
        events: list = []
        loop = self._loop(provider, events)
        run = Run(run_id="r1", task="t", cwd=Path.cwd())

        with self.assertRaises(RateLimitedModelError):
            await loop.run(run, "t", "sys")

        self.assertEqual(inner.calls, 3)
        self.assertEqual(run.status, RunStatus.FAILED)
        self.assertEqual(type(events[-1]).__name__, "RunCompleted")
        self.assertEqual(events[-1].status, RunStatus.FAILED)
        self.assertIn("已重试 2 次", events[-1].error)
        # 历史配对不被破坏：每个 tool_call 都有结果（这里没有工具调用，故断言无孤儿）
        loop_calls = [
            tc.id for m in loop.session.history
            if getattr(m, "tool_calls", None) for tc in m.tool_calls
        ]
        answered = {m.tool_call_id for m in loop.session.history if m.role == "tool"}
        self.assertEqual(set(loop_calls) - answered, set())


class TestStatsLine(unittest.IsolatedAsyncioTestCase):
    async def test_stats_显示重试次数(self):
        from mini_claude.entrypoints.commands import cmd_stats

        provider, _, _ = _wrapped()
        events: list = []
        registry = ToolRegistry()
        register_builtin_tools(registry)
        loop = AgentLoop(
            model=provider, registry=registry, executor=ToolExecutor(registry),
            policy=DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS),
            approval=TestLoopCounter._AutoApprove(), session_factory=SessionManager,
            tool_names=TOOL_NAMES, run_config=RunConfig(max_turns=5),
            event_sink=events.append,
        )
        await loop.run(Run(run_id="r1", task="t", cwd=Path.cwd()), "t", "sys")

        # /stats 需要 ledger；这里只关心重试行，故给一个空账本
        from mini_claude.observability.stats import StatsLedger
        with tempfile.TemporaryDirectory() as tmp:
            loop.stats_ledger = StatsLedger(path=Path(tmp) / "s.jsonl", launch_id="s1")
            buf = io.StringIO()
            import mini_claude.entrypoints.commands as commands_mod
            original = commands_mod._console
            commands_mod._console = Console(
                file=buf, force_terminal=True, width=80, no_color=True, highlight=False
            )
            try:
                self.assertTrue(cmd_stats(loop))
            finally:
                commands_mod._console = original
        self.assertIn("retries", buf.getvalue())
        self.assertIn("1 次", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
