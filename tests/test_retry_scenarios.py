"""W5 四幕场景（端到端，离线）：只换掉"最外面的 HTTP 一跳"。

`repl-scenarios.md` 里的四幕需要真机端口（沙箱禁止绑定 socket），这里把
`chat.completions.create` 换成脚本化的假传输层 —— 四幕里的错误**都用真实 `openai`
异常对象**抛出，其余全部是真的：

    OpenAIModelProvider（真实 serialize / 累加）
      → translate_error（真实翻译）
      → RetryingModelProvider（**真实退避等待**，不是假时钟）
      → AgentLoop（真实循环 / 历史 / 事件）
      → RichPresenter（真实渲染）+ JsonlRecorder（真实落盘）

于是这里能锁住四件真机要看的事：命令行数、等待时长、失败文案、轨迹条数、
以及"流式半截内容不重复输出"。
"""
from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import httpx2 as httpx
except ImportError:                      # pragma: no cover - 老版本用标准 httpx
    import httpx

from openai import APIConnectionError, AuthenticationError, RateLimitError
from rich.console import Console

from mini_claude.config.agent import ModelConfig
from mini_claude.config.paths import StoragePaths
from mini_claude.config.run import RunConfig
from mini_claude.core.errors import ModelCallError
from mini_claude.core.events import ModelCallRetried
from mini_claude.core.run import Run, RunStatus
from mini_claude.models.openai import OpenAIModelProvider
from mini_claude.models.retry import RetryingModelProvider
from mini_claude.observability.recorder import JsonlRecorder
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry
from mini_claude.transport.presenter import MultiSink, RichPresenter
from mini_claude.transport.screen import Screen

CAPS = {"read_file": ToolCapabilities(read_only=True, plan_safe=True)}
TOOL_NAMES = ["read_file"]
_REQ = httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions")


def _status_error(cls, status, *, headers=None, payload=None, message="provider error"):
    response = httpx.Response(status, headers=headers or {}, request=_REQ, json=payload or {})
    return cls(message, response=response, body=payload)


def _chunk(text=None, finish=None):
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(
            delta=SimpleNamespace(content=text, tool_calls=None), finish_reason=finish,
        )],
    )


def _usage_chunk():
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=5, completion_tokens=3, total_tokens=8,
            prompt_tokens_details=None, completion_tokens_details=None,
        ),
        choices=[],
    )


async def _ok_stream():
    for text in ("hello ", "from ", "fake"):
        yield _chunk(text)
    yield _chunk(finish="stop")
    yield _usage_chunk()


async def _cut_stream():
    """S4：吐两个 delta 后，连接被重置（SDK 会原样抛出传输层错误）。"""
    yield _chunk("hello ")
    yield _chunk("from ")
    raise httpx.ReadError("connection reset by peer")


class FakeTransport:
    """四幕的假传输层（假服务器行为的等价物）。"""

    def __init__(self, mode: str):
        self.mode = mode
        self.calls = 0

    async def __call__(self, **kwargs):
        self.calls += 1
        if self.mode == "refused":                      # S1：端口关着
            raise APIConnectionError(request=_REQ)
        if self.mode == "401":                          # S2：配置错
            raise _status_error(AuthenticationError, 401,
                                message="Error code: 401 - invalid api key")
        if self.mode == "429":                          # S3：限流（带 Retry-After）
            if self.calls == 1:
                raise _status_error(RateLimitError, 429, headers={"retry-after": "1"},
                                    payload={"error": {"code": "rate_limit"}})
            return _ok_stream()
        if self.mode == "cut":                          # S4：读到一半断流
            return _cut_stream()
        return _ok_stream()                             # ok：对照组


class Scenario:
    """一次场景运行的产物（输出 / 事件 / 轨迹 / 结果）。"""

    def __init__(self, output, deltas, events, run, error, retry_count, recorder, run_id):
        self.output = output
        self.deltas = deltas
        self.events = events
        self.run = run
        self.error = error
        self.retry_count = retry_count
        self.recorder = recorder
        self.run_id = run_id

    @property
    def retry_events(self) -> list[ModelCallRetried]:
        return [e for e in self.events if isinstance(e, ModelCallRetried)]

    def trace_rows(self) -> list[dict]:
        path = self.recorder.path_for(self.run_id)
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def run_scenario(mode: str, *, attempts: int = 2, tmp: str) -> Scenario:
    """真实 provider → 翻译 → 装饰器（真实退避）→ 真实 loop → 真实渲染 + 落盘。"""
    output = io.StringIO()
    presenter = RichPresenter(screen=Screen(
        Console(file=output, force_terminal=True, width=100, no_color=True, highlight=False),
        # 非交互：delta 走裸写 stdout（与真实管道/CI 一致），本场景只断言文本行
        interactive=False,
    ))
    recorder = JsonlRecorder(paths=StoragePaths(root=Path(tmp)))

    provider = OpenAIModelProvider(
        ModelConfig(name="fake", api_key="fake-key", base_url="http://127.0.0.1:1/v1")
    )
    transport = FakeTransport(mode)
    model = RetryingModelProvider(
        provider, attempts=attempts, max_elapsed_s=60.0
    )  # 真时钟：等多久就是多久

    registry = ToolRegistry()
    register_builtin_tools(registry)
    events: list = []
    deltas: list[str] = []

    class _Approve:
        async def ask(self, decision, tool, args) -> bool:
            return True

    loop = AgentLoop(
        model=model,
        registry=registry,
        executor=ToolExecutor(registry),
        policy=DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS),
        approval=_Approve(),
        session_factory=SessionManager,
        tool_names=TOOL_NAMES,
        run_config=RunConfig(max_turns=3),
        event_sink=MultiSink(presenter, recorder, events.append),
        delta_sink=deltas.append,
    )
    run = Run(run_id=f"scn-{mode}", task="你好", cwd=Path.cwd())
    error: BaseException | None = None
    with mock.patch.object(provider._client.chat.completions, "create", transport):
        try:
            await loop.run(run, "你好", "sys")
        except ModelCallError as exc:          # REPL 也是这么接的
            error = exc
    await provider.close()
    return Scenario(output.getvalue(), deltas, events, run, error,
                    loop.retry_count, recorder, run.run_id)


class TestScenario1NetworkRefused(unittest.IsolatedAsyncioTestCase):
    """S1：可重试错误 → 两行 ⟳ → 失败文案说清"重试了 2 次" → REPL 不退出。"""

    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.t0 = time.monotonic()
        self.scn = await run_scenario("refused", tmp=self.tmp)
        self.elapsed = time.monotonic() - self.t0

    async def test_两行重试提示(self):
        """渲染的秒数必须就是事件里的秒数（界面不许自己编）。"""
        self.assertEqual(self.scn.output.count("⟳"), 2)
        for ev in self.scn.retry_events:
            rendered = f"{ev.delay_s:.1f}s 后重试（第 {ev.attempt + 1}/{ev.max_attempts + 1} 次）"
            self.assertIn(rendered, self.scn.output)

    async def test_退避与抖动边界(self):
        """全抖动：第 n 次等待 ∈ (0, min(0.5·2ⁿ⁻¹, 8)] —— 只锁边界，不锁具体值。"""
        delays = [ev.delay_s for ev in self.scn.retry_events]
        self.assertEqual(len(delays), 2)
        self.assertGreater(delays[0], 0)
        self.assertLessEqual(delays[0], 0.5)
        self.assertGreater(delays[1], 0)
        self.assertLessEqual(delays[1], 1.0)

    async def test_等待是真实的墙钟(self):
        """这里用的是真时钟（不是假时钟）—— 睡够的总时长必须 ≥ 事件里报的等待。"""
        planned = sum(ev.delay_s for ev in self.scn.retry_events)
        self.assertGreaterEqual(self.elapsed, planned)
        self.assertLess(self.elapsed, planned + 2.0)

    async def test_失败文案分类清楚且含重试次数(self):
        self.assertIsInstance(self.scn.error, ModelCallError)
        text = str(self.scn.error)
        self.assertIn("网络错误", text)
        self.assertIn("已重试 2 次，共 3 次尝试", text)
        self.assertIn("base_url", text)                 # 下一步该做什么
        self.assertNotIn("fake-key", text)              # 不泄露密钥

    async def test_Run_以_FAILED_收尾且计数为二(self):
        self.assertEqual(self.scn.run.status, RunStatus.FAILED)
        self.assertEqual(self.scn.retry_count, 2)
        self.assertIn("■ failed", self.scn.output)

    async def test_轨迹里两条重试事件(self):
        rows = [r for r in self.scn.trace_rows() if r["type"] == "ModelCallRetried"]
        self.assertEqual([r["attempt"] for r in rows], [1, 2])
        self.assertEqual({r["category"] for r in rows}, {"network"})
        # 落盘的等待时长 == 事件里的，且都在抖动边界内
        self.assertEqual(
            [r["delay_s"] for r in rows], [ev.delay_s for ev in self.scn.retry_events]
        )
        self.assertLessEqual(rows[0]["delay_s"], 0.5)
        self.assertLessEqual(rows[1]["delay_s"], 1.0)


class TestScenario2Fatal(unittest.IsolatedAsyncioTestCase):
    """S2：401 是配置错 → 不重试、不走退避、文案指向 api_key。"""

    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.scn = await run_scenario("401", tmp=self.tmp)

    async def test_没有重试行(self):
        self.assertNotIn("⟳", self.scn.output)
        self.assertEqual(self.scn.retry_events, [])
        self.assertEqual(self.scn.retry_count, 0)

    async def test_失败文案指向配置(self):
        text = str(self.scn.error)
        self.assertIn("配置或请求错误", text)
        self.assertIn("401", text)
        self.assertIn("api_key", text)
        self.assertNotIn("已重试", text)

    async def test_密钥不出现在输出与轨迹(self):
        self.assertNotIn("fake-key", self.scn.output)
        self.assertNotIn("fake-key", json.dumps(self.scn.trace_rows(), ensure_ascii=False))


class TestScenario3RateLimit(unittest.IsolatedAsyncioTestCase):
    """S3：429 带 `Retry-After: 1` → 按服务端时间等 1s（不是本地 0.5s 退避）→ 成功。"""

    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.scn = await run_scenario("429", tmp=self.tmp)

    async def test_一行重试且用服务端等待时间(self):
        self.assertEqual(self.scn.output.count("⟳"), 1)
        self.assertIn("限流(429)，1.0s 后重试（第 2/3 次）", self.scn.output)
        self.assertEqual(self.scn.retry_events[0].delay_s, 1.0)   # 不是 0.5
        self.assertEqual(self.scn.retry_events[0].status_code, 429)

    async def test_重试后正常完成(self):
        self.assertIsNone(self.scn.error)
        self.assertEqual(self.scn.run.status, RunStatus.COMPLETED)
        self.assertIn("■ completed", self.scn.output)
        self.assertEqual(self.scn.retry_count, 1)
        self.assertEqual("".join(d.text for d in self.scn.deltas), "hello from fake")


class TestScenario4MidStreamCut(unittest.IsolatedAsyncioTestCase):
    """S4：流读到一半连接被重置 → **不重试**，界面也不重复输出半截内容。"""

    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.scn = await run_scenario("cut", tmp=self.tmp)

    async def test_不重试(self):
        self.assertNotIn("⟳", self.scn.output)
        self.assertEqual(self.scn.retry_events, [])
        self.assertEqual(self.scn.retry_count, 0)

    async def test_半截内容只输出一次(self):
        # 每个 delta 只到 UI 一次（若发生重试，这里会出现第二遍）
        self.assertEqual([d.text for d in self.scn.deltas], ["hello ", "from "])

    async def test_失败文案说明为何不重试(self):
        text = str(self.scn.error)
        self.assertIn("网络错误", text)                          # 传输层错误已被分类
        self.assertIn("流式已输出内容，不再重试", text)
        self.assertEqual(self.scn.run.status, RunStatus.FAILED)


class TestScenario5Rollback(unittest.IsolatedAsyncioTestCase):
    """S5：`attempts = 0`（装配时不包装饰器）→ 一次尝试即失败。"""

    async def test_不包装饰器时一次就失败(self):
        tmp = tempfile.mkdtemp()
        t0 = time.monotonic()
        scn = await run_scenario("refused", attempts=0, tmp=tmp)
        self.assertLess(time.monotonic() - t0, 0.5)               # 没有任何等待
        self.assertNotIn("⟳", scn.output)
        self.assertEqual(scn.retry_count, 0)
        self.assertEqual(scn.run.status, RunStatus.FAILED)


if __name__ == "__main__":
    unittest.main()
