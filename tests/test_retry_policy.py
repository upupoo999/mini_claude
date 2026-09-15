git add mini_claude/config/run.py mini_claude/config/specs.py mini_claude/entrypoints/cli.py tests/test_config_toml.py tests/test_retry_policy.py
  git commit -m "W5-T4 config: [retry] section (attempts, max_elapsed_s) wired into RunConfig""""重试策略单测：假时钟 + 假 provider —— 零真实等待、零网络、零真实 key。

锁四件事：
1. 退避序列（指数 + 抖动 + 封顶）与 `Retry-After` 优先；
2. 预算（累计等待 / 总耗时）到顶就**不空等**，直接失败并说明原因；
3. 流式一旦吐过 delta 就不再重试（否则界面重复输出）；
4. 不可重试 / 未知异常一律原样抛出。
"""
from __future__ import annotations

import unittest
from dataclasses import dataclass

from mini_claude.core.errors import (
    CATEGORY_NETWORK,
    FatalModelError,
    NetworkModelError,
    RateLimitedModelError,
)
from mini_claude.core.protocols import Delta, ModelResponse, Usage
from mini_claude.config.run import RunConfig
from mini_claude.models.retry import (
    BASE_DELAY_S,
    DEFAULT_ATTEMPTS,
    DEFAULT_MAX_ELAPSED_S,
    MAX_DELAY_S,
    RetryingModelProvider,
)


class TestDefaults(unittest.TestCase):
    """防漂移：装饰器默认值必须等于配置默认值（否则"没配"和"配了默认"行为不同）。"""

    def test_默认值与_RunConfig_一致(self):
        cfg = RunConfig()
        self.assertEqual(DEFAULT_ATTEMPTS, cfg.retry_attempts)
        self.assertEqual(DEFAULT_MAX_ELAPSED_S, cfg.retry_max_elapsed_s)


# ─── 假件 ────────────────────────────────────────────────────────

class FakeClock:
    """假时钟：sleep 只记时长并推进时间；monotonic 读它。"""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        """模拟"这次尝试本身很慢"。"""
        self.now += seconds


@dataclass
class FailAfterDeltas:
    """流式：先吐一段文本，再抛错（半截已到 UI 的场景）。"""

    text: str
    exc: BaseException


@dataclass
class SlowFail:
    """这次尝试本身很慢（比如超时 30s），然后失败。"""

    exc: BaseException
    seconds: float


def _resp(text: str) -> ModelResponse:
    return ModelResponse(
        content=text, tool_calls=(), finish_reason="stop", usage=Usage(1, 2, 3)
    )


class FakeModel:
    """按脚本行事的 provider。

    脚本项：异常 → 抛；`str` → 流式吐字后成功；`FailAfterDeltas` → 吐完再抛；
    `SlowFail` → 推进假时钟后抛；脚本用完 → 返回 "done"。
    """

    def __init__(self, script: list, clock: FakeClock | None = None) -> None:
        self._script = list(script)
        self._clock = clock
        self.calls = 0
        self.closed = False

    def _step(self):
        self.calls += 1
        return self._script.pop(0) if self._script else "done"

    async def complete(self, messages, tools=None):
        step = self._step()
        if isinstance(step, BaseException):
            raise step
        return _resp(step if isinstance(step, str) else "done")

    async def stream(self, messages, tools=None, on_delta=None):
        step = self._step()
        if isinstance(step, SlowFail):
            assert self._clock is not None
            self._clock.advance(step.seconds)
            raise step.exc
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, FailAfterDeltas):
            for ch in step.text:
                if on_delta:
                    on_delta(Delta(text=ch))
            raise step.exc
        text = step if isinstance(step, str) else "done"
        for ch in text:
            if on_delta:
                on_delta(Delta(text=ch))
        return _resp(text)

    async def close(self) -> None:
        self.closed = True


def _provider(script, *, attempts=2, max_elapsed_s=60.0, jitter=1.0, reports=None):
    clock = FakeClock()
    inner = FakeModel(script, clock)
    provider = RetryingModelProvider(
        inner,
        attempts=attempts,
        max_elapsed_s=max_elapsed_s,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        jitter=lambda: jitter,
        on_retry=(reports.append if reports is not None else None),
    )
    return provider, inner, clock


# ─── 基本重试 ────────────────────────────────────────────────────

class TestRetryBasics(unittest.IsolatedAsyncioTestCase):
    async def test_重试一次后成功(self):
        reports = []
        provider, inner, clock = _provider([NetworkModelError("boom")], reports=reports)
        resp = await provider.complete([])
        self.assertEqual(resp.content, "done")
        self.assertEqual(inner.calls, 2)
        self.assertEqual(clock.slept, [BASE_DELAY_S])
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0].attempt, 1)
        self.assertEqual(reports[0].max_attempts, 2)
        self.assertEqual(reports[0].category, CATEGORY_NETWORK)
        self.assertEqual(reports[0].delay_s, BASE_DELAY_S)

    async def test_重试耗尽抛出同一分类并说明次数(self):
        provider, inner, clock = _provider(
            [NetworkModelError("boom", status_code=503)] * 3
        )
        with self.assertRaises(NetworkModelError) as ctx:
            await provider.complete([])
        self.assertEqual(inner.calls, 3)
        self.assertEqual(clock.slept, [0.5, 1.0])
        self.assertIn("已重试 2 次，共 3 次尝试", str(ctx.exception))
        self.assertIn("503", str(ctx.exception))

    async def test_致命错误不重试(self):
        provider, inner, clock = _provider([FatalModelError("鉴权失败", status_code=401)])
        with self.assertRaises(FatalModelError):
            await provider.complete([])
        self.assertEqual(inner.calls, 1)
        self.assertEqual(clock.slept, [])

    async def test_致命错误文案不带重试说明(self):
        provider, _, _ = _provider([FatalModelError("鉴权失败", status_code=401)])
        with self.assertRaises(FatalModelError) as ctx:
            await provider.complete([])
        self.assertNotIn("已重试", str(ctx.exception))
        self.assertIn("api_key", str(ctx.exception))

    async def test_未知异常原样抛出(self):
        provider, inner, clock = _provider([ValueError("harness bug")])
        with self.assertRaises(ValueError):
            await provider.complete([])
        self.assertEqual(inner.calls, 1)
        self.assertEqual(clock.slept, [])

    async def test_attempts_为零时透传(self):
        provider, inner, clock = _provider([NetworkModelError("boom")], attempts=0)
        with self.assertRaises(NetworkModelError):
            await provider.complete([])
        self.assertEqual(inner.calls, 1)
        self.assertEqual(clock.slept, [])

    async def test_预算为零等效不重试(self):
        provider, inner, clock = _provider(
            [NetworkModelError("boom")], attempts=2, max_elapsed_s=0
        )
        with self.assertRaises(NetworkModelError):
            await provider.complete([])
        self.assertEqual(inner.calls, 1)
        self.assertEqual(clock.slept, [])

    async def test_成功响应原样返回(self):
        provider, _, _ = _provider(["ok"])
        resp = await provider.complete([])
        self.assertEqual(resp.usage.total_tokens, 3)
        self.assertEqual(resp.finish_reason, "stop")


# ─── 退避与限流 ──────────────────────────────────────────────────

class TestBackoff(unittest.IsolatedAsyncioTestCase):
    async def test_设计常量(self):
        self.assertEqual((BASE_DELAY_S, MAX_DELAY_S), (0.5, 8.0))
        self.assertEqual(DEFAULT_ATTEMPTS, 2)
        self.assertEqual(DEFAULT_MAX_ELAPSED_S, 60.0)

    async def test_指数增长(self):
        provider, _, clock = _provider(
            [NetworkModelError("b")] * 4, attempts=3, max_elapsed_s=60.0
        )
        with self.assertRaises(NetworkModelError):
            await provider.complete([])
        self.assertEqual(clock.slept, [0.5, 1.0, 2.0])

    async def test_抖动按比例(self):
        provider, _, clock = _provider(
            [NetworkModelError("b")] * 3, attempts=2, jitter=0.5
        )
        with self.assertRaises(NetworkModelError):
            await provider.complete([])
        self.assertEqual(clock.slept, [0.25, 0.5])

    async def test_单次等待封顶(self):
        provider, _, clock = _provider(
            [NetworkModelError("b")] * 7, attempts=6, max_elapsed_s=600.0
        )
        with self.assertRaises(NetworkModelError):
            await provider.complete([])
        self.assertEqual(clock.slept, [0.5, 1.0, 2.0, 4.0, 8.0, 8.0])

    async def test_retry_after_优先于本地退避(self):
        reports = []
        provider, _, clock = _provider(
            [RateLimitedModelError("429", status_code=429, retry_after_s=7.0)],
            reports=reports,
        )
        await provider.complete([])
        self.assertEqual(clock.slept, [7.0])
        self.assertEqual(reports[0].status_code, 429)
        self.assertEqual(reports[0].delay_s, 7.0)


# ─── 预算 ────────────────────────────────────────────────────────

class TestBudget(unittest.IsolatedAsyncioTestCase):
    async def test_累计等待超预算就不空等(self):
        provider, inner, clock = _provider(
            [NetworkModelError("b")] * 4, attempts=3, max_elapsed_s=1.0
        )
        with self.assertRaises(NetworkModelError) as ctx:
            await provider.complete([])
        self.assertEqual(inner.calls, 2)          # 第一次等 0.5，第二次要 1.0 → 放弃
        self.assertEqual(clock.slept, [0.5])
        self.assertIn("预算不足", str(ctx.exception))

    async def test_尝试本身很慢也计入预算(self):
        """每次调用都超时 30s 时，不该再叠加重试等待。"""
        provider, inner, clock = _provider(
            [SlowFail(NetworkModelError("timeout"), 6.0), "ok"],
            attempts=2, max_elapsed_s=5.0,
        )
        with self.assertRaises(NetworkModelError) as ctx:
            await provider.stream([])
        self.assertEqual(inner.calls, 1)
        self.assertEqual(clock.slept, [])
        self.assertIn("预算不足", str(ctx.exception))

    async def test_预算内仍会重试(self):
        provider, inner, clock = _provider(
            [NetworkModelError("b")] * 3, attempts=2, max_elapsed_s=60.0
        )
        with self.assertRaises(NetworkModelError):
            await provider.complete([])
        self.assertEqual(inner.calls, 3)
        self.assertEqual(clock.slept, [0.5, 1.0])


# ─── 流式规则 ────────────────────────────────────────────────────

class TestStreaming(unittest.IsolatedAsyncioTestCase):
    async def test_未产出内容时允许重试(self):
        deltas: list[str] = []
        provider, inner, _ = _provider([NetworkModelError("b"), "hello"])
        resp = await provider.stream([], None, on_delta=lambda d: deltas.append(d.text))
        self.assertEqual(inner.calls, 2)
        self.assertEqual(resp.content, "hello")
        self.assertEqual(deltas, list("hello"))

    async def test_已产出内容后不重试(self):
        deltas: list[str] = []
        provider, inner, clock = _provider([FailAfterDeltas("半截", NetworkModelError("b"))])
        with self.assertRaises(NetworkModelError) as ctx:
            await provider.stream([], None, on_delta=lambda d: deltas.append(d.text))
        self.assertEqual(inner.calls, 1)
        self.assertEqual(clock.slept, [])
        self.assertEqual(deltas, list("半截"))
        self.assertIn("流式已输出内容，不再重试", str(ctx.exception))

    async def test_成功时_delta_原样转发(self):
        deltas: list[str] = []
        provider, inner, _ = _provider(["hi"])
        await provider.stream([], None, on_delta=lambda d: deltas.append(d.text))
        self.assertEqual(deltas, ["h", "i"])
        self.assertEqual(inner.calls, 1)

    async def test_没有_on_delta_也能重试(self):
        provider, inner, _ = _provider([NetworkModelError("b"), "ok"])
        resp = await provider.stream([], None)
        self.assertEqual(inner.calls, 2)
        self.assertEqual(resp.content, "ok")

    async def test_complete_路径同样遵循预算(self):
        provider, inner, _ = _provider([NetworkModelError("b"), "ok"])
        await provider.complete([])
        self.assertEqual(inner.calls, 2)


# ─── 接线 ────────────────────────────────────────────────────────

class TestWiring(unittest.IsolatedAsyncioTestCase):
    async def test_运行期绑定上报回调(self):
        reports = []
        provider, _, _ = _provider([NetworkModelError("b")], reports=None)
        provider.bind_retry_reporter(reports.append)
        await provider.complete([])
        self.assertEqual(len(reports), 1)

    async def test_绑定为_None_时不影响重试(self):
        provider, inner, _ = _provider([NetworkModelError("b")])
        provider.bind_retry_reporter(None)
        await provider.complete([])
        self.assertEqual(inner.calls, 2)

    async def test_close_透传给内层(self):
        provider, inner, _ = _provider([])
        await provider.close()
        self.assertTrue(inner.closed)

    async def test_内层没有_close_也不报错(self):
        provider = RetryingModelProvider(object())
        await provider.close()


if __name__ == "__main__":
    unittest.main()
