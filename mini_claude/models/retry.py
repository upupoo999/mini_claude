"""models/retry —— 模型调用的重试策略（装饰器）。

为什么是装饰器：重试需要知道「流式是不是已经吐过内容」这种 provider 调用细节，
但又不该由 `loop`（太高，不认识 provider）或 `OpenAIModelProvider`（太低，Mock 享受不到、
也没法用假时钟测）来做。包一层就同时满足：provider 无关、可离线测、装配点只有一处。

用法（唯一装配点：`bootstrap/agent_factory.py`）：

    provider = RetryingModelProvider(
        OpenAIModelProvider(config.model),
        attempts=run_config.retry_attempts,
        max_elapsed_s=run_config.retry_max_elapsed_s,
    )

三条硬规则：
1. **只重试分类过的可重试错误**（`core/errors.py`）——未知异常保守不重试；
2. **流式一旦有非空 delta 交给 UI，就不再重试**（否则界面会重复输出半截内容）；
3. **不空等**：下一次要等的时间超出预算就直接失败，把真相立刻告诉用户。
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from mini_claude.core.errors import ModelCallError, is_retryable
from mini_claude.core.messages import Message
from mini_claude.core.protocols import Delta, ModelProvider, ModelResponse, Tool

#: 退避：`delay = jitter() * min(BASE * 2**(n-1), MAX)`，全抖动避免同步尖峰
BASE_DELAY_S = 0.5
MAX_DELAY_S = 8.0

#: 默认值 == `RunConfig.retry_attempts` / `retry_max_elapsed_s`（有测试防漂移）
DEFAULT_ATTEMPTS = 2
DEFAULT_MAX_ELAPSED_S = 60.0


@dataclass(frozen=True)
class RetryInfo:
    """一次「即将重试」的描述（事件 / 日志的载荷）。"""

    attempt: int            # 第几次重试（1-based，不含首发）
    max_attempts: int       # 最多重试几次
    delay_s: float          # 这次会等多久
    category: str           # network / rate_limit
    status_code: int | None


class _DeltaProbe:
    """包住 UI 的 on_delta：记录"是否已有非空文本吐出去过"，并原样转发。"""

    def __init__(self, forward: Callable[[Delta], None] | None):
        self._forward = forward
        self.seen = False

    def __call__(self, delta: Delta) -> None:
        if delta.text:
            self.seen = True
        if self._forward is not None:
            self._forward(delta)


class RetryingModelProvider:
    """包住任意 `ModelProvider`：可重试错误自动退避重试。

    `sleep` / `monotonic` / `jitter` 可注入 —— 测试用假时钟，零真实等待。
    `attempts <= 0` 时退化为透传（正常装配路径不会包，这是兜底）。
    """

    def __init__(
        self,
        inner: ModelProvider,
        *,
        attempts: int = DEFAULT_ATTEMPTS,
        max_elapsed_s: float = DEFAULT_MAX_ELAPSED_S,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        jitter: Callable[[], float] = random.random,
        on_retry: Callable[[RetryInfo], None] | None = None,
    ) -> None:
        self._inner = inner
        self._attempts = max(0, int(attempts))
        self._max_elapsed_s = max(0.0, float(max_elapsed_s))
        self._sleep = sleep
        self._monotonic = monotonic
        self._jitter = jitter
        self._on_retry = on_retry

    # ── 装配 / 运行期接线 ───────────────────────────────────

    def bind_retry_reporter(self, fn: Callable[[RetryInfo], None] | None) -> None:
        """绑定上报回调（loop 每次 `run()` 绑一次，好把 `run_id` 带上）。

        做成"运行期绑定"而不是构造参数：`run_id` 只有 loop 每次运行时才知道。
        """
        self._on_retry = fn

    async def close(self) -> None:
        """透传关闭（装饰器不该改变被包对象的生命周期）。"""
        close = getattr(self._inner, "close", None)
        if close is not None:
            await close()

    # ── ModelProvider 协议 ──────────────────────────────────

    async def complete(
        self,
        messages: list[Message],
        tools: list[Tool] | None = None,
    ) -> ModelResponse:
        return await self._guard(lambda: self._inner.complete(messages, tools), probe=None)

    async def stream(
        self,
        messages: list[Message],
        tools: list[Tool] | None = None,
        on_delta: Callable[[Delta], None] | None = None,
    ) -> ModelResponse:
        probe = _DeltaProbe(on_delta)
        return await self._guard(
            lambda: self._inner.stream(messages, tools, on_delta=probe), probe=probe
        )

    # ── 策略内核 ────────────────────────────────────────────

    async def _guard(
        self,
        call: Callable[[], Awaitable[ModelResponse]],
        probe: _DeltaProbe | None,
    ) -> ModelResponse:
        started = self._monotonic()
        slept = 0.0
        for retries in range(self._attempts + 1):
            try:
                return await call()
            except ModelCallError as exc:
                if not is_retryable(exc):
                    raise exc from None                       # 不可重试：分类 + 提示已够
                if probe is not None and probe.seen:
                    raise exc.annotate("流式已输出内容，不再重试") from None
                if retries >= self._attempts:
                    raise exc.annotate(
                        f"已重试 {retries} 次，共 {retries + 1} 次尝试"
                    ) from None
                delay = self._delay_for(exc, retries + 1)
                if not self._fits_budget(started, slept, delay):
                    raise exc.annotate(
                        f"重试预算不足（上限 {self._max_elapsed_s:g}s），未再等待"
                    ) from None
                self._notify(RetryInfo(
                    attempt=retries + 1,
                    max_attempts=self._attempts,
                    delay_s=delay,
                    category=exc.category,
                    status_code=exc.status_code,
                ))
                await self._sleep(delay)
                slept += delay
        raise AssertionError("unreachable: 循环必然以 return / raise 结束")

    def _delay_for(self, exc: ModelCallError, attempt: int) -> float:
        """这次等多久：限流且有 `Retry-After` 时以服务端为准，否则本地指数退避（全抖动）。"""
        if exc.retry_after_s is not None:
            return float(exc.retry_after_s)
        cap = min(BASE_DELAY_S * (2 ** (attempt - 1)), MAX_DELAY_S)
        return self._jitter() * cap

    def _fits_budget(self, started: float, slept: float, delay: float) -> bool:
        """还能不能再等：① 累计等待 + 本次不超上限；② 总耗时还没到上限。

        第 ② 条兜住"失败的那几次调用本身就很慢"（比如每次都超时 30s）。
        `max_elapsed_s = 0` 时两条都不成立 → 等效于不重试。
        """
        if slept + delay > self._max_elapsed_s:
            return False
        return (self._monotonic() - started) < self._max_elapsed_s

    def _notify(self, info: RetryInfo) -> None:
        if self._on_retry is not None:
            self._on_retry(info)
