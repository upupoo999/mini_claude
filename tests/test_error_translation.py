"""异常翻译单测：provider 异常 → core 分类，以及适配器出口守卫。

全部离线：用 `httpx`（openai 自带的那个分支）构造假 response / 假 request，
用 `mock.AsyncMock` 假造 `chat.completions.create`，不发任何真实请求。
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

try:                                    # openai 3.x 用的是 httpx2
    import httpx2 as httpx
except ImportError:                      # 老版本仍是 httpx
    import httpx

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from mini_claude.config.agent import ModelConfig
from mini_claude.core.errors import (
    CATEGORY_NETWORK,
    ContextOverflowModelError,
    FatalModelError,
    ModelCallError,
    NetworkModelError,
    RateLimitedModelError,
)
from mini_claude.models.openai import OpenAIModelProvider, translate_error

_REQ = httpx.Request("POST", "https://api.test/v1/chat/completions")


def _status_error(cls, status, *, headers=None, payload=None, message="provider error"):
    """构造带假 response 的 provider 状态错误（状态码与类匹配）。"""
    response = httpx.Response(
        status, headers=headers or {}, request=_REQ, json=payload or {}
    )
    return cls(message, response=response, body=payload)


class TestTranslateByType(unittest.TestCase):
    def test_连接失败(self):
        e = translate_error(APIConnectionError(request=_REQ))
        self.assertIsInstance(e, NetworkModelError)
        self.assertTrue(e.retryable)

    def test_读超时(self):
        e = translate_error(APITimeoutError(request=_REQ))
        self.assertIsInstance(e, NetworkModelError)

    def test_服务端_500(self):
        e = translate_error(_status_error(InternalServerError, 500))
        self.assertIsInstance(e, NetworkModelError)
        self.assertEqual(e.status_code, 500)

    def test_限流_无_retry_after(self):
        e = translate_error(_status_error(RateLimitError, 429))
        self.assertIsInstance(e, RateLimitedModelError)
        self.assertIsNone(e.retry_after_s)

    def test_鉴权失败是致命错误(self):
        e = translate_error(_status_error(AuthenticationError, 401))
        self.assertIsInstance(e, FatalModelError)
        self.assertFalse(e.retryable)
        self.assertIn("api_key", e.describe())

    def test_无权限是致命错误(self):
        e = translate_error(_status_error(PermissionDeniedError, 403))
        self.assertIsInstance(e, FatalModelError)

    def test_模型不存在提示查_model(self):
        e = translate_error(_status_error(NotFoundError, 404))
        self.assertIsInstance(e, FatalModelError)
        self.assertIn("model", e.describe())


class TestRetryAfter(unittest.TestCase):
    def _rate(self, value):
        headers = {} if value is None else {"retry-after": value}
        return translate_error(_status_error(RateLimitError, 429, headers=headers))

    def test_秒数_小数(self):
        self.assertEqual(self._rate("4.2").retry_after_s, 4.2)

    def test_秒数_整数(self):
        self.assertEqual(self._rate("2").retry_after_s, 2.0)

    def test_http_date_不解析(self):
        """规范允许 HTTP-date；provider 实际用秒数 —— 不猜，退回本地退避。"""
        self.assertIsNone(self._rate("Wed, 21 Oct 2015 07:28:00 GMT").retry_after_s)

    def test_负数视为缺失(self):
        self.assertIsNone(self._rate("-1").retry_after_s)

    def test_没有头(self):
        self.assertIsNone(self._rate(None).retry_after_s)


class TestOverflow(unittest.TestCase):
    def test_code_命中超窗(self):
        e = translate_error(_status_error(
            BadRequestError, 400, payload={"code": "context_length_exceeded"}
        ))
        self.assertIsInstance(e, ContextOverflowModelError)
        self.assertFalse(e.retryable)
        self.assertIn("/compact", e.describe())

    def test_文案兜底命中超窗(self):
        """provider 不一定回 code —— 文案里带窗口上限也要认出来。"""
        e = translate_error(_status_error(
            BadRequestError, 400, message="maximum context length is 32768 tokens"
        ))
        self.assertIsInstance(e, ContextOverflowModelError)

    def test_普通_400_不是超窗(self):
        e = translate_error(_status_error(BadRequestError, 400, message="invalid temperature"))
        self.assertIsInstance(e, FatalModelError)
        self.assertNotIsInstance(e, ContextOverflowModelError)

    def test_超窗不因状态码被当成网络错(self):
        self.assertFalse(translate_error(_status_error(
            BadRequestError, 400, payload={"code": "context_length_exceeded"}
        )).retryable)


class TestStatusAndTextFallback(unittest.TestCase):
    def test_传输层错误算网络(self):
        """流读到一半连接被重置：SDK 不包装，这里必须补上分类。"""
        e = translate_error(httpx.ReadError("connection reset by peer"))
        self.assertIsInstance(e, NetworkModelError)
        self.assertTrue(e.retryable)

    def test_连接被拒算网络(self):
        self.assertIsInstance(
            translate_error(httpx.ConnectError("connection refused")), NetworkModelError
        )

    def test_通用_503_算网络(self):
        e = translate_error(_status_error(APIStatusError, 503))
        self.assertIsInstance(e, NetworkModelError)

    def test_未知_4xx_算配置错(self):
        e = translate_error(_status_error(APIStatusError, 418))
        self.assertIsInstance(e, FatalModelError)

    def test_无状态码的错误走文案兜底(self):
        e = translate_error(APIError("Connection error.", _REQ, body=None))
        self.assertIsInstance(e, NetworkModelError)
        self.assertTrue(e.retryable)

    def test_无状态码的限流文案(self):
        e = translate_error(APIError("Rate limit reached for gpt", _REQ, body=None))
        self.assertIsInstance(e, RateLimitedModelError)

    def test_无法定性的_provider_错误不重试(self):
        e = translate_error(APIError("something odd", _REQ, body=None))
        self.assertIsInstance(e, ModelCallError)
        self.assertEqual(e.category, "unknown")
        self.assertFalse(e.retryable)


class TestPassthrough(unittest.TestCase):
    def test_已分类的错误原样透传(self):
        original = RateLimitedModelError("x", status_code=429, retry_after_s=3)
        self.assertIs(translate_error(original), original)

    def test_本地异常不翻译(self):
        """ValueError 是本地 bug，不是"模型调用失败" —— 翻译它会让 bug 被重试掩盖。"""
        self.assertIsNone(translate_error(ValueError("boom")))
        self.assertIsNone(translate_error(TimeoutError("connect timeout")))
        self.assertIsNone(translate_error(RuntimeError("connection reset")))

    def test_detail_不进用户文案(self):
        # 真实 SDK 会把 response body 拼进 message —— 这里照抄那种形状
        e = translate_error(_status_error(
            BadRequestError, 400,
            message="Error code: 400 - {'error': 'Authorization: Bearer sk-secret'}",
        ))
        self.assertIn("sk-secret", e.detail)
        self.assertNotIn("sk-secret", e.describe())


class TestClientTimeout(unittest.TestCase):
    """客户端超时与重试的接线（2026-09-21）。

    背景：裸传给 SDK 会吃 `read=600s` + 内置 2 次重试 —— 一次挂起静默 10 分钟，
    事件与账本都不写一行，用户只看到"卡住了"。这里钉住三件事：
    1. 默认 120s（read/write/pool），connect 单独收紧到 10s；
    2. `timeout_s=None` 时**不传** timeout（回到 SDK 默认），而不是传 `None`（那会变成永不超时）；
    3. `max_retries=0`：重试归 `models/retry.py`（它带事件、有预算）。
    """

    def _provider(self, **kw):
        return OpenAIModelProvider(
            ModelConfig(name="fake", api_key="test", base_url="http://127.0.0.1:9/v1", **kw)
        )

    def test_默认超时是_120s_连接_10s(self):
        t = self._provider()._client.timeout
        self.assertEqual((t.connect, t.read, t.write, t.pool), (10.0, 120.0, 120.0, 120.0))

    def test_可配置(self):
        t = self._provider(timeout_s=30)._client.timeout
        self.assertEqual((t.connect, t.read), (10.0, 30.0))

    def test_None_表示不接管(self):
        """不接管 = 吃 SDK 默认（read 600s），不是"永不超时"。"""
        t = self._provider(timeout_s=None)._client.timeout
        self.assertEqual(t.read, 600)

    def test_内置重试关闭(self):
        """SDK 自带重试会造成不可观测的静默等待，重试权必须在 W5。"""
        self.assertEqual(self._provider()._client.max_retries, 0)


class TestAdapterGuard(unittest.IsolatedAsyncioTestCase):
    """适配器出口守卫：create() 与"迭代中途断流"两条路径都要翻译。"""

    def setUp(self):
        self.provider = OpenAIModelProvider(
            ModelConfig(name="fake", api_key="test", base_url="http://127.0.0.1:9/v1")
        )

    async def asyncTearDown(self):
        await self.provider.close()

    async def _stream_with(self, exc):
        with mock.patch.object(
            self.provider._client.chat.completions, "create",
            new=mock.AsyncMock(side_effect=exc),
        ):
            return await self.provider.stream([], None)

    async def test_握手失败被翻译(self):
        with self.assertRaises(RateLimitedModelError) as ctx:
            await self._stream_with(_status_error(RateLimitError, 429, headers={"retry-after": "1"}))
        self.assertEqual(ctx.exception.retry_after_s, 1.0)

    async def test_complete_路径同样被翻译(self):
        with mock.patch.object(
            self.provider._client.chat.completions, "create",
            new=mock.AsyncMock(side_effect=APIConnectionError(request=_REQ)),
        ):
            with self.assertRaises(NetworkModelError):
                await self.provider.complete([], None)

    async def test_本地异常原样抛出(self):
        with self.assertRaises(ValueError):
            await self._stream_with(ValueError("bug in harness"))

    async def test_流读到一半连接被重置(self):
        """S4 场景：吐了几个 delta 后连接断 → 分类为网络错误（是否重试由策略层判）。"""
        deltas: list[str] = []

        async def fake_stream():
            yield SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content="hi", tool_calls=None),
                    finish_reason=None,
                )],
            )
            raise httpx.ReadError("connection reset by peer")

        with mock.patch.object(
            self.provider._client.chat.completions, "create",
            new=mock.AsyncMock(return_value=fake_stream()),
        ):
            with self.assertRaises(NetworkModelError):
                await self.provider.stream([], None, on_delta=lambda d: deltas.append(d.text))
        self.assertEqual(deltas, ["hi"])

    async def test_迭代中途断流被翻译且保留已收_delta(self):
        deltas: list[str] = []

        async def fake_stream():
            chunk = SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content="hi", tool_calls=None),
                    finish_reason=None,
                )],
            )
            yield chunk
            raise APIConnectionError(request=_REQ)

        with mock.patch.object(
            self.provider._client.chat.completions, "create",
            new=mock.AsyncMock(return_value=fake_stream()),
        ):
            with self.assertRaises(NetworkModelError):
                await self.provider.stream([], None, on_delta=lambda d: deltas.append(d.text))
        self.assertEqual(deltas, ["hi"])   # 半截内容已经交给 UI 了（T3 据此判定不重试）


if __name__ == "__main__":
    unittest.main()
