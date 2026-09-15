"""core/errors 单测：模型调用失败的分类与用户文案。

锁三件事：
1. 每个分类的 `category` / `retryable` 取值（策略层只看这两个）；
2. `describe()` 是用户能照着做的文案，且**不泄露** provider 原文（可能含密钥）；
3. 未知异常一律不重试（保守）。
"""
from __future__ import annotations

import unittest

from mini_claude.core import errors
from mini_claude.core.errors import (
    CATEGORY_FATAL,
    CATEGORY_LABELS,
    CATEGORY_NETWORK,
    CATEGORY_RATE_LIMIT,
    CATEGORY_UNKNOWN,
    ContextOverflowModelError,
    FatalModelError,
    ModelCallError,
    NetworkModelError,
    RateLimitedModelError,
    is_retryable,
)


class TestCategories(unittest.TestCase):
    def test_网络错误分类与可重试(self):
        e = NetworkModelError("连接失败", status_code=503)
        self.assertEqual(e.category, CATEGORY_NETWORK)
        self.assertTrue(e.retryable)
        self.assertEqual(e.status_code, 503)
        self.assertIsNone(e.retry_after_s)

    def test_限流分类与_retry_after(self):
        e = RateLimitedModelError("too many requests", status_code=429, retry_after_s=4.2)
        self.assertEqual(e.category, CATEGORY_RATE_LIMIT)
        self.assertTrue(e.retryable)
        self.assertEqual(e.retry_after_s, 4.2)

    def test_致命错误不可重试(self):
        e = FatalModelError("鉴权失败", status_code=401)
        self.assertEqual(e.category, CATEGORY_FATAL)
        self.assertFalse(e.retryable)

    def test_基类默认是未知且不可重试(self):
        e = ModelCallError("说不清")
        self.assertEqual(e.category, CATEGORY_UNKNOWN)
        self.assertFalse(e.retryable)

    def test_超窗是致命错误子类(self):
        e = ContextOverflowModelError()
        self.assertIsInstance(e, FatalModelError)
        self.assertIsInstance(e, ModelCallError)
        self.assertEqual(e.category, CATEGORY_FATAL)
        self.assertFalse(e.retryable)
        self.assertEqual(e.status_code, 400)

    def test_超窗保留项_文案给出可执行下一步(self):
        """/compact 必须出现在提示里：这是本环节保留的唯一一块超窗处理。"""
        text = ContextOverflowModelError().describe()
        self.assertIn("/compact", text)
        self.assertIn("上下文超出模型窗口", text)

    def test_自定义文案优先(self):
        e = ContextOverflowModelError("模型 glm-x 的上限是 32768")
        self.assertIn("32768", e.describe())


class TestDescribe(unittest.TestCase):
    def test_文案含分类与状态码与下一步(self):
        text = FatalModelError("模型不存在", status_code=404).describe()
        self.assertIn("配置或请求错误", text)
        self.assertIn("404", text)
        self.assertIn("api_key", text)

    def test_没有状态码时不打印括号(self):
        self.assertNotIn("HTTP", NetworkModelError("连接失败").describe())

    def test_str_就是用户文案(self):
        e = NetworkModelError("连接超时", status_code=504)
        self.assertEqual(str(e), e.describe())

    def test_detail_不进用户文案(self):
        """provider 原文可能回显请求体甚至密钥 —— 只允许进日志。"""
        e = RateLimitedModelError(
            "too many requests", status_code=429, detail="Authorization: Bearer sk-secret"
        )
        self.assertEqual(e.detail, "Authorization: Bearer sk-secret")
        self.assertNotIn("sk-secret", e.describe())
        self.assertNotIn("sk-secret", str(e))

    def test_标签覆盖所有分类(self):
        for category in (
            CATEGORY_NETWORK, CATEGORY_RATE_LIMIT, CATEGORY_FATAL, CATEGORY_UNKNOWN
        ):
            self.assertIn(category, CATEGORY_LABELS)

    def test_策略层说明可以补进文案(self):
        """重试策略补的"已重试 N 次"要出现在用户文案里（结局才读得懂）。"""
        e = NetworkModelError("连接失败", status_code=503)
        e.annotate("已重试 2 次")
        self.assertIn("已重试 2 次", e.describe())
        self.assertIn("已重试 2 次", str(e))
        self.assertIn("检查网络连接或 base_url", str(e))   # 原有提示不丢

    def test_annotate_返回自身(self):
        e = FatalModelError("x", status_code=401)
        self.assertIs(e.annotate("y"), e)


class TestIsRetryable(unittest.TestCase):
    def test_可重试两类(self):
        self.assertTrue(is_retryable(NetworkModelError("x")))
        self.assertTrue(is_retryable(RateLimitedModelError("x", status_code=429)))

    def test_不可重试三类(self):
        self.assertFalse(is_retryable(FatalModelError("x", status_code=401)))
        self.assertFalse(is_retryable(ContextOverflowModelError()))
        self.assertFalse(is_retryable(ModelCallError("x")))

    def test_未知异常保守不重试(self):
        self.assertFalse(is_retryable(ValueError("connection reset")))
        self.assertFalse(is_retryable(TimeoutError("connect timeout")))
        self.assertFalse(is_retryable(RuntimeError("unknown")))

    def test_限流提示可覆盖(self):
        e = FatalModelError("x", status_code=404, hint="检查 model 名是否正确")
        self.assertIn("model 名", e.describe())


if __name__ == "__main__":
    unittest.main()
