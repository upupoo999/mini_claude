"""core/errors —— 模型调用失败的分类（harness 自己的词汇）。

为什么要多这一层分类：
- `runtime` 要把「这次失败属于哪一类」写进最终错误信息（用户要看得出下一步），
  但 `runtime` 不得 import `models`（单向依赖：runtime 只认 core 协议，实现由 bootstrap 注入）；
- 重试策略（`models/retry.py`）只认分类、不认 provider 细节 —— 于是策略层能用
  假 provider 离线测，不依赖 `openai` 包。

本模块**只依赖标准库**，也不认识任何 provider 的异常类型：
把 `openai` 的异常翻译成这里的分类，是适配器（`models/openai.py`）的职责。

一件事必须记牢：`detail` 里放 provider 原始摘要，**只进日志**；
面向用户的文案一律走 `describe()`（它刻意不拼 `detail` —— 原文可能回显请求体甚至密钥）。
"""
from __future__ import annotations

#: 错误分类（`/stats`、提示文案、事件字段共用同一套取值）
CATEGORY_NETWORK = "network"
CATEGORY_RATE_LIMIT = "rate_limit"
CATEGORY_FATAL = "fatal"
CATEGORY_UNKNOWN = "unknown"

#: 分类 → 面向用户的中文标签
CATEGORY_LABELS = {
    CATEGORY_NETWORK: "网络错误",
    CATEGORY_RATE_LIMIT: "限流",
    CATEGORY_FATAL: "配置或请求错误",
    CATEGORY_UNKNOWN: "未知错误",
}


class ModelCallError(Exception):
    """一次模型调用失败的分类结果（基类）。

    字段：
    - `status_code`：HTTP 状态码（拿不到就是 None）
    - `retry_after_s`：服务端要求的等待秒数（限流场景且 provider 给了才有）
    - `detail`：provider 原始摘要（**只进日志，不进 UI**）
    - `note`：策略层补的一句说明（"已重试 2 次" / "预算不足"），由 `annotate()` 填
    """

    category: str = CATEGORY_UNKNOWN
    retryable: bool = False
    hint: str | None = None

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        detail: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.detail = detail
        self.note: str | None = None

    def annotate(self, note: str) -> "ModelCallError":
        """补一句"策略层的说明"（重试次数 / 为什么放弃），返回自身便于链式。

        为什么要它：分类结果出自适配器，而"重试了几次才放弃"只有重试策略知道；
        两者拼在同一句话里，用户才读得懂结局。
        """
        self.note = note
        return self

    def describe(self) -> str:
        """面向用户的一行文案：分类 + 原因 +（HTTP 状态码）+ 下一步。"""
        text = f"{CATEGORY_LABELS.get(self.category, self.category)}：{self.message}"
        if self.status_code is not None:
            text += f"（HTTP {self.status_code}）"
        if self.hint:
            text += f" —— {self.hint}"
        if self.note:
            text += f"（{self.note}）"
        return text

    def __str__(self) -> str:
        # 直接 str(exc) / print(exc) 也走用户文案：loop 的失败收尾正是这么用的
        return self.describe()


class NetworkModelError(ModelCallError):
    """连接失败、读超时、5xx —— 重试通常有效。"""

    category = CATEGORY_NETWORK
    retryable = True
    hint = "检查网络连接或 base_url"


class RateLimitedModelError(ModelCallError):
    """429 限流 —— 按服务端给的 `retry_after_s`，没有则走本地退避。"""

    category = CATEGORY_RATE_LIMIT
    retryable = True
    hint = "provider 限流：稍后重试或降低并发"


class FatalModelError(ModelCallError):
    """鉴权 / 参数 / 模型不存在 —— 重试没有意义，立即失败。"""

    category = CATEGORY_FATAL
    retryable = False
    hint = "检查配置：model / api_key / base_url"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        detail: str = "",
        hint: str | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, detail=detail)
        if hint:
            self.hint = hint


class ContextOverflowModelError(FatalModelError):
    """上下文超出模型窗口（400 + `context_length_exceeded`）。

    分类仍是 fatal（**不重试**）：重发同一个请求只会再失败一次。
    它存在的意义是「报错要说得清」—— 用户看到的是可执行的下一步，而不是 provider 原文。
    """

    hint = "用 /compact 压缩当前上下文，或新建会话"

    def __init__(
        self,
        message: str = "上下文超出模型窗口",
        *,
        status_code: int | None = 400,
        detail: str = "",
    ) -> None:
        super().__init__(message, status_code=status_code, detail=detail)


def is_retryable(exc: BaseException) -> bool:
    """该异常是否值得重试（重试策略层的唯一入口）。

    非 `ModelCallError`（未知异常）一律 **False**：不认识的东西保守不重试。
    """
    return isinstance(exc, ModelCallError) and exc.retryable
