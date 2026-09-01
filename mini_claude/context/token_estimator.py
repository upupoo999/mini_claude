"""TokenEstimator —— CJK 感知的 token 估算（纯本地，无 API）。

用于判断是否接近上下文上限，触发压缩安全阀。
"""
from __future__ import annotations

import re

from mini_claude.core.messages import Message

_CJK_PATTERN = re.compile(r"[一-鿿぀-ゟ゠-ヿ가-힯]")


class TokenEstimator:
    def estimate(self, text: str) -> int:
        if not text:
            return 0
        cjk = len(_CJK_PATTERN.findall(text))
        return max(1, int(cjk / 1.5 + (len(text) - cjk) / 4.0))

    def estimate_messages(self, messages: list[Message]) -> int:
        total = 0
        for m in messages:
            total += 3 if m.role in ("system", "assistant") else 4
            if isinstance(m.content, str):
                total += self.estimate(m.content)
            if m.role == "assistant" and m.tool_calls:
                for tc in m.tool_calls:
                    total += self.estimate(tc.name + repr(tc.arguments))
        return total
