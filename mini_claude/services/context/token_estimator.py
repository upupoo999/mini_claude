import re
_CJK_PATTERN = re.compile(r'[一-鿿぀-ゟ゠-ヿ가-힯]')

class TokenEstimator:
    """CJK-aware token 估算器。

    固定除数：CJK ~1.5 chars/token，ASCII ~4 chars/token。
    不缓存——估算本身是两行正则+除法，开销远低于一次 API 调用。
    热路径（compact 阈值判断）走的是 API 返回的 usage.input_tokens，不经过这里。
    """

    _CJK_DIVISOR = 1.5
    _ASCII_DIVISOR = 4.0

    def __init__(self, model: str = ""):
        self.model = model  # 保留用于日志，不影响估算逻辑

    def estimate(self, text: str) -> int:
        """估算单段文本的 token 数。"""
        if not text:
            return 0
        cjk = len(_CJK_PATTERN.findall(text))
        return max(1, int(cjk / self._CJK_DIVISOR + (len(text) - cjk) / self._ASCII_DIVISOR))

    def estimate_messages(self, messages: list[dict]) -> int:
        """估算消息列表的总 token 数。"""
        total = 0
        for msg in messages:
            total += 3 if msg.get("role") in ("system", "assistant") else 4
            content = msg.get("content", "")
            if isinstance(content, str):
                total += self.estimate(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        text = block.get("text") or block.get("content") or ""
                        if isinstance(text, str):
                            total += self.estimate(text)
        return total