"""context — 上下文工程（最小版）。

按 2026 context engineering 思路：选取（ContextSource 协议）+ 压缩（安全阀）。
只压缩可安全丢弃的内容，run_shell 测试输出永不剪，非破坏性。
"""
from .assembler import ContextAssembler
from .token_estimator import TokenEstimator

__all__ = ["ContextAssembler", "TokenEstimator"]
