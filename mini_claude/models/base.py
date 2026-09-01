"""models/base — 模型层公共定义。

目前只是 re-export core 的协议类型，方便 models 包的使用者
从统一入口导入。未来若引入第二个 provider，共享逻辑放这里。
"""
from __future__ import annotations

from mini_claude.core.protocols import ModelProvider, ModelResponse, Usage

__all__ = ["ModelProvider", "ModelResponse", "Usage"]
