"""models — 模型适配器。

唯一知道 wire format 的地方。core 的 typed 消息在这里序列化/解析，
其他模块不接触 API 格式。
"""
from .base import ModelProvider, ModelResponse, Usage
from .openai import OpenAIModelProvider, serialize_message, serialize_tool, translate_error
from .retry import RetryInfo, RetryingModelProvider

__all__ = [
    "ModelProvider", "ModelResponse", "Usage",
    "OpenAIModelProvider", "serialize_message", "serialize_tool", "translate_error",
    "RetryInfo", "RetryingModelProvider",
]
