"""context/summarizer —— LLM 摘要器（压缩 Layer 1/2 的关键信息保留）。

把「被压缩的旧轮次」序列化成文本，调 ModelProvider 生成摘要，注入上下文。
- 可插拔：ContextAssembler(summarizer=...) 注入（默认 None = 只归档不摘要）
- 摘要输入截断：单条消息 + 总长上限（截尾，末尾=最新被压轮更重要）
"""
from __future__ import annotations

from mini_claude.core.messages import Message, SystemMessage, UserMessage
from mini_claude.core.protocols import ModelProvider

MAX_TURN_CHARS = 2000     # 单条消息内容上限
MAX_INPUT_CHARS = 30000   # 摘要输入总长上限（超出截尾）


class LLMSummarizer:
    """LLM 摘要器：实例可调用（__call__ 委托 summarize），对齐 Summarizer 协议。"""

    def __init__(self, model: ModelProvider, language: str = "中文"):
        self._model = model
        self._language = language

    async def __call__(self, dropped_turns: list[list[Message]]) -> str:
        return await self.summarize(dropped_turns)

    async def summarize(self, dropped_turns: list[list[Message]]) -> str:
        """输入被压缩的旧轮次，返回摘要文本（空 turns → 空串）。"""
        text = _turns_to_text(dropped_turns)
        if not text:
            return ""
        prompt = (
            "你是一个会话摘要器。请把下面的对话压缩成一段简洁摘要，"
            f"用{self._language}，保留：关键决策、用户需求、完成进度、重要结论。"
            "不要复述细节，控制在 200 字以内。\n\n"
            f"对话内容：\n{text}"
        )
        resp = await self._model.complete(
            [
                SystemMessage(content="You are a concise conversation summarizer."),
                UserMessage(content=prompt),
            ]
        )
        return (resp.content or "").strip()


def _turns_to_text(turns: list[list[Message]]) -> str:
    blocks: list[str] = []
    for turn in turns:
        lines: list[str] = []
        for m in turn:
            label = {
                "user": "用户",
                "assistant": "助手",
                "tool": f"工具({getattr(m, 'tool_call_id', '?')})",
            }.get(m.role, m.role)
            content = m.content if isinstance(m.content, str) else str(m.content)
            lines.append(f"[{label}] {content[:MAX_TURN_CHARS]}")
        blocks.append("\n".join(lines))
    text = "\n\n".join(blocks)
    if len(text) > MAX_INPUT_CHARS:
        text = "..." + text[-MAX_INPUT_CHARS:]   # 截尾：保留最新被压轮
    return text
