"""SkillSource —— 每轮把技能列表（name+description）注入上下文。

内容按需由 read_skill 工具加载（不进这里的注入）。
"""
from __future__ import annotations

from mini_claude.core.messages import Message
from mini_claude.core.protocols import ContextItem, ContextSource

from mini_claude.tools.builtin.skill import SkillLibrary


class SkillSource(ContextSource):
    def __init__(self, library: SkillLibrary) -> None:
        self._library = library

    async def collect(self, task: str, history: list[Message]) -> list[ContextItem]:
        text = self._library.as_context_item_text()
        if text is None:
            return []
        return [ContextItem(kind="skill", text=text)]
