"""SkillSource —— 每轮把技能列表（name+description）注入上下文。

内容按需由 read_skill 工具加载（不进这里的注入）。

依赖方向（W3-T2）：只依赖 `SkillCatalog` 协议，不 import tools。
实现（SkillLibrary）由 bootstrap 注入。
"""
from __future__ import annotations

from mini_claude.core.messages import Message
from mini_claude.core.protocols import ContextItem, ContextSource, SkillCatalog


class SkillSource(ContextSource):
    def __init__(self, library: SkillCatalog) -> None:
        self._library = library

    async def collect(self, task: str, history: list[Message]) -> list[ContextItem]:
        text = self._library.as_context_item_text()
        if text is None:
            return []
        return [ContextItem(kind="skill", text=text)]
