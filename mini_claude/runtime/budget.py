"""runtime/budget —— 预算守卫。

决策：不做 USD 计价（各模型价格不同不可信），只统计 token（input+output）+ 轮数。
"""
from __future__ import annotations

from mini_claude.config.run import RunConfig
from mini_claude.core.protocols import Usage


class BudgetGuard:
    def __init__(self, config: RunConfig):
        self._config = config
        self._turns = 0
        self._tokens = 0

    @property
    def turns(self) -> int:
        return self._turns

    @property
    def tokens(self) -> int:
        return self._tokens

    def record_turn(self) -> None:
        self._turns += 1

    def record_usage(self, usage: Usage | None) -> None:
        if usage is not None:
            self._tokens += usage.prompt_tokens + usage.completion_tokens

    def exceeded(self) -> str | None:
        """返回超限原因；未超限返回 None。"""
        if self._config.max_turns is not None and self._turns >= self._config.max_turns:
            return f"turn limit reached ({self._turns}/{self._config.max_turns})"
        if self._config.max_tokens is not None and self._tokens >= self._config.max_tokens:
            return f"token limit reached ({self._tokens}/{self._config.max_tokens})"
        return None
