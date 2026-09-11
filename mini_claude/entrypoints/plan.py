"""entrypoints/plan —— Plan 模式状态机（入口层控制，非模型控制）。

避免旧版 bug：
- 状态切换由命令驱动（/plan /execute /revise /cancel），不给模型切状态工具
- mode / plan 路径 / prompt 三件套原子切换
- 不清空上下文（探索成果保留）
"""
from __future__ import annotations

import uuid
from pathlib import Path

from mini_claude.bootstrap.system_prompt import execute_plan_section, plan_mode_section
from mini_claude.config.paths import StoragePaths


def generate_plan_path(cwd: str | None = None) -> str:
    """plan 文件放工作区 .mini_claude/plans/（用户可直接编辑），唯一名。"""
    base = StoragePaths().plans_dir(cwd or Path.cwd())
    base.mkdir(parents=True, exist_ok=True)
    return str(base / f"plan-{uuid.uuid4().hex[:8]}.md")


class PlanState:
    """维护 plan_active / plan_path / 当前 prompt，命令切换时三件套原子更新。"""

    def __init__(self, base_prompt: str):
        self._base = base_prompt
        self.active = False
        self.path: str | None = None
        self.current_prompt = base_prompt

    @property
    def is_active(self) -> bool:
        return self.active

    def enter(self) -> str:
        """进入 plan：生成路径 + prompt 追加 Plan Mode 指令。返回新 prompt。"""
        self.active = True
        self.path = generate_plan_path()
        self.current_prompt = self._base + plan_mode_section(self.path)
        return self.current_prompt

    def revise(self, feedback: str) -> str:
        """留在 plan + 追加用户反馈，模型修订计划。返回新 prompt。"""
        if not self.active:
            return self.current_prompt
        assert self.path is not None
        self.current_prompt = (
            self._base
            + plan_mode_section(self.path)
            + f"\n\n# User Feedback\n{feedback}\n"
            + "Revise the plan file based on this feedback, then wait for review."
        )
        return self.current_prompt

    def execute(self) -> str:
        """退出 plan → 执行：prompt 追加"读 plan 执行"。返回新 prompt。"""
        if not self.active:
            return self.current_prompt
        path = self.path or ""
        self.active = False
        self.path = None
        self.current_prompt = self._base + execute_plan_section(path)
        return self.current_prompt

    def cancel(self) -> str:
        """退出 plan → 普通模式。返回新 prompt。"""
        self.active = False
        self.path = None
        self.current_prompt = self._base
        return self.current_prompt
