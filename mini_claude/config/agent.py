"""AgentConfig —— 静态能力定义。

类比「岗位说明书」：这个 agent 天生是什么（用哪个模型、会哪些工具、什么权限）。
长期不变，由 bootstrap 解析成运行时实例。

ModelConfig 在构造时自动读取环境变量（程序开箱即用）：
- MINI_CLAUDE_MODEL   模型名（默认 gpt-4o）
- OPENAI_BASE_URL     API 地址（可选，兼容第三方服务）
- OPENAI_API_KEY      API key（可选，AsyncOpenAI 也会自动读）
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_MODEL = "gpt-4o"


@dataclass
class ModelConfig:
    """模型供应商配置（OpenAI 兼容）。字段为 None 时回退到环境变量。"""
    name: str = field(
        default_factory=lambda: os.environ.get("MINI_CLAUDE_MODEL", DEFAULT_MODEL)
    )
    api_base: str | None = field(
        default_factory=lambda: os.environ.get("OPENAI_BASE_URL")
    )
    api_key: str | None = field(
        default_factory=lambda: os.environ.get("OPENAI_API_KEY")
    )
    temperature: float | None = None    # None → 用 API 默认
    max_tokens: int | None = None       # None → 用 API 默认


@dataclass
class AgentConfig:
    """Agent 的静态能力定义。"""
    model: ModelConfig
    system_prompt: str
    tools: list[str] = field(default_factory=list)  # 内置工具名列表，如 ["read_file", "bash"]
    permission_mode: str = "default"                 # default / plan / acceptEdits / bypassPermissions / dontAsk
