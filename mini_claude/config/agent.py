"""AgentConfig —— 静态能力定义。

类比「岗位说明书」：这个 agent 天生是什么（用哪个模型、会哪些工具、什么权限）。
长期不变，由 bootstrap 解析成运行时实例。

ModelConfig 是**纯数据**：不自读环境变量，唯一来源是配置文件
`~/.mini_claude/config.toml`（读取与校验见 `config/loader.py` / `config/specs.py`）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: `extra` 中禁止出现的键——它们是请求/配置本身的结构，由程序控制。
#: 用户若填入，加载器直接报错（否则会覆盖适配器拼好的请求参数）。
RESERVED_EXTRA_KEYS = frozenset(
    {"name", "base_url", "api_key", "model", "messages", "tools", "stream"}
)


@dataclass
class ModelConfig:
    """模型供应商配置（OpenAI 兼容）。

    - `name`     模型名（配置文件必填）
    - `api_key`  密钥（配置文件必填；只传给 SDK，不写日志 / 事件 / 轨迹）
    - `base_url` 兼容网关地址；None → 用 SDK 默认（OpenAI 官方）
    - `extra`    其余参数**原样透传**给 API：temperature / max_tokens / top_p /
                 reasoning_effort 等各家不同的参数都放这里，程序不做解释。
    """

    name: str
    api_key: str | None = None
    base_url: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentConfig:
    """Agent 的静态能力定义。"""
    model: ModelConfig
    system_prompt: str
    tools: list[str] = field(default_factory=list)  # 内置工具名列表，如 ["read_file", "bash"]
    permission_mode: str = "default"                 # default / plan / acceptEdits / bypassPermissions / dontAsk
