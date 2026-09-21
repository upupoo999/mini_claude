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

#: provider 的单次 HTTP 请求超时默认值（秒）。取 120 的理由：
#: 流式调用下 httpx 的 read 超时是"两个 chunk 之间的最长间隔"，2 分钟没有任何字节
#: 基本只可能是挂死；而不设它就会吃 openai SDK 的默认值（read=600s）——
#: 一次挂起静默 10 分钟，事件与账本一行都不写，用户完全看不出它在等（2026-09-21 实测）。
DEFAULT_MODEL_TIMEOUT_S = 120.0


@dataclass
class ModelConfig:
    """模型供应商配置（OpenAI 兼容）。

    - `name`      模型名（配置文件必填）
    - `api_key`   密钥（配置文件必填；只传给 SDK，不写日志 / 事件 / 轨迹）
    - `base_url`  兼容网关地址；None → 用 SDK 默认（OpenAI 官方）
    - `timeout_s` 单次 HTTP 请求超时（秒）；None → 不传，吃 SDK 默认（read 600s）
    - `extra`     其余参数**原样透传**给 API：temperature / max_tokens / top_p /
                  reasoning_effort 等各家不同的参数都放这里，程序不做解释。
    """

    name: str
    api_key: str | None = None
    base_url: str | None = None
    timeout_s: float | None = DEFAULT_MODEL_TIMEOUT_S
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentConfig:
    """Agent 的静态能力定义。"""
    model: ModelConfig
    system_prompt: str
    tools: list[str] = field(default_factory=list)  # 内置工具名列表，如 ["read_file", "bash"]
    permission_mode: str = "default"                 # default / plan / acceptEdits / bypassPermissions / dontAsk
