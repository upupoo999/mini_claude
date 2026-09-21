"""config/specs —— 配置文件（TOML）的数据形状与默认值。

对照 Codex 的 `config.toml`：顶层选模型 / provider，其余分组。
这里只有**纯数据 + 解析**（不发警告之外不产生副作用），读文件在 `config/loader.py`。

    model = "glm-5.3-flash"
    model_provider = "micuapi"

    [model_providers.micuapi]
    api_key = "sk-..."        # 必填
    base_url = "https://..."  # 可选
    temperature = 0.2         # 未识别键 → 原样透传给模型请求

    [agent]                   # 静态能力（覆盖 AgentConfig / RunConfig 默认值）
    [context]                 # 压缩与窗口参数
    [retry]                   # 模型调用失败的重试参数

三条规则贯穿全文：
- 结构性问题（缺 model / provider 段 / api_key）→ 报错，不猜；
- 可选项写错（类型不对、数值越界、未知键）→ 一行告警 + 用默认值，绝不崩在启动路径；
- provider 段只解释 `name`/`base_url`/`api_key`，其余原样透传（但不许出现保留键）。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from mini_claude.config.agent import (
    DEFAULT_MODEL_TIMEOUT_S,
    RESERVED_EXTRA_KEYS,
    ModelConfig,
)

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """配置缺失或非法。消息面向用户，包含修复指引。

    定义在这里（而不是 loader）是因为解析器要用它，而 loader 反过来 import 解析器。
    `mini_claude.config.loader.ConfigError` 仍然可用（re-export）。

    `summary` 是**第一条**（一句话说清哪里不对）。CLI 启动时只打印它 ——
    否则用户启动一次就被几十行模板刷屏（W6-T12）；完整模板用 `mini-claude config` 看。
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.summary = message.splitlines()[0] if message else message


#: 顶层允许的键（其余 → 告警忽略）
TOP_LEVEL_KEYS = frozenset(
    {"model", "model_provider", "model_providers", "agent", "context", "retry"}
)

#: provider 段里由程序解释的键：不透传给请求
PROVIDER_HANDLED_KEYS = frozenset({"name", "base_url", "api_key", "timeout_s"})

#: provider 段里出现即报错的键：这些是请求/配置的结构本身，由程序拼装，
#: 用户填进去会覆盖程序算好的请求参数
#: （`RESERVED_EXTRA_KEYS` 是这些键的权威名单，`extra` 也已经不是合法写法了）
FORBIDDEN_PROVIDER_KEYS = (RESERVED_EXTRA_KEYS - PROVIDER_HANDLED_KEYS) | {"extra"}

#: `[agent]` 允许的键
AGENT_KEYS = frozenset(
    {"permission_mode", "max_turns", "timeout_s", "tools", "system_prompt"}
)

#: `[context]` 允许的键
CONTEXT_KEYS = frozenset(
    {"window", "threshold", "force_threshold", "warn_ratio", "turns",
     "force_turns", "keep_recent", "keep_recent_manual", "keep_recent_force",
     "keep_recent_tool_results", "keep_recent_tool_rounds", "cooldown"}
)

#: `[retry]` 允许的键
RETRY_KEYS = frozenset({"attempts", "max_elapsed_s"})

#: 合法权限模式（与 AgentConfig.permission_mode 一致）
PERMISSION_MODES = ("default", "plan", "acceptEdits", "bypassPermissions", "dontAsk")


@dataclass
class ContextSpec:
    """压缩 / 窗口参数；默认值 == `RunConfig` 的同名字段（有测试防漂移）。"""

    window: int = 1_000_000
    threshold: float = 0.8
    force_threshold: float = 0.95
    warn_ratio: float = 0.6
    turns: int = 120
    force_turns: int = 250
    keep_recent: int = 15
    keep_recent_manual: int = 8
    keep_recent_force: int = 3
    keep_recent_tool_results: int = 5
    keep_recent_tool_rounds: int = 5
    cooldown: int = 10


@dataclass
class AgentSpec:
    """`[agent]` 段：静态能力的可配置部分（缺省 = 用程序默认值）。"""

    permission_mode: str = "default"
    max_turns: int = 50
    timeout_s: float | None = 1800.0
    tools: list[str] = field(default_factory=list)   # 空 = 全量内置工具
    system_prompt: str | None = None                 # None = 内置默认提示词


@dataclass
class RetrySpec:
    """`[retry]` 段：模型调用失败的重试参数（默认值 == `RunConfig` 同名字段，有测试防漂移）。"""

    attempts: int = 2              # 额外重试次数（0 = 不重试）
    max_elapsed_s: float = 60.0    # 一次模型调用内累计等待上限（秒；0 = 不等待）


@dataclass
class AppConfig:
    """配置文件解析后的全量结果。"""

    model: ModelConfig
    agent: AgentSpec = field(default_factory=AgentSpec)
    context: ContextSpec = field(default_factory=ContextSpec)
    retry: RetrySpec = field(default_factory=RetrySpec)


# ── 解析 ──────────────────────────────────────────────────────────

def parse_app_config(data: Any, *, source: str = "<config>") -> AppConfig:
    """把已解析的 TOML 数据变成 `AppConfig`（纯函数，便于测试）。

    结构性缺失抛 `ConfigError`；可选项的毛病只告警（见模块 docstring）。
    """
    if not isinstance(data, dict):
        raise ConfigError(f"{source}：顶层应是 TOML 表（key = value）")

    model_name = _require_str(data, "model", source)
    provider_id = _require_str(data, "model_provider", source)

    providers = data.get("model_providers")
    if not isinstance(providers, dict):
        raise ConfigError(
            f'{source}：缺少 [model_providers.<id>] 段（model_provider = "{provider_id}"）'
        )
    section = providers.get(provider_id)
    if section is None:
        known = ", ".join(sorted(str(k) for k in providers)) or "（无）"
        raise ConfigError(
            f'{source}：找不到 [model_providers.{provider_id}]'
            f"（已定义的 provider：{known}）"
        )
    if not isinstance(section, dict):
        raise ConfigError(f"{source}：[model_providers.{provider_id}] 应是 TOML 表")

    model = _parse_provider(section, model_name=model_name,
                            provider_id=provider_id, source=source)
    agent = _parse_agent(data.get("agent"), source=source)
    context = _parse_context(data.get("context"), source=source)
    retry = _parse_retry(data.get("retry"), source=source)

    for key in data:
        if key not in TOP_LEVEL_KEYS:
            _warn(source, f"顶层未知键 {key!r} 已忽略（可用：{', '.join(sorted(TOP_LEVEL_KEYS))}）")

    return AppConfig(model=model, agent=agent, context=context, retry=retry)


def _parse_provider(
    section: dict, *, model_name: str, provider_id: str, source: str
) -> ModelConfig:
    api_key = section.get("api_key")
    if not isinstance(api_key, str) or not api_key.strip():
        # 注意：这里的报错文本不能带上 api_key 本身（敏感信息不进日志/终端历史）
        raise ConfigError(
            f"{source}：[model_providers.{provider_id}] 的 \"api_key\" 必填，"
            "且应为非空字符串（建议文件权限 0600）"
        )

    base_url = section.get("base_url")
    if base_url is not None and (not isinstance(base_url, str) or not base_url.strip()):
        raise ConfigError(
            f'{source}：[model_providers.{provider_id}."base_url"] 应为非空字符串（或省略）'
        )

    forbidden = sorted(FORBIDDEN_PROVIDER_KEYS & set(section))
    if forbidden:
        raise ConfigError(
            f"{source}：[model_providers.{provider_id}] 不能包含保留字段 {forbidden}"
            "（这些由程序拼装请求时使用）"
        )

    timeout_s = _provider_timeout(
        section.get("timeout_s", DEFAULT_MODEL_TIMEOUT_S), source,
        label=f"[model_providers.{provider_id}].timeout_s",
    )

    # 其余键**原样透传**：不同 provider 的参数（temperature / max_tokens /
    # reasoning_effort / top_p …）程序不做解释
    extra = {
        k: v for k, v in section.items() if k not in PROVIDER_HANDLED_KEYS
    }
    return ModelConfig(
        name=model_name, api_key=api_key.strip(),
        base_url=base_url.strip() if base_url else None, extra=extra,
        timeout_s=timeout_s,
    )


def _parse_agent(raw: Any, *, source: str) -> AgentSpec:
    spec = AgentSpec()
    if raw is None:
        return spec
    if not isinstance(raw, dict):
        _warn(source, "[agent] 应是 TOML 表，已忽略")
        return spec

    for key in raw:
        if key not in AGENT_KEYS:
            _warn(source, f"[agent] 未知键 {key!r} 已忽略")

    if "permission_mode" in raw:
        mode = raw["permission_mode"]
        if isinstance(mode, str) and mode in PERMISSION_MODES:
            spec.permission_mode = mode
        else:
            _warn(source, f"[agent].permission_mode 非法 {mode!r}，用默认 {spec.permission_mode!r}")

    spec.max_turns = _bounded_int(raw, spec.max_turns, source, "agent.max_turns", minimum=1)
    spec.timeout_s = _timeout(raw.get("timeout_s", spec.timeout_s), spec.timeout_s, source)

    if "tools" in raw:
        tools = raw["tools"]
        if isinstance(tools, list) and all(isinstance(t, str) for t in tools):
            spec.tools = list(tools)
        else:
            _warn(source, "[agent].tools 应是字符串数组，用默认（全量工具）")

    if "system_prompt" in raw:
        prompt = raw["system_prompt"]
        if isinstance(prompt, str) and prompt.strip():
            spec.system_prompt = prompt
        else:
            _warn(source, "[agent].system_prompt 应为非空字符串，用默认提示词")
    return spec


def _parse_context(raw: Any, *, source: str) -> ContextSpec:
    spec = ContextSpec()
    if raw is None:
        return spec
    if not isinstance(raw, dict):
        _warn(source, "[context] 应是 TOML 表，已忽略")
        return spec

    for key in raw:
        if key not in CONTEXT_KEYS:
            _warn(source, f"[context] 未知键 {key!r} 已忽略")

    spec.window = _bounded_int(raw, spec.window, source, "context.window", minimum=1)
    spec.turns = _bounded_int(raw, spec.turns, source, "context.turns", minimum=0)
    spec.force_turns = _bounded_int(raw, spec.force_turns, source, "context.force_turns", minimum=0)
    spec.keep_recent = _bounded_int(raw, spec.keep_recent, source, "context.keep_recent", minimum=1)
    spec.keep_recent_manual = _bounded_int(
        raw, spec.keep_recent_manual, source, "context.keep_recent_manual", minimum=1)
    spec.keep_recent_force = _bounded_int(
        raw, spec.keep_recent_force, source, "context.keep_recent_force", minimum=1)
    spec.keep_recent_tool_results = _bounded_int(
        raw, spec.keep_recent_tool_results, source, "context.keep_recent_tool_results", minimum=0)
    spec.keep_recent_tool_rounds = _bounded_int(
        raw, spec.keep_recent_tool_rounds, source, "context.keep_recent_tool_rounds", minimum=0)
    spec.cooldown = _bounded_int(raw, spec.cooldown, source, "context.cooldown", minimum=0)

    spec.threshold = _ratio(raw, spec.threshold, source, "context.threshold")
    spec.force_threshold = _ratio(raw, spec.force_threshold, source, "context.force_threshold")
    spec.warn_ratio = _ratio(raw, spec.warn_ratio, source, "context.warn_ratio")
    return spec


def _parse_retry(raw: Any, *, source: str) -> RetrySpec:
    """`[retry]` 段：缺段/缺键都用默认值（现有配置文件不需要改）。"""
    spec = RetrySpec()
    if raw is None:
        return spec
    if not isinstance(raw, dict):
        _warn(source, "[retry] 应是 TOML 表，已忽略")
        return spec

    for key in raw:
        if key not in RETRY_KEYS:
            _warn(source, f"[retry] 未知键 {key!r} 已忽略")

    # attempts = 0 是合法值：它是"关掉重试"的开关，不是配置错误
    spec.attempts = _bounded_int(raw, spec.attempts, source, "retry.attempts", minimum=0)
    spec.max_elapsed_s = _non_negative_float(
        raw, spec.max_elapsed_s, source, "retry.max_elapsed_s"
    )
    return spec


# ── 取值工具（越界/类型错 → 告警 + 默认值）─────────────────────────

def _warn(source: str, message: str) -> None:
    logger.warning("配置警告（%s）：%s", source, message)


def _require_str(data: dict, key: str, source: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f'{source}：顶层 "{key}" 必填，且应为非空字符串')
    return value.strip()


def _bounded_int(
    raw: dict, default: int, source: str, label: str, *, minimum: int
) -> int:
    value = raw.get(label.split(".")[-1], default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _warn(source, f"{label} 应为 ≥ {minimum} 的整数，用默认 {default}")
        return default
    return value


def _ratio(raw: dict, default: float, source: str, label: str) -> float:
    value = raw.get(label.split(".")[-1], default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 < value <= 1):
        _warn(source, f"{label} 应在 (0, 1] 区间，用默认 {default}")
        return default
    return float(value)


def _non_negative_float(raw: dict, default: float, source: str, label: str) -> float:
    value = raw.get(label.split(".")[-1], default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        _warn(source, f"{label} 应为 ≥ 0 的数值，用默认 {default}")
        return default
    return float(value)


def _timeout(value: Any, default: float | None, source: str) -> float | None:
    """`timeout_s`：正数 = 秒；0 = 不限（None）；其余非法 → 告警用默认。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _warn(source, f"agent.timeout_s 应为数字（0 = 不限），用默认 {default}")
        return default
    if value == 0:
        return None
    if value < 0:
        _warn(source, f"agent.timeout_s 不能为负，用默认 {default}")
        return default
    return float(value)


def _provider_timeout(value: Any, source: str, *, label: str) -> float | None:
    """provider 的 `timeout_s`：正数 = 秒；0 = 不传（回落到 SDK 默认）；非法 → 告警用默认。

    与 `agent.timeout_s` 的 0 语义**不同**：这里是"这一次 HTTP 请求等多久"，
    `0` 表示不接管 —— 适配器不传 `timeout=`，于是吃 openai SDK 的默认值
    （`read=600s`）。想要"永不超时"得填一个很大的秒数。
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _warn(source, f"{label} 应为数字（秒，0 = 用 SDK 默认），用默认 {DEFAULT_MODEL_TIMEOUT_S:g}")
        return DEFAULT_MODEL_TIMEOUT_S
    if value == 0:
        return None
    if value < 0:
        _warn(source, f"{label} 不能为负，用默认 {DEFAULT_MODEL_TIMEOUT_S:g}")
        return DEFAULT_MODEL_TIMEOUT_S
    return float(value)


def render_config_template() -> str:
    """带注释的配置模板（纯字符串常量）。

    用途：文件缺失时打印 / `mini-claude config --edit` 首次创建。
    """
    return '''# mini-claude 配置（唯一入口）
# 位置：~/.mini_claude/config.toml（权限建议 0600）
# 改完重启 mini-claude 生效；`mini-claude config` 可打印本文件路径。
# 结构对齐 Codex：顶层选模型 / provider，其余分组。

# ── 顶层：选模型与 provider ──────────────────────────────────────
model = "gpt-4o"                # 必填：模型名
model_provider = "openai"       # 必填：用下面哪一段 provider

[model_providers.openai]
name = "OpenAI"                              # provider 显示名（可选，不参与请求）
base_url = "https://api.openai.com/v1"       # 可选；省略 → SDK 默认
api_key = "sk-..."                           # 必填（敏感，别提交到 git）
timeout_s = 120                              # 单次 HTTP 请求超时（秒）；0 = 不接管，用 SDK 默认（read 600s）

# 未识别的键**原样透传**给 chat completions 请求：
# 不同 provider 的参数不同（temperature / max_tokens / top_p / reasoning_effort …），
# 程序不做解释，只负责发出去。
temperature = 0.2
max_tokens = 8192

# ── Agent：静态能力 ─────────────────────────────────────────────
[agent]
permission_mode = "default"   # default / plan / acceptEdits / bypassPermissions / dontAsk
max_turns = 50                # 单次运行最大轮数
timeout_s = 1800              # 单次运行墙钟上限（秒）；0 = 不限
# tools = ["read_file", "grep_search"]   # 省略 = 全量内置工具
# system_prompt = """你是一个……"""      # 省略 = 内置默认提示词

# ── context：窗口与压缩 ─────────────────────────────────────────
[context]
window = 1000000              # 模型上下文窗口（token）
threshold = 0.8               # 触发区：占比 ≥ 此值
force_threshold = 0.95        # 强制区：占比 > 此值
warn_ratio = 0.6              # 预警区：占比 ≥ 此值（只裁剪副本）
turns = 120                   # 触发区：活跃轮次 ≥
force_turns = 250             # 强制区：累计轮次 ≥
keep_recent = 15              # 自动压缩保留最近轮数
keep_recent_manual = 8        # /compact 保留轮数
keep_recent_force = 3         # 强制压缩保留轮数
keep_recent_tool_results = 5  # L1：保留最近 N 个可剪工具结果（0 = 全剪）
keep_recent_tool_rounds = 5   # L2(a)：保留最近 N 个工具回合
cooldown = 10                 # 压缩后冷却轮数

# ── retry：模型调用失败时的重试 ─────────────────────────────────
[retry]
attempts = 2                  # 可重试错误（网络 / 超时 / 5xx / 429）的额外重试次数；0 = 不重试
max_elapsed_s = 60            # 一次模型调用内累计等待上限（秒）；0 = 不等待
'''
