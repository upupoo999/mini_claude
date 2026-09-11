"""config/loader —— 读取 `~/.mini_claude/config.json`（模型配置的唯一来源）。

不再读任何环境变量（`MINI_CLAUDE_MODEL` / `OPENAI_API_KEY` / `OPENAI_BASE_URL` 已移除）。

文件格式（`model` 段里除 name/base_url/api_key 之外的键，一律进 `extra` 透传）：

    {
      "model": {
        "name": "gpt-4o",              // 必填
        "api_key": "sk-...",           // 必填（敏感，落盘权限 0600）
        "base_url": "https://...",     // 可选
        "temperature": 0.2,            // 可选：任意模型参数，原样透传
        "extra": { "top_p": 0.9 }      // 等价写法：显式集中放
      }
    }

失败策略：**不静默降级**。文件缺失 / JSON 损坏 / 必填缺失 / 字段非法都抛
`ConfigError`，消息里统一给出修复入口（`mini-claude config`）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mini_claude.config.agent import RESERVED_EXTRA_KEYS, ModelConfig
from mini_claude.config.paths import DEFAULT as DEFAULT_PATHS, StoragePaths

#: 错误信息里附带的样例，用户可直接照抄。
CONFIG_EXAMPLE = """\
{
  "model": {
    "name": "gpt-4o",
    "api_key": "sk-...",
    "base_url": "https://api.openai.com/v1",
    "temperature": 0.2
  }
}"""

_NAMED_KEYS = ("name", "base_url", "api_key", "extra")


class ConfigError(Exception):
    """配置缺失或非法。消息面向用户，包含修复指引。"""


def _hint(path: Path, reason: str) -> str:
    return (
        f"模型配置不可用（{reason}）：{path}\n"
        f"请运行 `mini-claude config` 生成，或手工创建该文件（api_key 建议 0600）：\n"
        f"{CONFIG_EXAMPLE}"
    )


def model_name_or_default(default: str = "mini-claude", **kwargs: Any) -> str:
    """取模型名用于展示 / 基准标注；配置不可用时回退 `default`（不抛错）。

    展示场景（eval 报告标签）不该因为配置缺失而中断——真正的报错留给
    `load_model_config()`。
    """
    try:
        return load_model_config(**kwargs).name
    except ConfigError:
        return default


def load_model_config(
    path: str | Path | None = None,
    *,
    paths: StoragePaths | None = None,
) -> ModelConfig:
    """读取配置文件并构造 ModelConfig。失败抛 ConfigError。"""
    p = Path(path) if path else (paths or DEFAULT_PATHS).config_file()
    if not p.is_file():
        raise ConfigError(_hint(p, "文件不存在"))
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(_hint(p, f"读取失败：{e}")) from e
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ConfigError(_hint(p, f"JSON 解析失败：{e}")) from e
    return parse_model_config(data, source=str(p))


def parse_model_config(data: Any, *, source: str = "<config>") -> ModelConfig:
    """从已解析的 JSON 数据构造 ModelConfig（纯函数，便于测试）。

    `source` 只用于错误信息，指明是哪个文件出的问题。
    """
    if not isinstance(data, dict):
        raise ConfigError(f"{source}：顶层应是 JSON 对象")

    model = data.get("model")
    if not isinstance(model, dict):
        raise ConfigError(f'{source}：缺少 "model" 段（应为对象）')

    name = _require_non_empty_str(model, "name", source)
    api_key = _require_non_empty_str(model, "api_key", source)

    base_url = model.get("base_url")
    if base_url is not None and not (isinstance(base_url, str) and base_url.strip()):
        raise ConfigError(f'{source}：字段 "base_url" 应为非空字符串（或省略）')

    extra = _collect_extra(model, source)

    # api_key 不放进 extra（已作为独立字段），也不允许出现在 extra
    return ModelConfig(name=name, api_key=api_key, base_url=base_url or None, extra=extra)


def _require_non_empty_str(model: dict, key: str, source: str) -> str:
    value = model.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f'{source}：字段 "{key}" 必填，且应为非空字符串')
    return value.strip()


def _collect_extra(model: dict, source: str) -> dict[str, Any]:
    """把 `extra` 段与「其余顶层键」合并成透传参数字典。

    两种写法等价；同一个键同时出现在两处会报错（避免歧义）。
    """
    extra: dict[str, Any] = {}
    nested = model.get("extra", {})
    if not isinstance(nested, dict):
        raise ConfigError(f'{source}：字段 "extra" 应为对象')
    extra.update(nested)

    for key, value in model.items():
        if key in _NAMED_KEYS:
            continue
        if key in extra:
            raise ConfigError(
                f'{source}：参数 "{key}" 同时写在 extra 和顶层，请只保留一处'
            )
        extra[key] = value

    reserved = sorted(set(extra) & RESERVED_EXTRA_KEYS)
    if reserved:
        raise ConfigError(
            f"{source}：extra 不能包含保留字段 {reserved}（这些由程序自身控制）"
        )
    return extra
