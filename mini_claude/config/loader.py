"""config/loader —— 读取 `~/.mini_claude/config.toml`（配置的唯一来源）。

不读任何环境变量（`MINI_CLAUDE_MODEL` / `OPENAI_API_KEY` / `OPENAI_BASE_URL` 已移除）；
只认 TOML，不保留旧的 `config.json` 兼容（发现旧文件时给**迁移指引**，不自动转换 ——
程序不写 TOML，避免引入 `tomli-w`）。

分工：本模块负责「从磁盘到结构化数据」（读文件 / 解析 TOML / 包错误信息 + 修复指引）；
数据形状与取值校验在 `config/specs.py`（纯函数，可单测）。

失败策略：**不静默降级**。文件缺失 / TOML 语法错 / 结构性缺失都抛 `ConfigError`，
消息里统一给出修复入口（`mini-claude config`），且**绝不回显 api_key**。
"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from mini_claude.config.paths import DEFAULT as DEFAULT_PATHS, StoragePaths
from mini_claude.config.specs import (
    AppConfig,
    ConfigError,
    parse_app_config,
    render_config_template,
)

__all__ = [
    "ConfigError", "load_app_config", "parse_app_config",
    "model_name_or_default", "render_config_template", "migration_hint",
]


def _hint(path: Path, reason: str, *, legacy: Path | None = None) -> str:
    msg = (
        f"配置不可用（{reason}）：{path}\n"
        f"请运行 `mini-claude config` 查看路径，或按下面的模板手工创建"
        f"（api_key 建议 0600）：\n\n{render_config_template()}\n\n"
        # 说清"接下来会怎样"：启动失败而不是拿默认值悄悄跑（W6-T12 需求 §5.10）
        f"本次启动已退出（不会用默认值继续跑）。修好上面的问题后再启动。"
    )
    if legacy is not None and legacy.is_file():
        msg += (
            f"\n\n注意：检测到旧格式 {legacy}。配置文件已改为 TOML（config.toml），"
            "程序不会自动转换，请按上面模板手工迁移后删除旧文件。"
        )
    return msg


def migration_hint(paths: StoragePaths | None = None) -> str | None:
    """旧 `config.json` 存在时返回迁移指引，否则 None（供 REPL/CLI 提示）。"""
    p = paths or DEFAULT_PATHS
    legacy = p.legacy_config_file()
    if not legacy.is_file():
        return None
    return (
        f"检测到旧配置 {legacy}：配置格式已改为 TOML，"
        f"请迁移到 {p.config_file()}（见 `mini-claude config`）"
    )


def model_name_or_default(default: str = "mini-claude", **kwargs: Any) -> str:
    """取模型名用于展示 / 基准标注；配置不可用时回退 `default`（不抛错）。

    展示场景（eval 报告标签）不该因为配置缺失而中断 —— 真正的报错留给
    `load_app_config()`。
    """
    try:
        return load_app_config(**kwargs).model.name
    except ConfigError:
        return default


def load_app_config(
    path: str | Path | None = None,
    *,
    paths: StoragePaths | None = None,
) -> AppConfig:
    """读取 config.toml 并构造 `AppConfig`。失败抛 `ConfigError`。"""
    storage = paths or DEFAULT_PATHS
    p = Path(path) if path else storage.config_file()
    if p.exists() and not p.is_file():
        # 目录 / 设备文件占着位置：说"文件不存在"会把用户引向错误的方向（W6-T12）
        raise ConfigError(_hint(p, "这个路径不是文件（是目录？）"))
    if not p.is_file():
        raise ConfigError(_hint(p, "文件不存在", legacy=storage.legacy_config_file()))
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as e:
        # 权限 / 编码 / IO：带上原始原因（路径已在上面给过）
        raise ConfigError(_hint(p, f"读取失败：{e}")) from e
    try:
        data = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as e:
        # tomllib 的报错里自带行列信息，直接带上（用户能定位到具体行）
        raise ConfigError(_hint(p, f"TOML 语法错误：{e}")) from e
    return parse_app_config(data, source=str(p))
