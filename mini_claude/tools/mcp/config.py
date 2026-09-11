"""MCP 服务器配置 —— .mini_claude/mcp.json。

格式与 Claude Code 的 mcpServers 完全一致（零学习成本）：

    {
      "mcpServers": {
        "codegraph": {
          "command": "codegraph",
          "args": ["serve", "--mcp"],
          "cwd": "/path/to/indexed/project"   # 可选：服务器工作目录
        }
      }
    }

cwd 尤其重要：codegraph 这类 server 需要知道从哪个项目根找索引
（不传时用进程 cwd，MCP 客户端不主动上报 workspace root）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from mini_claude.config.paths import StoragePaths

DEFAULT_MCP_CONFIG_NAME = "mcp.json"


@dataclass(frozen=True)
class MCPServerConfig:
    """一条 MCP 服务器配置（对应 mcpServers 里的一个条目）。"""
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None  # 服务器工作目录；None → 继承进程 cwd


def load_mcp_config(path: str | Path) -> list[MCPServerConfig]:
    """解析 mcp.json → MCPServerConfig 列表。无 command 的条目跳过。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    servers = raw.get("mcpServers") or {}
    result: list[MCPServerConfig] = []
    for name, cfg in servers.items():
        if not isinstance(cfg, dict) or not cfg.get("command"):
            continue
        result.append(
            MCPServerConfig(
                name=name,
                command=cfg["command"],
                args=list(cfg.get("args") or []),
                env=dict(cfg.get("env") or {}),
                cwd=cfg.get("cwd"),
            )
        )
    return result


def discover_mcp_config(cwd: str | Path | None = None) -> Path | None:
    """在工作区 <cwd>/.mini_claude/mcp.json 找配置文件；不存在返回 None。"""
    base = Path(cwd) if cwd else Path.cwd()
    p = StoragePaths().mcp_file(base)
    return p if p.is_file() else None
