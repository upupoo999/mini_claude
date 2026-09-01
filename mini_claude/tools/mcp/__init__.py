"""MCP 工具来源 —— 把任意 MCP Server 的工具包装成 core.Tool。

架构位置：与 tools/builtin/ 平级，都是 Tool 协议的「实现来源」。
- BuiltinTool        内置工具（read/write/bash...）
- MCPToolAdapter     远端 MCP 工具（通过官方 mcp python SDK 走 stdio JSON-RPC）

依赖策略：mcp 库是可选依赖。config/adapter 不 import mcp 库，
只有 client.py 在真正连接时才惰性 import —— 没装 mcp 库时整个 MCP
能力优雅降级（bootstrap 捕获 ImportError 只告警，不拖垮 agent）。
"""
from __future__ import annotations

from .adapter import MCPToolAdapter, build_mcp_tools
from .client import MCPConnection, MCPManager, RemoteToolInfo
from .config import MCPServerConfig, discover_mcp_config, load_mcp_config

__all__ = [
    "MCPConnection",
    "MCPManager",
    "MCPServerConfig",
    "MCPToolAdapter",
    "RemoteToolInfo",
    "build_mcp_tools",
    "discover_mcp_config",
    "load_mcp_config",
]
