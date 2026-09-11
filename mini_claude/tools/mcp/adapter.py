"""MCPToolAdapter —— 把远端 MCP 工具包装成 core.Tool。

与 BuiltinTool 平级：都是 Tool 协议的实现（core/protocols.py 只认契约）。

两个关键映射：
1. 命名：本地名 mcp__<server>__<tool>（对齐 Claude Code 的 mcp__ 前缀），
   权限规则/工具列表直接用这个名。
2. 能力：MCP 工具自带 readOnlyHint 注解 → read_only=True 走「只读自动放行」；
   没有注解的保守按非只读处理 → 默认 ask（fail-closed，与权限系统零改动对接）。
"""
from __future__ import annotations

import logging
from typing import Any

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.tools.permissions import ToolCapabilities

from .client import MCPConnection, MCPManager, RemoteToolInfo

logger = logging.getLogger(__name__)

#: 远端工具的兜底超时：MCP server 可能永远不返回，没有兜底就会挂死整个 Run（W3-T4）
MCP_TOOL_TIMEOUT_S = 60.0


def _capabilities(read_only: bool) -> ToolCapabilities:
    if read_only:
        return ToolCapabilities(
            read_only=True, plan_safe=True, concurrency_safe=True,
            timeout_s=MCP_TOOL_TIMEOUT_S,
        )
    # 未知副作用 → 保守：不自动放行（fail-closed）
    return ToolCapabilities(
        read_only=False, plan_safe=False, concurrency_safe=False,
        timeout_s=MCP_TOOL_TIMEOUT_S,
    )


class MCPToolAdapter:
    """远端 MCP 工具在本地 Tool 协议下的适配器。"""

    def __init__(self, conn: MCPConnection, server: str, tool: RemoteToolInfo) -> None:
        self._conn = conn
        self._server = server
        self._remote_name = tool.name
        self.name = f"mcp__{server}__{tool.name}"
        self.description = tool.description
        self.input_schema = tool.input_schema
        self.capabilities = _capabilities(tool.read_only)

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return await self._conn.call_tool(self._remote_name, args)


async def build_mcp_tools(manager: MCPManager) -> list[MCPToolAdapter]:
    """连接 manager 里的全部服务器，返回工具适配器列表。

    单个服务器连接/列工具失败只跳过它自己，不影响其他服务器。
    """
    adapters: list[MCPToolAdapter] = []
    for conn in await manager.start():
        try:
            infos = await conn.list_tools()
        except Exception as e:
            logger.warning("MCP server '%s' list_tools failed, skipped: %s", conn.config.name, e)
            await conn.close()
            continue
        for info in infos:
            adapters.append(MCPToolAdapter(conn, conn.config.name, info))
    return adapters
