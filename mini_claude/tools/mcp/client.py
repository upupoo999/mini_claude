"""MCP 客户端 —— 通过官方 mcp python SDK 连接任意 MCP Server（stdio）。

只用到 mcp 库的 client 侧（ClientSession + stdio_client）：
进程管理 / JSON-RPC 帧 / initialize 握手 / 能力协商全部由 SDK 处理，
我们只关心三件事：列出工具、调用工具、关连接。

mcp 库是可选依赖：本模块顶层不 import 它，连接时才惰性加载
（bootstrap 捕获 ImportError 做优雅降级）。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from mini_claude.core.protocols import ToolResult

from .config import MCPServerConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RemoteToolInfo:
    """MCP Server 暴露的一个远端工具（描述元数据）。"""
    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool


def _extract_output(result: Any) -> str:
    """把 CallToolResult 归一化成纯文本（TextContent 拼接；其他块打标）。"""
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False, indent=2)
    parts: list[str] = []
    for block in getattr(result, "content", []) or []:
        btype = getattr(block, "type", None)
        if btype == "text":
            parts.append(getattr(block, "text", ""))
        elif btype in ("image", "audio", "resource", "embedded-resource"):
            parts.append(f"[{btype} content omitted]")
        else:
            parts.append(str(block))
    text = "\n".join(parts).strip()
    return text or "(no output)"


class MCPConnection:
    """一条到单个 MCP Server 的 stdio 连接（惰性连接 + 调用失败自动重连）。"""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._read = None
        self._write = None
        self._session = None
        # 关键：必须持有 asynccontextmanager 的引用，否则 __aenter__ 返回后
        # context manager 被 GC → 生成器被 aclose → 流被关（Connection closed）。
        self._stdio_cm = None
        self._session_cm = None

    # ── 连接管理 ────────────────────────────────────────────

    async def connect(self) -> None:
        import mcp
        from mcp.client.stdio import stdio_client

        # StdioServerParameters 的 env/cwd 字段是较新版本才加的，且
        # 1.x 是 dataclass、2.x 是 pydantic BaseModel：按实际字段构造，兼容各版本。
        fields = getattr(mcp.StdioServerParameters, "model_fields", None)
        if fields is None:
            fields = getattr(mcp.StdioServerParameters, "__dataclass_fields__", {})
        kwargs: dict[str, Any] = {"command": self.config.command, "args": self.config.args}
        if "env" in fields and self.config.env is not None:
            kwargs["env"] = self.config.env
        if "cwd" in fields and self.config.cwd is not None:
            kwargs["cwd"] = self.config.cwd
        params = mcp.StdioServerParameters(**kwargs)

        self._stdio_cm = stdio_client(params)
        read, write = await self._stdio_cm.__aenter__()
        self._read, self._write = read, write
        self._session_cm = mcp.ClientSession(read, write)
        session = await self._session_cm.__aenter__()
        self._session = session
        try:
            await session.initialize()
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        # 反序退出：先 session 再 stdio（与 async with 的退出顺序一致）
        session_cm, self._session_cm = self._session_cm, None
        if session_cm is not None:
            try:
                await session_cm.__aexit__(None, None, None)
            except Exception:
                pass
        stdio_cm, self._stdio_cm = self._stdio_cm, None
        if stdio_cm is not None:
            try:
                await stdio_cm.__aexit__(None, None, None)
            except Exception:
                pass
        self._session = None
        self._read = None
        self._write = None

    async def _ensure_connected(self) -> None:
        if self._session is None:
            await self.connect()

    # ── MCP 方法 ────────────────────────────────────────────

    async def list_tools(self) -> list[RemoteToolInfo]:
        await self._ensure_connected()
        result = await self._session.list_tools()
        infos: list[RemoteToolInfo] = []
        for t in result.tools:
            annotations = getattr(t, "annotations", None)
            # mcp 2.x 的 pydantic 模型属性是 snake_case（read_only_hint），
            # camelCase（readOnlyHint）只是 JSON 别名；两者都兼容。
            read_only = bool(
                (getattr(annotations, "read_only_hint", None)
                 or getattr(annotations, "readOnlyHint", None))
                if annotations else False
            )
            infos.append(
                RemoteToolInfo(
                    name=t.name,
                    description=t.description or "",
                    input_schema=dict(
                        getattr(t, "input_schema", None) or getattr(t, "inputSchema", {}) or {}
                    ),
                    read_only=read_only,
                )
            )
        return infos

    async def call_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
        try:
            await self._ensure_connected()
        except Exception as e:
            return ToolResult(
                ok=False, is_error=True,
                output=f"MCP connection failed ({self.config.name}): {e}",
            )
        try:
            result = await self._session.call_tool(name, arguments=args)
        except Exception as e:
            # 会话可能已损坏：断开，下次调用自动重连
            await self.close()
            return ToolResult(
                ok=False, is_error=True,
                output=f"MCP tool error ({self.config.name}/{name}): {e}",
            )
        is_error = bool(getattr(result, "isError", False))
        return ToolResult(ok=not is_error, is_error=is_error, output=_extract_output(result))


class MCPManager:
    """管理一组 MCP 连接：start() 逐个连接，close() 统一关闭。

    单个服务器失败只跳过它自己（记警告），不影响 agent 其他工具。
    """

    def __init__(self, servers: list[MCPServerConfig]) -> None:
        self._servers = servers
        self._connections: dict[str, MCPConnection] = {}

    async def start(self) -> list[MCPConnection]:
        connected: list[MCPConnection] = []
        for cfg in self._servers:
            conn = MCPConnection(cfg)
            try:
                await conn.connect()
            except Exception as e:
                logger.warning("MCP server '%s' unavailable, skipped: %s", cfg.name, e)
                await conn.close()
                continue
            self._connections[cfg.name] = conn
            connected.append(conn)
        return connected

    async def close(self) -> None:
        for conn in list(self._connections.values()):
            await conn.close()
        self._connections.clear()
