"""MCP 集成测试。

- 配置解析 / 适配器元数据：不依赖 mcp 库（纯逻辑）
- 端到端（假 server / 真 codegraph）：依赖 mcp python 库，未安装时跳过
- codegraph 集成还要 MINI_CLAUDE_TEST_CODEGRAPH_DIR 指向一个已索引、
  且 SQLite 可读的项目（/mnt 盘上的 WAL 索引不可用，需放原生文件系统）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.agent_factory import attach_mcp_tools, create_agent
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.core.protocols import ToolContext
from mini_claude.models.mock import MockModel
from mini_claude.tools.mcp import (
    MCPServerConfig,
    MCPManager,
    MCPToolAdapter,
    build_mcp_tools,
    discover_mcp_config,
    load_mcp_config,
)
from mini_claude.tools.mcp.client import RemoteToolInfo
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter

# ── 假 MCP server（纯 stdlib NDJSON，模拟 initialize/tools/list/tools/call）──
FAKE_SERVER_CODE = r'''
import json, sys

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the text argument back.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "info",
        "description": "Return a read-only info block.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True},
    },
]

def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        continue
    method = msg.get("method")
    msgid = msg.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": msgid, "result": {
            "protocolVersion": msg.get("params", {}).get("protocolVersion", "2024-11-05"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fake-mcp", "version": "0.1"},
        }})
    elif method in ("notifications/initialized", "notifications/cancelled"):
        pass  # 通知：无 id，不回
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": msgid, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        params = msg.get("params", {})
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "echo":
            send({"jsonrpc": "2.0", "id": msgid, "result": {
                "content": [{"type": "text", "text": "echo:" + args.get("text", "")}],
                "isError": False,
            }})
        elif name == "info":
            send({"jsonrpc": "2.0", "id": msgid, "result": {
                "content": [{"type": "text", "text": "read-only-info"}],
                "isError": False,
            }})
        else:
            send({"jsonrpc": "2.0", "id": msgid, "result": {
                "content": [{"type": "text", "text": "unknown tool " + str(name)}],
                "isError": True,
            }})
    elif method == "ping":
        send({"jsonrpc": "2.0", "id": msgid, "result": {}})
'''


def _fake_servers() -> list[MCPServerConfig]:
    return [
        MCPServerConfig(
            name="fake",
            command=sys.executable,
            args=["-c", FAKE_SERVER_CODE],
        )
    ]


# ═══════════════ 配置解析（不依赖 mcp 库）═══════════════

class TestMCPConfig(unittest.TestCase):
    def test_load_mcp_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mcp.json"
            p.write_text(json.dumps({
                "mcpServers": {
                    "codegraph": {
                        "command": "codegraph",
                        "args": ["serve", "--mcp"],
                        "cwd": "/tmp/proj",
                    },
                    "broken": {},  # 无 command → 跳过
                }
            }))
            servers = load_mcp_config(p)
        self.assertEqual(len(servers), 1)
        s = servers[0]
        self.assertEqual(s.name, "codegraph")
        self.assertEqual(s.command, "codegraph")
        self.assertEqual(s.args, ["serve", "--mcp"])
        self.assertEqual(s.cwd, "/tmp/proj")

    def test_discover_mcp_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(discover_mcp_config(base))
            d = base / ".mini_claude"
            d.mkdir()
            (d / "mcp.json").write_text("{}")
            self.assertEqual(discover_mcp_config(base), d / "mcp.json")


# ═══════════════ 适配器元数据（不依赖 mcp 库）═══════════════

class TestMCPAdapter(unittest.TestCase):
    def _adapter(self, read_only: bool) -> MCPToolAdapter:
        class _StubConn:
            async def call_tool(self, name, args):
                return None

        info = RemoteToolInfo(
            name="codegraph_explore",
            description="explore",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            read_only=read_only,
        )
        return MCPToolAdapter(_StubConn(), "codegraph", info)

    def test_name_mapping(self):
        a = self._adapter(True)
        self.assertEqual(a.name, "mcp__codegraph__codegraph_explore")
        self.assertEqual(a.input_schema["properties"]["query"]["type"], "string")

    def test_read_only_capabilities(self):
        self.assertTrue(self._adapter(True).capabilities.read_only)
        self.assertTrue(self._adapter(True).capabilities.plan_safe)
        self.assertFalse(self._adapter(False).capabilities.read_only)  # 保守：非只读


# ═══════════════ 端到端（需要 mcp 库）═══════════════

class TestMCPEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        try:
            import mcp  # noqa: F401
        except ImportError:
            self.skipTest("mcp python package not installed — run: pip install mcp")

    async def test_fake_server_roundtrip(self):
        manager = MCPManager(_fake_servers())
        adapters = await build_mcp_tools(manager)
        try:
            self.assertEqual(
                {a.name for a in adapters},
                {"mcp__fake__echo", "mcp__fake__info"},
            )
            by_name = {a.name: a for a in adapters}
            self.assertFalse(by_name["mcp__fake__echo"].capabilities.read_only)
            self.assertTrue(by_name["mcp__fake__info"].capabilities.read_only)
            ctx = ToolContext(cwd="/tmp")
            res = await by_name["mcp__fake__echo"].run({"text": "hello"}, ctx)
            self.assertTrue(res.ok)
            self.assertEqual(res.output, "echo:hello")
        finally:
            await manager.close()

    async def test_attach_mcp_tools_wiring(self):
        """create_agent + attach：注册进 registry、追加 tool_names、权限正确放行。"""
        config = AgentConfig(
            model=ModelConfig(name="mock"),
            system_prompt="s",
            tools=["run_shell"],
            permission_mode="default",
        )
        loop = create_agent(
            config=config,
            run_config=RunConfig(),
            approval=AutoApproveHandler(),
            presenter=NullPresenter(),
            model=MockModel(["done"]),
            mcp_servers=_fake_servers(),
        )
        self.assertIsNotNone(loop.mcp_manager)
        adapters = await attach_mcp_tools(loop)
        try:
            self.assertEqual(len(adapters), 2)
            self.assertIn("mcp__fake__info", loop._tool_names)
            self.assertIn("mcp__fake__echo", loop._tool_names)

            # 权限：readOnlyHint=True → default 模式自动 allow（_caps_for 回退生效）
            info = loop._registry.get("mcp__fake__info")
            d = loop._policy.check(info, {}, cwd="/tmp")
            self.assertEqual(d.action, "allow", d.reason)
            # 非只读 → fail-closed ask
            echo = loop._registry.get("mcp__fake__echo")
            d2 = loop._policy.check(echo, {"text": "x"}, cwd="/tmp")
            self.assertEqual(d2.action, "ask", d2.reason)
        finally:
            await loop.mcp_manager.close()

    async def test_mcp_view_command(self):
        """/mcp 只读查看：列出 server + 工具详情，不做运行时增删。"""
        from mini_claude.entrypoints.commands import handle_repl_command

        config = AgentConfig(
            model=ModelConfig(name="mock"),
            system_prompt="s",
            tools=["run_shell"],
            permission_mode="default",
        )
        loop = create_agent(
            config=config,
            run_config=RunConfig(),
            approval=AutoApproveHandler(),
            presenter=NullPresenter(),
            model=MockModel(["done"]),
            mcp_servers=_fake_servers(),
        )
        await attach_mcp_tools(loop)
        try:
            self.assertTrue(await handle_repl_command(loop, None, "/mcp"))
            self.assertTrue(await handle_repl_command(loop, None, "/mcp fake"))
            self.assertTrue(await handle_repl_command(loop, None, "/mcp unknown"))  # 未知 server 不报错
        finally:
            await loop.mcp_manager.close()

    async def test_codegraph_integration(self):
        proj = os.environ.get("MINI_CLAUDE_TEST_CODEGRAPH_DIR")
        if not proj or not (Path(proj) / ".codegraph").is_dir():
            self.skipTest(
                "set MINI_CLAUDE_TEST_CODEGRAPH_DIR to an indexed project "
                "(native fs, not /mnt) to run the codegraph integration test"
            )
        servers = [
            MCPServerConfig(
                name="codegraph",
                command="codegraph",
                args=["serve", "--mcp"],
                cwd=proj,
            )
        ]
        manager = MCPManager(servers)
        adapters = await build_mcp_tools(manager)
        try:
            self.assertTrue(adapters, "codegraph exposed no tools")
            names = {a.name for a in adapters}
            self.assertIn("mcp__codegraph__codegraph_explore", names)
            adapter = next(a for a in adapters if a.name.endswith("codegraph_explore"))
            self.assertTrue(adapter.capabilities.read_only)
            res = await adapter.run(
                {"query": "main", "projectPath": proj},
                ToolContext(cwd=proj),
            )
            self.assertTrue(res.ok, res.output)
            self.assertGreater(len(res.output), 0)
        finally:
            await manager.close()


if __name__ == "__main__":
    unittest.main()
