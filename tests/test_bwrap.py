"""execution/bwrap —— L2 硬沙盒（只读根 + 工作区可写 + 可选断网 + 超时）。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.core.protocols import ToolContext
from mini_claude.execution import BwrapExecEnv
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.registry import ToolRegistry


@unittest.skipUnless(BwrapExecEnv.available(), "bwrap 未安装，跳过")
class TestBwrapExecEnv(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.workspace = Path(self.tmp) / "ws"
        self.workspace.mkdir()
        self.env = BwrapExecEnv(self.workspace)

    async def test_workspace_write(self):
        r = await self.env.run("echo ok > f.txt && cat f.txt", cwd=str(self.workspace), timeout=10)
        self.assertTrue(r.ok, r.output)
        self.assertIn("ok", r.output)
        self.assertTrue((self.workspace / "f.txt").is_file())

    async def test_outside_readonly(self):
        r = await self.env.run("touch /etc/bwrap-test-xyz", cwd=str(self.workspace), timeout=10)
        self.assertFalse(r.ok)

    async def test_timeout(self):
        r = await self.env.run("sleep 60", cwd=str(self.workspace), timeout=0.5)
        self.assertTrue(r.timed_out)

    async def test_network_isolation_if_available(self):
        if not self.env._net_isolated:
            self.skipTest("当前环境 --unshare-net 不可用（如 WSL 受限），跳过断网断言")
        r = await self.env.run("getent hosts example.com || echo NO_NET", cwd=str(self.workspace), timeout=10)
        self.assertIn("NO_NET", r.output)


@unittest.skipUnless(BwrapExecEnv.available(), "bwrap 未安装，跳过")
class TestBwrapWiring(unittest.IsolatedAsyncioTestCase):
    async def test_run_shell_via_bwrap(self):
        tmp = tempfile.mkdtemp()
        ws = Path(tmp) / "ws"
        ws.mkdir()
        env = BwrapExecEnv(ws)
        reg = ToolRegistry()
        register_builtin_tools(reg, bash_env=env)
        ex = ToolExecutor(reg)
        r = await ex.execute("run_shell", {"command": "echo sandboxed"}, ToolContext(cwd=str(ws)))
        self.assertTrue(r.ok, r.output)
        self.assertIn("sandboxed", r.output)


if __name__ == "__main__":
    unittest.main()
