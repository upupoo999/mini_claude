"""execution —— L1 执行层：LocalExecEnv（超时/进程组 kill/env 白名单/输出上限）。"""
import asyncio
import os
import subprocess
import tempfile
import unittest

from mini_claude.core.protocols import ToolContext
from mini_claude.execution import ExecResult, LocalExecEnv, sanitize_env
from mini_claude.tools.builtin import make_bash_tool, register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.registry import ToolRegistry


class TestLocalExecEnv(unittest.IsolatedAsyncioTestCase):
    async def test_run_ok(self):
        env = LocalExecEnv()
        res = await env.run("echo hello", cwd="/tmp", timeout=5)
        self.assertTrue(res.ok)
        self.assertIn("hello", res.output)
        self.assertEqual(res.returncode, 0)

    async def test_nonzero_rc(self):
        env = LocalExecEnv()
        res = await env.run("exit 3", cwd="/tmp", timeout=5)
        self.assertFalse(res.ok)
        self.assertIn("exit code 3", res.output)

    async def test_timeout_and_process_group_kill(self):
        """超时后整个进程组被杀，不留 sleep 残留。"""
        env = LocalExecEnv()
        res = await env.run("sleep 60", cwd="/tmp", timeout=0.5)
        self.assertTrue(res.timed_out)
        self.assertIn("timed out", res.output)
        await asyncio.sleep(0.5)   # 等 kill 生效
        p = subprocess.run(["pgrep", "-f", "sleep 60"], capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0, "残留的 sleep 60 进程应已被清理")

    async def test_command_does_not_see_secrets(self):
        old = dict(os.environ)
        os.environ["OPENAI_API_KEY"] = "sk-secret-value"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "aws-secret"
        try:
            env = LocalExecEnv()
            res = await env.run("printenv OPENAI_API_KEY; echo rc=$?", cwd="/tmp", timeout=5)
            self.assertNotIn("sk-secret-value", res.output)
            self.assertIn("rc=1", res.output)   # 未设置
        finally:
            os.environ.clear()
            os.environ.update(old)


class TestSanitizeEnv(unittest.TestCase):
    def test_filters_secrets_keeps_safe(self):
        old = dict(os.environ)
        os.environ["OPENAI_API_KEY"] = "sk-xxx"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "aws"
        os.environ["PATH"] = "/usr/bin:/bin"
        os.environ["HOME"] = "/home/test"
        try:
            env = sanitize_env()
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", env)
            self.assertIn("PATH", env)
            self.assertIn("HOME", env)
        finally:
            os.environ.clear()
            os.environ.update(old)


class TestBashToolEnv(unittest.IsolatedAsyncioTestCase):
    class _FakeEnv:
        def __init__(self):
            self.calls = []

        async def run(self, command, cwd, timeout):
            self.calls.append((command, cwd, timeout))
            return ExecResult(ok=True, output="fake")

    async def test_tool_uses_injected_env(self):
        fake = self._FakeEnv()
        tool = make_bash_tool(fake)
        res = await tool.run(
            {"command": "echo hi", "timeout": 1000},
            ToolContext(cwd="/tmp"),
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.output, "fake")
        self.assertEqual(fake.calls, [("echo hi", "/tmp", 1.0)])

    async def test_run_shell_default_env(self):
        reg = ToolRegistry()
        register_builtin_tools(reg)
        ex = ToolExecutor(reg)
        res = await ex.execute("run_shell", {"command": "echo hello"}, ToolContext(cwd="/tmp"))
        self.assertTrue(res.ok)
        self.assertIn("hello", res.output)


if __name__ == "__main__":
    unittest.main()
