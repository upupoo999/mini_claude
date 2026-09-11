"""W3-T3：execution 层真异步 + 取消路径也要回收进程组。

背景（W3 复查新发现）：
1. `LocalExecEnv.run()` 是 `async def`，但内部调用**同步阻塞**的 `proc.communicate()` ——
   shell 一跑，事件循环整个被卡住：流式渲染、受控并行、ESC 中断全部失效。
2. 只有 `TimeoutExpired` 分支 `killpg`；协程被取消（ESC / 未来的运行级超时）时
   `CancelledError` 直接穿透，**子进程继续在后台跑**。

本文件用真实子进程验证这两条：
- 命令执行期间事件循环仍在转（并发 ticker 能推进）
- 取消后进程组消失（不让命令"跑完"）
"""
from __future__ import annotations

import asyncio
import contextlib
import subprocess
import tempfile
import unittest
from pathlib import Path

from mini_claude.execution import BwrapExecEnv, LocalExecEnv


def _alive(pattern: str) -> bool:
    """环境里是否还有匹配的进程（pgrep 退出码 0 = 有）。"""
    p = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return p.returncode == 0


class _CancelCase(unittest.IsolatedAsyncioTestCase):
    async def _cancel_and_await(self, task: asyncio.Task):
        """取消任务并等待它真正结束（返回 CancelledError 供断言）。"""
        await asyncio.sleep(0.3)      # 等命令真的起来
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task


class TestLocalExecAsync(_CancelCase):
    async def test_event_loop_keeps_running_during_command(self):
        """核心回归：命令执行期间事件循环不能被阻塞。"""
        env = LocalExecEnv()
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.02)

        t = asyncio.create_task(ticker())
        try:
            res = await env.run("sleep 0.4", cwd="/tmp", timeout=5)
        finally:
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await t

        self.assertTrue(res.ok, res.output)
        # 0.4s / 0.02s ≈ 20 次；阻塞实现下只会有 0~1 次
        self.assertGreaterEqual(ticks, 5)

    async def test_cancellation_kills_process_group(self):
        """取消（ESC 路径）必须回收进程组 —— 修复前子进程会在后台继续跑。"""
        env = LocalExecEnv()
        task = asyncio.create_task(env.run("sleep 61", cwd="/tmp", timeout=30))
        await self._cancel_and_await(task)

        await asyncio.sleep(0.3)
        self.assertFalse(_alive("sleep 61"), "被取消的命令仍在后台运行")

    async def test_cancelled_command_never_completes(self):
        """更硬的判据：命令的后续动作永远不发生（不是"被杀"而是"没跑完"）。"""
        tmp = Path(tempfile.mkdtemp())
        env = LocalExecEnv()
        task = asyncio.create_task(
            env.run("sleep 1 && touch late.txt", cwd=str(tmp), timeout=30)
        )
        await self._cancel_and_await(task)

        await asyncio.sleep(1.2)      # 若没被杀，1s 后 late.txt 就该出现
        self.assertFalse((tmp / "late.txt").exists())

    async def test_timeout_still_works_after_refactor(self):
        env = LocalExecEnv()
        res = await env.run("sleep 62", cwd="/tmp", timeout=0.4)
        self.assertFalse(res.ok)
        self.assertTrue(res.timed_out)
        self.assertIn("timed out", res.output)
        await asyncio.sleep(0.3)
        self.assertFalse(_alive("sleep 62"))

    async def test_result_shape_unchanged(self):
        env = LocalExecEnv()
        ok = await env.run("echo hello", cwd="/tmp", timeout=5)
        self.assertEqual((ok.ok, ok.returncode, ok.timed_out), (True, 0, False))
        self.assertIn("hello", ok.output)

        bad = await env.run("echo oops >&2; exit 3", cwd="/tmp", timeout=5)
        self.assertEqual((bad.ok, bad.returncode), (False, 3))
        self.assertIn("exit code 3", bad.output)
        self.assertIn("oops", bad.output)

        empty = await env.run("true", cwd="/tmp", timeout=5)
        self.assertEqual(empty.output, "(no output)")

    async def test_output_cap_still_applies(self):
        env = LocalExecEnv(max_output_chars=50)
        res = await env.run("seq 1 200", cwd="/tmp", timeout=5)
        self.assertTrue(res.ok)
        self.assertIn("truncated at 50 chars", res.output)

    async def test_large_output_is_read_fully(self):
        """异步读管道不能只读第一块（StreamReader 默认 64KB 限制）。"""
        env = LocalExecEnv()
        res = await env.run("seq 1 20000", cwd="/tmp", timeout=10)
        self.assertTrue(res.ok)
        self.assertIn("20000", res.output)

    async def test_secret_env_still_filtered(self):
        env = LocalExecEnv(env={"MY_TOKEN": "should-not-leak", "MY_PLAIN": "ok"})
        res = await env.run("printenv MY_TOKEN; printenv MY_PLAIN", cwd="/tmp", timeout=5)
        self.assertNotIn("should-not-leak", res.output)
        self.assertIn("ok", res.output)


@unittest.skipUnless(BwrapExecEnv.available(), "bwrap 未安装，跳过")
class TestBwrapExecAsync(_CancelCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.workspace = Path(self.tmp) / "ws"
        self.workspace.mkdir()
        self.env = BwrapExecEnv(self.workspace)

    async def test_cancellation_kills_process_group(self):
        task = asyncio.create_task(
            self.env.run("sleep 63", cwd=str(self.workspace), timeout=30)
        )
        await self._cancel_and_await(task)

        await asyncio.sleep(0.3)
        self.assertFalse(_alive("sleep 63"), "bwrap 内被取消的命令仍在后台运行")

    async def test_event_loop_keeps_running_during_command(self):
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.02)

        t = asyncio.create_task(ticker())
        try:
            res = await self.env.run("sleep 0.4", cwd=str(self.workspace), timeout=10)
        finally:
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await t

        self.assertTrue(res.ok, res.output)
        self.assertGreaterEqual(ticks, 5)


if __name__ == "__main__":
    unittest.main()
