"""execution/local —— LocalExecEnv：本机直接执行 + 软约束。

对齐 Codex get_default_environment 思路做「环境白名单」：
- 命令只看到安全变量（PATH/HOME/LC_*...），API key / token / secret 不透传
  （防止 run_shell 里跑 env / git 时把密钥泄露进上下文）
- 真异步子进程 + start_new_session=True：超时**与取消**都 killpg 整个进程组
- 输出上限：防命令吐超大输出撑爆内存

注意（W3-T3）：必须用 `asyncio.create_subprocess_*`，不能用 `subprocess.Popen` +
阻塞的 `communicate()` —— 后者会把事件循环整个卡住，导致 shell 执行期间
流式渲染、受控并行、ESC 中断全部失效；且取消路径不会回收子进程。
"""
from __future__ import annotations

import asyncio
import os
import signal

from .base import ExecResult

DEFAULT_MAX_OUTPUT_CHARS = 200_000

# 命令可见的安全环境变量白名单（其余不透传）
SAFE_ENV_KEYS = frozenset({
    "PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "LANGUAGE",
    "TERM", "SHELL", "USER", "LOGNAME", "PWD", "TMPDIR", "TZ",
    "VIRTUAL_ENV",
})

# 名字含这些的变量一律不传给命令
_SECRET_SUBSTRINGS = (
    "KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD",
    "AUTH", "CREDENTIAL", "PRIVATE",
)


def _is_secret(name: str) -> bool:
    up = name.upper()
    return any(p in up for p in _SECRET_SUBSTRINGS)


def sanitize_env(
    extra: dict[str, str] | None = None,
    safe_keys: frozenset[str] = SAFE_ENV_KEYS,
) -> dict[str, str]:
    """构造命令环境：白名单 + 排除密钥变量 + 合并显式 extra。"""
    env = {k: v for k, v in os.environ.items() if k in safe_keys and not _is_secret(k)}
    if extra:
        env.update({k: v for k, v in extra.items() if not _is_secret(k)})
    return env


def cap_text(text: str, limit: int = DEFAULT_MAX_OUTPUT_CHARS) -> str:
    """输出上限：超出即截断并标注（LocalExecEnv / BwrapExecEnv 共用）。"""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... truncated at {limit} chars]"


async def _terminate(proc: asyncio.subprocess.Process) -> None:
    """杀掉整个进程组并回收（幂等）。

    `start_new_session=True` 让子进程成为新会话/进程组首领，因此 pgid == pid，
    一条 killpg 就能带走它派生的所有子孙进程（不然只杀 sh，后台命令会变孤儿）。
    超时与取消两条路径共用本函数。
    """
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:                      # 非 POSIX 兜底（无进程组概念）
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        # shield：即使当前任务正在被取消，也要把 wait 走完，避免留僵尸
        await asyncio.shield(proc.wait())
    except BaseException:          # noqa: BLE001 —— 清理阶段不允许再抛
        pass


async def run_command(
    command: str | list[str],
    *,
    shell: bool,
    cwd: str,
    env: dict[str, str],
    timeout: float,
    max_output: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> ExecResult:
    """异步执行一条命令并归一化结果。LocalExecEnv / BwrapExecEnv 共用。

    - `shell=True`：command 是 shell 字符串（本机执行）
    - `shell=False`：command 是完整 argv（bwrap 已把命令包装成 argv）
    - 超时 → `timed_out=True` 的结果（不抛异常）
    - 取消 → 回收进程组后**原样抛出** `CancelledError`（由上层决定如何中止）
    """
    try:
        if shell:
            proc = await asyncio.create_subprocess_shell(
                command, cwd=cwd, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=env, start_new_session=True,
            )
        else:
            proc = await asyncio.create_subprocess_exec(
                *command, cwd=cwd, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=env, start_new_session=True,
            )
    except Exception as e:  # noqa: BLE001 —— 起进程失败也要是可读结果
        return ExecResult(ok=False, output=f"Error: {e}", returncode=-1)

    try:
        raw_out, raw_err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except (asyncio.TimeoutError, TimeoutError):
        await _terminate(proc)
        return ExecResult(
            ok=False,
            output=f"Command timed out after {int(timeout * 1000)}ms",
            returncode=-1,
            timed_out=True,
        )
    except asyncio.CancelledError:
        await _terminate(proc)
        raise

    # 不用 text=True：asyncio 子进程走字节管道，text 模式对 transport 无效
    out = (raw_out or b"").decode("utf-8", errors="replace")
    err = (raw_err or b"").decode("utf-8", errors="replace")

    if proc.returncode != 0:
        msg = f"Command failed (exit code {proc.returncode})"
        if out:
            msg += f"\nStdout: {cap_text(out, max_output)}"
        if err:
            msg += f"\nStderr: {cap_text(err, max_output)}"
        return ExecResult(ok=False, output=msg, returncode=proc.returncode or -1)

    return ExecResult(ok=True, output=cap_text(out or "(no output)", max_output), returncode=0)


class LocalExecEnv:
    """本机直接执行（L1 软沙盒）。"""

    def __init__(
        self,
        env: dict[str, str] | None = None,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self._env = sanitize_env(env)
        self._max_output = max_output_chars

    async def run(
        self,
        command: str,
        cwd: str,
        timeout: float = 30.0,
    ) -> ExecResult:
        return await run_command(
            command, shell=True, cwd=cwd, env=self._env,
            timeout=timeout, max_output=self._max_output,
        )
