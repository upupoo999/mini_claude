"""execution/local —— LocalExecEnv：本机直接执行 + 软约束。

对齐 Codex get_default_environment 思路做「环境白名单」：
- 命令只看到安全变量（PATH/HOME/LC_*...），API key / token / secret 不透传
  （防止 run_shell 里跑 env / git 时把密钥泄露进上下文）
- start_new_session=True + 超时后 killpg：杀掉整个进程组，防止子进程残留
- 输出上限：防命令吐超大输出撑爆内存
"""
from __future__ import annotations

import os
import signal
import subprocess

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


class LocalExecEnv:
    """本机直接执行（L1 软沙盒）。"""

    def __init__(
        self,
        env: dict[str, str] | None = None,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self._env = sanitize_env(env)
        self._max_output = max_output_chars

    def _cap(self, text: str) -> str:
        if len(text) <= self._max_output:
            return text
        return text[: self._max_output] + f"\n[... truncated at {self._max_output} chars]"

    async def run(
        self,
        command: str,
        cwd: str,
        timeout: float = 30.0,
    ) -> ExecResult:
        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=self._env,
                start_new_session=True,   # 子进程成为新会话首进程 → 可整组 kill
            )
        except Exception as e:
            return ExecResult(ok=False, output=f"Error: {e}", returncode=-1)

        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # 杀掉整个进程组（start_new_session 后 pgid == 直接子进程 pid）
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            proc.wait()
            for f in (proc.stdout, proc.stderr):
                if f is not None:
                    try:
                        f.close()
                    except Exception:
                        pass
            return ExecResult(
                ok=False,
                output=f"Command timed out after {int(timeout * 1000)}ms",
                returncode=-1,
                timed_out=True,
            )
        out = out or ""
        err = err or ""
        if proc.returncode != 0:
            msg = f"Command failed (exit code {proc.returncode})"
            if out:
                msg += f"\nStdout: {self._cap(out)}"
            if err:
                msg += f"\nStderr: {self._cap(err)}"
            return ExecResult(ok=False, output=msg, returncode=proc.returncode)

        output = out or "(no output)"
        return ExecResult(ok=True, output=self._cap(output), returncode=0)
