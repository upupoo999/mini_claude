"""execution/bwrap —— L2 硬沙盒：bubblewrap 进程隔离。

安全模型（对齐 Claude Code 原生沙盒）：
    --ro-bind / /            整个根只读
    --bind <workspace> rw    只有工作区可写
    --tmpfs /tmp             临时目录可写（隔离）
    --unshare-pid            独立 PID 命名空间
    --unshare-net            断网（探测可用才加，不可用降级 + 警告）

探测 + 优雅降级：bwrap 缺失或 --unshare-net 被禁（如某些 WSL 环境）
→ 降级：不带 --unshare-net（共享网络），权限层的危险命令正则兜底。
"""
from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
from pathlib import Path

from .base import ExecResult
from .local import DEFAULT_MAX_OUTPUT_CHARS, sanitize_env

logger = logging.getLogger(__name__)


class BwrapExecEnv:
    """bwrap 进程隔离（只读根 + 工作区可写 + 可选断网）。"""

    def __init__(
        self,
        workspace: str | Path,
        allow_network: bool = False,
        bwrap: str = "bwrap",
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self._workspace = str(Path(workspace).resolve())
        self._allow_network = allow_network
        self._bwrap = bwrap
        self._max_output = max_output_chars
        self._env = sanitize_env()
        # 启动时探测一次 --unshare-net 是否可用（成本 ~50ms）
        self._net_isolated = False if allow_network else self._probe_net_isolated()

    @classmethod
    def available(cls, bwrap: str = "bwrap") -> bool:
        return shutil.which(bwrap) is not None

    # ── 探测 ────────────────────────────────────────────────

    def _probe_net_isolated(self) -> bool:
        try:
            r = subprocess.run(
                [self._bwrap, "--ro-bind", "/", "/", "--dev", "/dev",
                 "--proc", "/proc", "--tmpfs", "/tmp", "--unshare-net", "true"],
                capture_output=True, timeout=10,
            )
            return r.returncode == 0
        except (subprocess.SubprocessError, OSError):
            return False

    # ── 构建命令 ────────────────────────────────────────────

    def _args(self) -> list[str]:
        args = [
            self._bwrap,
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--unshare-pid",
            "--bind", self._workspace, self._workspace,
        ]
        if self._net_isolated:
            args.append("--unshare-net")
        return args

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
        if not self._net_isolated and not self._allow_network:
            logger.warning("bwrap network isolation unavailable — sharing host network")

        cmd = self._args() + ["/bin/sh", "-c", command]
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=self._env,
                start_new_session=True,
            )
        except Exception as e:
            return ExecResult(ok=False, output=f"Error: {e}", returncode=-1)

        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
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
