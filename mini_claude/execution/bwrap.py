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
import shutil
import subprocess
from pathlib import Path

from .base import ExecResult
from .local import DEFAULT_MAX_OUTPUT_CHARS, run_command, sanitize_env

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

    async def run(
        self,
        command: str,
        cwd: str,
        timeout: float = 30.0,
    ) -> ExecResult:
        if not self._net_isolated and not self._allow_network:
            logger.warning("bwrap network isolation unavailable — sharing host network")

        # 命令包装成 argv（shell=False）：bwrap ... /bin/sh -c "<command>"
        # 超时/取消的进程组回收与输出截断复用 local.run_command（W3-T3）
        return await run_command(
            self._args() + ["/bin/sh", "-c", command],
            shell=False, cwd=cwd, env=self._env,
            timeout=timeout, max_output=self._max_output,
        )
