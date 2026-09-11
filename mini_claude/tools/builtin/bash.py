"""run_shell —— 执行 shell 命令（⭐ 通过 ExecutionEnv 执行）。

L1 分层后，工具不再直接碰 subprocess：
- 默认 LocalExecEnv（本机 + 软约束：超时/进程组 kill/env 白名单/输出上限）
- L2 可注入 BwrapExecEnv（bwrap 进程隔离），工具代码零改动
"""
from __future__ import annotations

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.execution import ExecutionEnv, LocalExecEnv
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities


def make_bash_tool(env: ExecutionEnv | None = None) -> BuiltinTool:
    env = env or LocalExecEnv()

    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        cmd = args.get("command", "")
        timeout_ms = int(args.get("timeout", 30000))
        result = await env.run(cmd, ctx.cwd, timeout_ms / 1000)
        return ToolResult(ok=result.ok, output=result.output, is_error=not result.ok)

    return BuiltinTool(
        name="run_shell",
        description=(
            "Execute a shell command and return its output. "
            "Use this for running tests, installing packages, git operations, etc."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to execute"},
                "timeout": {"type": "number", "description": "Timeout in milliseconds (default: 30000)"},
            },
            "required": ["command"],
        },
        # 外层兜底 60s：工具内 args.timeout（默认 30s）先触发，给出更精确的消息；
        # 这一层防的是"内层失效/被绕过"，以及统一 executor 的超时语义（W3-T4）。
        capabilities=ToolCapabilities(timeout_s=60.0),
        _run=_run,
    )
