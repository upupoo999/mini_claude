"""write_file —— 写文件（建目录 + 预览）。"""
from __future__ import annotations

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities
from .paths import ensure_within_workspace, resolve


def make_write_tool() -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        path = resolve(args.get("file_path", ""), ctx)
        try:
            ensure_within_workspace(path, ctx)   # 执行层物理边界（bypass 也拦）
        except ValueError as e:
            return ToolResult(ok=False, is_error=True, output=str(e))
        content = args.get("content", "")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            lines = content.split("\n")
            preview = "\n".join(f"{i + 1:4d} | {l}" for i, l in enumerate(lines[:30]))
            trunc = f"\n  ... ({len(lines)} lines total)" if len(lines) > 30 else ""
            return ToolResult(
                ok=True,
                output=f"Successfully wrote to {args['file_path']} ({len(lines)} lines)\n\n{preview}{trunc}",
            )
        except Exception as e:
            return ToolResult(ok=False, is_error=True, output=f"Error writing file: {e}")

    return BuiltinTool(
        name="write_file",
        description="Write content to a file. Creates the file if it doesn't exist, overwrites if it does.",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to write"},
                "content": {"type": "string", "description": "The content to write to the file"},
            },
            "required": ["file_path", "content"],
        },
        capabilities=ToolCapabilities(plan_safe=True),
        _run=_run,
    )
