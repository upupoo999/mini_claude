"""list_files —— glob 文件列表（过滤 node_modules/.git，上限 200）。"""
from __future__ import annotations

import os
from pathlib import Path

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities
from .paths import resolve


def make_glob_tool() -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        pattern = args.get("pattern", "")
        path = args.get("path") or "."
        base = resolve(path, ctx)
        try:
            files = []
            for p in base.glob(pattern):
                if p.is_file():
                    rel = str(p.relative_to(base))
                    if "node_modules" in rel or ".git" in rel.split(os.sep):
                        continue
                    files.append(rel)
                    if len(files) >= 200:
                        break
            if not files:
                return ToolResult(ok=True, output="No files found matching the pattern.")
            result = "\n".join(files[:200])
            if len(files) > 200:
                result += f"\n... and {len(files) - 200} more"
            return ToolResult(ok=True, output=result)
        except Exception as e:
            return ToolResult(ok=False, is_error=True, output=f"Error listing files: {e}")

    return BuiltinTool(
        name="list_files",
        description='List files matching a glob pattern. Returns matching file paths.',
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": 'Glob pattern to match files (e.g., "**/*.ts", "src/**/*")'},
                "path": {"type": "string", "description": "Base directory to search from. Defaults to current directory."},
            },
            "required": ["pattern"],
        },
        capabilities=ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
        _run=_run,
    )
