"""read_file —— 读文件 + 行号，支持 offset/limit 分段读取（对齐官方 Read）。

- offset：1-based 起始行号（默认 1）
- limit：最多返回多少行（默认全文件）
- 部分读取时输出头部 "Lines X-Y of Z"，方便模型定位；
  行号始终保留，便于后续 edit_file 精确编辑。
"""
from __future__ import annotations

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities
from .paths import resolve


def make_read_tool() -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        path = resolve(args.get("file_path", ""), ctx)
        try:
            offset = int(args.get("offset") or 1)
            limit = args.get("limit")
            if offset < 1:
                return ToolResult(
                    ok=False, is_error=True,
                    output=f"Error: offset must be >= 1, got {offset}",
                )

            lines = path.read_text().splitlines()
            total = len(lines)
            if total == 0:
                return ToolResult(ok=True, output="(empty file)")
            if offset > total:
                return ToolResult(
                    ok=False, is_error=True,
                    output=f"Error: offset {offset} is beyond the end of file "
                           f"({total} lines total)",
                )

            end = total
            if limit is not None:
                end = min(total, offset - 1 + int(limit))

            sel = lines[offset - 1:end]
            numbered = "\n".join(
                f"{i + 1:4d} | {line}" for i, line in enumerate(sel, start=offset)
            )

            if offset == 1 and end == total:
                return ToolResult(ok=True, output=numbered)
            return ToolResult(ok=True, output=f"Lines {offset}-{end} of {total}\n{numbered}")
        except Exception as e:
            return ToolResult(ok=False, is_error=True, output=f"Error reading file: {e}")

    return BuiltinTool(
        name="read_file",
        description=(
            "Read the contents of a file, returning lines with line numbers. "
            "Use offset (1-based starting line) and limit (max lines) to read "
            "only part of a large file."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to read"},
                "offset": {
                    "type": "integer",
                    "description": "1-based line number to start reading from (default: 1)",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of lines to return (default: entire file)",
                },
            },
            "required": ["file_path"],
        },
        capabilities=ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
        _run=_run,
    )
