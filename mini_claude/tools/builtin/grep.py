"""grep_search —— 正则搜索（系统 grep 优先，Python 兜底）。"""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities
from .paths import resolve

IS_WIN = sys.platform == "win32"


def _grep_python(pattern: str, directory: Path, include: str | None) -> str:
    regex = re.compile(pattern)
    matches: list[str] = []

    def walk(d: Path) -> None:
        if len(matches) >= 200:
            return
        try:
            entries = list(d.iterdir())
        except Exception:
            return
        for name in entries:
            if name.name.startswith(".") or name.name == "node_modules":
                continue
            if name.is_dir():
                walk(name)
                continue
            if include and not fnmatch.fnmatch(name.name, include):
                continue
            try:
                text = name.read_text(errors="replace")
                for i, line in enumerate(text.split("\n")):
                    if regex.search(line):
                        matches.append(f"{name}:{i + 1}:{line}")
                        if len(matches) >= 200:
                            return
            except Exception:
                pass

    walk(directory)
    if not matches:
        return "No matches found."
    output = "\n".join(matches[:100])
    if len(matches) > 100:
        output += f"\n... and {len(matches) - 100} more matches"
    return output


def make_grep_tool() -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        pattern = args.get("pattern", "")
        path = args.get("path") or "."
        include = args.get("include")
        base = resolve(path, ctx) if path != "." else Path(ctx.cwd)

        if not IS_WIN:
            try:
                grep_args = ["grep", "--line-number", "--color=never", "-r", "-E"]
                if include:
                    grep_args.append(f"--include={include}")
                grep_args.extend(["--", pattern, str(base)])
                result = subprocess.run(grep_args, capture_output=True, text=True, timeout=10)
                if result.returncode == 1:
                    return ToolResult(ok=True, output="No matches found.")
                if result.returncode == 0:
                    lines = [l for l in result.stdout.split("\n") if l]
                    output = "\n".join(lines[:100])
                    if len(lines) > 100:
                        output += f"\n... and {len(lines) - 100} more matches"
                    return ToolResult(ok=True, output=output)
            except Exception:
                pass  # 走 Python 兜底

        try:
            output = _grep_python(pattern, base, include)
            return ToolResult(ok=True, output=output)
        except Exception as e:
            return ToolResult(ok=False, is_error=True, output=f"Error: {e}")

    return BuiltinTool(
        name="grep_search",
        description="Search for a pattern in files. Returns matching lines with file paths and line numbers.",
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "The regex pattern to search for"},
                "path": {"type": "string", "description": "Directory or file to search in. Defaults to current directory."},
                "include": {"type": "string", "description": "File glob pattern to include (e.g., \"*.ts\", \"*.py\")"},
            },
            "required": ["pattern"],
        },
        capabilities=ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
        _run=_run,
    )
