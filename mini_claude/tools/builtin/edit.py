"""edit_file —— 精确字符串替换 + 引号归一化 + diff。"""
from __future__ import annotations

import re

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities
from .paths import ensure_within_workspace, resolve


def _normalize_quotes(s: str) -> str:
    s = re.sub("[\u2018\u2019\u2032]", "'", s)
    s = re.sub('[\u201c\u201d\u2033]', '"', s)
    return s


def _find_actual_string(file_content: str, search_string: str) -> str | None:
    if search_string in file_content:
        return search_string
    norm_search = _normalize_quotes(search_string)
    norm_file = _normalize_quotes(file_content)
    idx = norm_file.find(norm_search)
    if idx != -1:
        return file_content[idx:idx + len(search_string)]
    return None


def _generate_diff(old_content: str, old_string: str, new_string: str) -> str:
    before_change = old_content.split(old_string)[0]
    line_num = before_change.count("\n") + 1
    old_lines = old_string.split("\n")
    new_lines = new_string.split("\n")
    parts = [f"@@ -{line_num},{len(old_lines)} +{line_num},{len(new_lines)} @@"]
    for l in old_lines:
        parts.append(f"- {l}")
    for l in new_lines:
        parts.append(f"+ {l}")
    return "\n".join(parts)


def make_edit_tool() -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        path = resolve(args.get("file_path", ""), ctx)
        try:
            ensure_within_workspace(path, ctx)   # 执行层物理边界（bypass 也拦）
        except ValueError as e:
            return ToolResult(ok=False, is_error=True, output=str(e))
        old_string = args.get("old_string", "")
        new_string = args.get("new_string", "")
        try:
            content = path.read_text()
            actual = _find_actual_string(content, old_string)
            if not actual:
                return ToolResult(
                    ok=False, is_error=True,
                    output=f"Error: old_string not found in {args['file_path']}",
                )
            count = content.count(actual)
            if count > 1:
                return ToolResult(
                    ok=False, is_error=True,
                    output=f"Error: old_string found {count} times in {args['file_path']}. Must be unique.",
                )
            new_content = content.replace(actual, new_string, 1)
            path.write_text(new_content)
            diff = _generate_diff(content, actual, new_string)
            quote_note = " (matched via quote normalization)" if actual != old_string else ""
            return ToolResult(
                ok=True,
                output=f"Successfully edited {args['file_path']}{quote_note}\n\n{diff}",
            )
        except Exception as e:
            return ToolResult(ok=False, is_error=True, output=f"Error editing file: {e}")

    return BuiltinTool(
        name="edit_file",
        description=(
            "Edit a file by replacing an exact string match with new content. "
            "The old_string must match exactly (including whitespace and indentation)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to edit"},
                "old_string": {"type": "string", "description": "The exact string to find and replace"},
                "new_string": {"type": "string", "description": "The string to replace it with"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
        capabilities=ToolCapabilities(plan_safe=True),
        _run=_run,
    )
