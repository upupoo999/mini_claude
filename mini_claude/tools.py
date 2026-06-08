"""Tool definitions and execution — 14 tools with field-driven permissions.
Mirrors Claude Code's tool system with fail-closed defaults."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

from .Tool import ToolContext, ToolDefinition, ToolRegistry, ToolResult
from .builtin_tools.file_read import run_read_file
from .builtin_tools.file_edit import run_write_file, run_edit_file
from .builtin_tools.bash import run_shell_command
from .builtin_tools.grep import run_grep_search
from .builtin_tools.glob import run_list_files
from .builtin_tools.web_fetch import run_web_fetch
from .builtin_tools.web_search import run_web_search

from .hooks.tool_permission.handlers import (
    is_dangerous, is_system_modify, is_sensitive_path, is_outside_workspace, _extract_paths_from_cmd,
)


# ─── Truncate long tool results ─────────────────────────────

MAX_RESULT_CHARS = 50000


def _truncate_result(result: str) -> str:
    if len(result) <= MAX_RESULT_CHARS:
        return result
    keep_each = (MAX_RESULT_CHARS - 60) // 2
    return (
        result[:keep_each]
        + f"\n\n[... truncated {len(result) - keep_each * 2} chars ...]\n\n"
        + result[-keep_each:]
    )


# ─── Execute a tool call ────────────────────────────────────


async def execute_tool(
    registry: ToolRegistry,
    name: str,
    inp: dict,
    read_file_state: dict[str, float] | None = None,
) -> str:
    # read-before-edit + mtime freshness checks
    if name in ("write_file", "edit_file") and read_file_state is not None:
        abs_path = str(Path(inp.get("file_path")).resolve())
        if os.path.exists(abs_path):
            if abs_path not in read_file_state:
                verb = "writing" if name == "write_file" else "editing"
                return f"Error: You must read this file before {verb}. Use read_file first to see its current contents."
            if os.path.getmtime(abs_path) != read_file_state[abs_path]:
                verb = "writing" if name == "write_file" else "editing"
                return f"Warning: {inp['file_path']} was modified externally since your last read. Please read_file again before {verb}."

    tool = registry.get(name)
    if not tool:
        return f"Unknown tool: {name}"

    ctx = ToolContext(cwd=str(Path.cwd()))
    tool_result = tool.run(inp, ctx)
    if inspect.iscoroutine(tool_result):
        tool_result = await tool_result
    result = _truncate_result(tool_result.output)

    # Update read_file_state mtime after successful read/write/edit
    if name == "read_file":
        if read_file_state is not None and tool_result.ok:
            abs_path = str(Path(inp["file_path"]).resolve())
            try:
                read_file_state[abs_path] = os.path.getmtime(abs_path)
            except OSError:
                pass

    if name in ("write_file", "edit_file") and read_file_state is not None and tool_result.ok:
        abs_path = str(Path(inp["file_path"]).resolve())
        try:
            read_file_state[abs_path] = os.path.getmtime(abs_path)
        except OSError:
            pass

    return result


# ─── ToolResult helpers ─────────────────────────────────────


def _result_from_output(output: str, *, error_prefixes: tuple[str, ...]) -> ToolResult:
    is_error = output.startswith(error_prefixes)
    return ToolResult(ok=not is_error, output=output, is_error=is_error)


# ─── Runner wrappers (inp: dict -> str) → (inp, ctx) -> ToolResult ──


def _run_read_file(inp: dict, ctx: ToolContext) -> ToolResult:
    output = run_read_file(inp)
    return _result_from_output(output, error_prefixes=("Error reading file:",))


def _run_write_file(inp: dict, ctx: ToolContext) -> ToolResult:
    output = run_write_file(inp)
    return _result_from_output(output, error_prefixes=("Error writing file:",))


def _run_edit_file(inp: dict, ctx: ToolContext) -> ToolResult:
    output = run_edit_file(inp)
    return _result_from_output(
        output,
        error_prefixes=(
            "Error editing file:",
            "Error: old_string not found",
            "Error: old_string found",
        ),
    )


def _run_list_files(inp: dict, ctx: ToolContext) -> ToolResult:
    output = run_list_files(inp)
    return _result_from_output(output, error_prefixes=("Error listing files:",))


def _run_grep_search(inp: dict, ctx: ToolContext) -> ToolResult:
    output = run_grep_search(inp)
    return _result_from_output(output, error_prefixes=("Error ",))


def _run_web_fetch(inp: dict, ctx: ToolContext) -> ToolResult:
    output = run_web_fetch(inp)
    return _result_from_output(output, error_prefixes=("Error fetching ", "HTTP error:", "Error: "))


def _run_web_search(inp: dict, ctx: ToolContext) -> ToolResult:
    output = run_web_search(inp)
    return _result_from_output(output, error_prefixes=("Error:", "Search failed:", "Search error:"))


def _run_shell(inp: dict, ctx: ToolContext) -> ToolResult:
    output = run_shell_command(inp)
    return _result_from_output(
        output,
        error_prefixes=("Command failed ", "Command timed out ", "Error: "),
    )


def _run_not_implemented(name: str):
    """Stub for tools handled at QueryEngine level (skill, agent, plan mode)."""
    def _run(inp: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(ok=False, is_error=True,
                          output=f"Tool '{name}' is handled at a higher level and cannot be called directly.")
    return _run


# ─── Tool registry factory ──────────────────────────────────


def create_default_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()

    # Shared permission callback for read-only file tools (read_file, list_files, grep_search)
    def _file_read_permissions(inp: dict, mode: str) -> dict:
        """Check sensitive path + workspace boundary for file read operations."""
        # Extract path from input (different tools use different keys)
        path = inp.get("file_path") or inp.get("path") or inp.get("directory") or ""
        if not path:
            return {"action": "allow"}

        # Check 1: sensitive path
        if is_sensitive_path(path):
            if mode == "dontAsk":
                return {"action": "deny", "message": f"Auto-denied (dontAsk): sensitive path {path}"}
            return {"action": "confirm", "message": f"Read sensitive file: {path}"}

        # Check 2: outside workspace
        if is_outside_workspace(path):
            if mode == "dontAsk":
                return {"action": "deny", "message": f"Auto-denied (dontAsk): outside workspace {path}"}
            return {"action": "confirm", "message": f"Read outside workspace: {path}"}

        return {"action": "allow"}

    registry.register(ToolDefinition(
        name="read_file",
        description="Read the contents of a file. Returns the file content with line numbers.",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to read"},
            },
            "required": ["file_path"],
        },
        run=_run_read_file,
        read_only=True,
        concurrency_safe=True,
        plan_safe=True,
        custom_permissions=_file_read_permissions,
    ))

    registry.register(ToolDefinition(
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
        run=_run_write_file,
        plan_safe=True,
    ))

    registry.register(ToolDefinition(
        name="edit_file",
        description="Edit a file by replacing an exact string match with new content. The old_string must match exactly (including whitespace and indentation).",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to edit"},
                "old_string": {"type": "string", "description": "The exact string to find and replace"},
                "new_string": {"type": "string", "description": "The string to replace it with"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
        run=_run_edit_file,
        plan_safe=True,
    ))

    registry.register(ToolDefinition(
        name="list_files",
        description="List files matching a glob pattern. Returns matching file paths.",
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern to match files (e.g., \"**/*.ts\", \"src/**/*\")"},
                "path": {"type": "string", "description": "Base directory to search from. Defaults to current directory."},
            },
            "required": ["pattern"],
        },
        run=_run_list_files,
        read_only=True,
        concurrency_safe=True,
        plan_safe=True,
        custom_permissions=_file_read_permissions,
    ))

    registry.register(ToolDefinition(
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
        run=_run_grep_search,
        read_only=True,
        concurrency_safe=True,
        plan_safe=True,
        custom_permissions=_file_read_permissions,
    ))

    def _run_shell_permissions(inp: dict, mode: str) -> dict:
        """Check run_shell command for danger + sensitive path + workspace boundary."""
        cmd = inp.get("command", "")

        # Check 1: dangerous command patterns (rm, sudo, etc.)
        if is_dangerous(cmd):
            if mode == "dontAsk":
                return {"action": "deny", "message": f"Auto-denied (dontAsk): {cmd}"}
            return {"action": "confirm", "message": cmd}

        # Check 2: system-modifying install commands (pip install, npm i -g, etc.)
        if is_system_modify(cmd):
            if mode == "dontAsk":
                return {"action": "deny", "message": f"Auto-denied (dontAsk): {cmd}"}
            return {"action": "confirm", "message": cmd}

        # Extract potential paths from command
        paths = _extract_paths_from_cmd(cmd)

        # Check 3: sensitive path in any extracted path
        for path in paths:
            if is_sensitive_path(path):
                if mode == "dontAsk":
                    return {"action": "deny", "message": f"Auto-denied (dontAsk): sensitive path {path}"}
                return {"action": "confirm", "message": f"Access sensitive path: {path}"}

        # Check 4: outside workspace in any extracted path
        for path in paths:
            if is_outside_workspace(path):
                if mode == "dontAsk":
                    return {"action": "deny", "message": f"Auto-denied (dontAsk): outside workspace {path}"}
                return {"action": "confirm", "message": f"Access outside workspace: {path}"}

        return {"action": "allow"}

    registry.register(ToolDefinition(
        name="run_shell",
        description="Execute a shell command and return its output. Use this for running tests, installing packages, git operations, etc.",
        input_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to execute"},
                "timeout": {"type": "number", "description": "Timeout in milliseconds (default: 30000)"},
            },
            "required": ["command"],
        },
        run=_run_shell,
        custom_permissions=_run_shell_permissions,
    ))

    registry.register(ToolDefinition(
        name="web_fetch",
        description="Fetch a URL and return its content as text. For HTML pages, tags are stripped to return readable text. For JSON/text responses, content is returned directly.",
        input_schema={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The URL to fetch"},
                "max_length": {"type": "number", "description": "Maximum content length in characters (default 50000)"},
            },
            "required": ["url"],
        },
        run=_run_web_fetch,
        read_only=True,
        concurrency_safe=True,
        plan_safe=True,
    ))

    registry.register(ToolDefinition(
        name="web_search",
        description="Search the web using DuckDuckGo. Returns titles, URLs, and snippets. No API key required.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "num_results": {"type": "number", "description": "Number of results (1-10, default 5)"},
            },
            "required": ["query"],
        },
        run=_run_web_search,
        read_only=True,
        concurrency_safe=True,
        plan_safe=True,
    ))

    registry.register(ToolDefinition(
        name="skill",
        description="Invoke a registered skill by name. Skills are prompt templates loaded from .mini-claude/skills/. Returns the skill's resolved prompt to follow.",
        input_schema={
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "The name of the skill to invoke"},
                "args": {"type": "string", "description": "Optional arguments to pass to the skill"},
            },
            "required": ["skill_name"],
        },
        run=_run_not_implemented("skill"),
    ))

    registry.register(ToolDefinition(
        name="enter_plan_mode",
        description="Enter plan mode to switch to a read-only planning phase. In plan mode, you can only read files and write to the plan file.",
        input_schema={"type": "object", "properties": {}},
        run=_run_not_implemented("enter_plan_mode"),
        plan_safe=True,
        deferred=True,
    ))

    registry.register(ToolDefinition(
        name="exit_plan_mode",
        description="Exit plan mode after you have finished writing your plan to the plan file.",
        input_schema={"type": "object", "properties": {}},
        run=_run_not_implemented("exit_plan_mode"),
        read_only=True,
        plan_safe=True,
        deferred=True,
    ))

    registry.register(ToolDefinition(
        name="tool_search",
        description="Search for available tools by name or keyword. Returns full schema definitions for matching deferred tools so you can use them.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Tool name or search keywords"},
            },
            "required": ["query"],
        },
        run=lambda inp, ctx: ToolResult(
            ok=True,
            output=(lambda r: json.dumps(r, indent=2) if r else "No matching deferred tools found.")(
                registry.search_deferred(inp.get("query", ""))
            ),
        ),
        read_only=True,
        plan_safe=True,
    ))

    return registry


# ─── Active/schema helpers ──────────────────────────────────


def get_deferred_tool_names(registry: ToolRegistry | None = None) -> list[str]:
    """Return names of deferred tools not yet activated."""
    if registry is None:
        registry = create_default_tool_registry()
    return registry.list_deferred()
