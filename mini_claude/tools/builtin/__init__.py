"""内置工具集：read / write / edit / bash / grep / glob。

每个工具是一个工厂函数 make_xxx_tool() → BuiltinTool 实例（拍板方案 B）。
"""
from __future__ import annotations

from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.registry import ToolRegistry

from .bash import make_bash_tool
from .edit import make_edit_tool
from .glob import make_glob_tool
from .grep import make_grep_tool
from .memory import make_write_memory_tool
from .read import make_read_tool
from .write import make_write_tool


def create_builtin_tools(bash_env=None) -> list[BuiltinTool]:
    """创建全部内置工具。bash_env 可注入执行后端（默认 LocalExecEnv，L2 换 bwrap）。"""
    return [
        make_read_tool(),
        make_write_tool(),
        make_edit_tool(),
        make_bash_tool(bash_env),
        make_grep_tool(),
        make_glob_tool(),
        make_write_memory_tool(),
    ]


def register_builtin_tools(registry: ToolRegistry, bash_env=None) -> None:
    """把内置工具注册进 registry。"""
    for tool in create_builtin_tools(bash_env):
        registry.register(tool)


__all__ = [
    "create_builtin_tools",
    "register_builtin_tools",
    "make_read_tool", "make_write_tool", "make_edit_tool",
    "make_bash_tool", "make_grep_tool", "make_glob_tool",
    "make_write_memory_tool",
]
