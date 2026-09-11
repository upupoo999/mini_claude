"""内置工具集：read / write / edit / bash / grep / glob。

每个工具是一个工厂函数 make_xxx_tool() → BuiltinTool 实例（拍板方案 B）。
"""
from __future__ import annotations

import logging

from mini_claude.core.protocols import MemoryWriter
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.registry import ToolRegistry

from .bash import make_bash_tool
from .edit import make_edit_tool
from .glob import make_glob_tool
from .grep import make_grep_tool
from .memory import make_write_memory_tool
from .read import make_read_tool
from .write import make_write_tool

logger = logging.getLogger(__name__)


def create_builtin_tools(
    bash_env=None,
    memory_writer: MemoryWriter | None = None,
) -> list[BuiltinTool]:
    """创建内置工具。

    - `bash_env`：执行后端（默认 LocalExecEnv，L2 换 bwrap）
    - `memory_writer`：长期记忆写入回调（bootstrap 传 `context.memory.append_memory`）。
      为 None 时**不注册** `write_memory` —— 与其给模型一个必定失败的工具，
      不如让它不存在（工具集 = 注册表，与启用清单语义一致）。
    """
    tools = [
        make_read_tool(),
        make_write_tool(),
        make_edit_tool(),
        make_bash_tool(bash_env),
        make_grep_tool(),
        make_glob_tool(),
    ]
    if memory_writer is None:
        logger.debug("write_memory not registered: no MemoryWriter injected")
    else:
        tools.append(make_write_memory_tool(memory_writer))
    return tools


def register_builtin_tools(
    registry: ToolRegistry,
    bash_env=None,
    memory_writer: MemoryWriter | None = None,
) -> None:
    """把内置工具注册进 registry。"""
    for tool in create_builtin_tools(bash_env, memory_writer=memory_writer):
        registry.register(tool)


__all__ = [
    "create_builtin_tools",
    "register_builtin_tools",
    "make_read_tool", "make_write_tool", "make_edit_tool",
    "make_bash_tool", "make_grep_tool", "make_glob_tool",
    "make_write_memory_tool",
]
