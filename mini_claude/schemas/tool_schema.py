"""Tool-related data schemas."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

@dataclass(slots=True)
class ToolResult:
    ok: bool
    output: str
    is_error: bool=False

@dataclass(slots=True)
class ToolContext:
    cwd: str
    permissions: Any | None = None
    runtime: dict | None = None
