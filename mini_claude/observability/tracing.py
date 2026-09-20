"""tracing —— 从 JSONL 渲染单任务轨迹报告（失败复盘 / Polyglot 分析用）。

读方契约（W6-T11）：轨迹首行可能是**版本头**（不是事件）。
`read_trajectory()` 是唯一入口 —— 它跳过版本头、给出 `schema_version`，
并在版本**高于**当前 CLI 支持时抛 `TrajectoryVersionError`（明确报错，不猜着解析）。
没有版本头的旧文件按 v1 处理，继续可读。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mini_claude import __version__
from mini_claude.core.events import EVENT_SCHEMA_VERSION, LEGACY_SCHEMA_VERSION, is_header


class TrajectoryVersionError(Exception):
    """轨迹的格式版本高于当前 CLI 支持的版本。"""


@dataclass(frozen=True)
class TrajectoryFile:
    """一个轨迹文件的读取结果。`header` 为 None 表示旧文件（无版本头）。"""
    schema_version: int
    events: list[dict[str, Any]] = field(default_factory=list)
    header: dict[str, Any] | None = None


def read_trajectory(path: str | Path) -> TrajectoryFile:
    """读轨迹文件：跳过版本头 → 校验版本 → 返回事件。

    - 无版本头 → 按 `LEGACY_SCHEMA_VERSION`（旧文件仍可读）
    - 版本 > `EVENT_SCHEMA_VERSION` → `TrajectoryVersionError`（读方别猜）
    """
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    header = records[0] if records and is_header(records[0]) else None
    version = header.get("schema_version") if header else LEGACY_SCHEMA_VERSION
    if isinstance(version, int) and version > EVENT_SCHEMA_VERSION:
        raise TrajectoryVersionError(
            f"轨迹格式版本 v{version} 高于当前 CLI 支持的 v{EVENT_SCHEMA_VERSION}"
            f"（mini-claude {__version__}）—— 请升级 mini-claude 后再读，不要用旧版本猜着解析"
        )
    events = records[1:] if header else records
    return TrajectoryFile(schema_version=version or LEGACY_SCHEMA_VERSION, events=events, header=header)


def format_header(tf: TrajectoryFile) -> str:
    """版本头那行展示文案（`--trace` 用）。"""
    if tf.header is None:
        return f"[traj] schema v{tf.schema_version}（旧轨迹，无版本头）"
    return (
        f"[traj] schema v{tf.schema_version} · mini-claude {tf.header.get('cli_version', '?')}"
        f"（本机支持到 v{EVENT_SCHEMA_VERSION}）"
    )

_ICONS = {"run_shell": "💻", "read_file": "📖", "write_file": "✏️", "edit_file": "🔧",
          "list_files": "📁", "grep_search": "🔍", "todo_write": "☑"}


def _tool_icon(name: str) -> str:
    return _ICONS.get(name, "🔨")


def render_trajectory(events: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for e in events:
        t = e["type"]
        rid = e.get("run_id", "?")
        if t == "RunStarted":
            lines.append(f"[run] {rid} started: {e.get('task', '')}")
        elif t == "ModelCallCompleted":
            tools = e.get("tool_calls", [])
            tokens = e.get("prompt_tokens", 0) + e.get("completion_tokens", 0)
            if tools:
                names = ", ".join(tc["name"] for tc in tools)
                lines.append(f"  [model] → tool_calls: {names} ({tokens} tok)")
            else:
                content = (e.get("content") or "").strip().replace("\n", " ")[:80]
                lines.append(f"  [model] → \"{content}\" ({tokens} tok)")
        elif t == "ToolCallStarted":
            lines.append(f"  [{_tool_icon(e.get('name',''))}] → {e.get('name')}({e.get('args', {})})")
        elif t == "ToolCallCompleted":
            ok = "✅" if e.get("ok") else "❌"
            result = (e.get("result") or "").strip().replace("\n", " ")[:60]
            lines.append(f"  [{ok}] {e.get('name')}: {result}")
        elif t == "TodosUpdated":
            todos = e.get("todos") or []
            done = sum(1 for x in todos if isinstance(x, dict) and x.get("status") == "completed")
            lines.append(f"  [☑] todos: {done}/{len(todos)} completed")
        elif t == "ContextCompressStarted":
            ratio = e.get("ratio")
            at = f" @{ratio:.0%}" if isinstance(ratio, (int, float)) else ""
            lines.append(f"  [⧉] compressing context ({e.get('kind')}{at})")
        elif t == "ContextCompressed":
            summary = " +summary" if e.get("summary_used") else ""
            lines.append(
                f"  [⧉] compacted ({e.get('kind')}): "
                f"-{e.get('removed_tool_rounds', 0)} tool rounds / "
                f"{e.get('removed_messages', 0)} msgs "
                f"(~{e.get('freed_tokens', 0)} tok){summary}"
            )
        elif t == "RunCompleted":
            lines.append(f"[run] {rid} {e.get('status')}" + (f" ({e.get('error')})" if e.get("error") else ""))
    return "\n".join(lines)


def load_events_from_file(path: str | Path) -> list[dict[str, Any]]:
    """只要事件（跳过版本头）。版本太新 → `TrajectoryVersionError`。"""
    return read_trajectory(path).events


def render_trajectory_from_file(path: str | Path) -> str:
    """文件 → 报告：第一行是版本头（读方第一眼要知道这是哪一版）。"""
    tf = read_trajectory(path)
    return format_header(tf) + "\n" + render_trajectory(tf.events)
