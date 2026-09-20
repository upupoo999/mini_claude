"""tracing —— 从 JSONL 渲染单任务轨迹报告（失败复盘 / Polyglot 分析用）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
    events: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def render_trajectory_from_file(path: str | Path) -> str:
    return render_trajectory(load_events_from_file(path))
