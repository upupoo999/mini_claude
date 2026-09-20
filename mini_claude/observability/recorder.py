"""JsonlRecorder —— 把事件流追加写入 <run_id>.jsonl。

用法：loop 的 event_sink 指向 recorder 实例即可。
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

from mini_claude.config.paths import DEFAULT as DEFAULT_PATHS, StoragePaths, ensure_dir
from mini_claude.core.events import Event
from mini_claude.core.messages import ToolCall
from mini_claude.core.run import RunStatus
from mini_claude.core.events import RunStarted
from mini_claude.core.todos import TodoItem


def _serialize(v: Any) -> Any:
    if isinstance(v, ToolCall):
        return {"id": v.id, "name": v.name, "arguments": v.arguments}
    if isinstance(v, TodoItem):
        return v.to_dict()
    if isinstance(v, RunStatus):
        return v.value
    if isinstance(v, tuple):
        return [_serialize(x) for x in v]
    if isinstance(v, dict):
        return {k: _serialize(x) for k, x in v.items()}
    return v


def event_to_dict(e: Event) -> dict:
    d: dict[str, Any] = {"type": type(e).__name__, "run_id": e.run_id, "timestamp": e.timestamp}
    for f in dataclasses.fields(e):
        if f.name in ("run_id", "timestamp"):
            continue
        d[f.name] = _serialize(getattr(e, f.name))
    return d


class JsonlRecorder:
    """事件落盘：runs/<日期>/<run_id>.jsonl + runs/index.jsonl（机器可查）。

    路径约定与 session/archiver/stats 一致：统一由 StoragePaths 提供（默认 ~/.mini_claude）。
    每个 RunStarted 追加一行 index（task/cwd/launch_id/file），
    --trace / eval 通过 index 定位文件，不用扫全部轨迹。
    """

    def __init__(
        self,
        runs_dir: str | Path | None = None,
        launch_id: str | None = None,
        paths: StoragePaths | None = None,
    ):
        base = (paths or DEFAULT_PATHS).runs_dir()
        self._dir = ensure_dir(runs_dir or base)
        self._launch_id = launch_id

    @property
    def runs_dir(self) -> Path:
        return self._dir

    @property
    def index_path(self) -> Path:
        return self._dir / "index.jsonl"

    def __call__(self, event: Event) -> None:
        """事件回调（直接传给 AgentLoop 的 event_sink）。"""
        if isinstance(event, RunStarted):
            self._index(event)
        day = time.strftime("%Y-%m-%d", time.localtime(event.timestamp))
        day_dir = self._dir / day
        day_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event_to_dict(event), ensure_ascii=False, default=str)
        with open(day_dir / f"{event.run_id}.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _index(self, event: RunStarted) -> None:
        day = time.strftime("%Y-%m-%d", time.localtime(event.timestamp))
        entry = {
            "run_id": event.run_id,
            "ts": event.timestamp,
            "task": event.task,
            "cwd": event.cwd,
            "launch_id": self._launch_id,
            "file": f"{day}/{event.run_id}.jsonl",
        }
        with open(self.index_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def path_for(self, run_id: str) -> Path:
        """按 run_id 定位轨迹文件（index 取最新一条；回退 glob 取最新日期）。"""
        found: str | None = None
        if self.index_path.is_file():
            for line in self.index_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("run_id") == run_id:
                    found = e["file"]   # 覆盖 → 最后一条 = 最近
        if found:
            return self._dir / found
        hits = sorted(self._dir.glob(f"*/{run_id}.jsonl"))
        if hits:
            return hits[-1]   # 最新日期
        return self._dir / f"{run_id}.jsonl"

    def list_recent(self, limit: int = 10) -> list[dict]:
        """index 最近 N 条（--trace 无 id 时列出供选择）。"""
        rows: list[dict] = []
        if not self.index_path.is_file():
            return rows
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows[-limit:]
