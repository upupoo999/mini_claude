"""session/store —— JSON 持久化（迁移自旧 services/session/store.py）。

按项目 cwd 的 hash 隔离目录，原子写入（tmp + rename）。

消息 ↔ dict 的序列化在 `core/serialization.py`（W4-T2 搬移），这里只 re-export，
保证既有 import 路径不破（`context` 已改为直接依赖 core）。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mini_claude.config.paths import (
    DEFAULT as DEFAULT_PATHS,
    StoragePaths,
    ensure_dir,
    safe_storage_id,
)
from mini_claude.core.messages import Message, UserMessage
from mini_claude.core.todos import is_todo_reminder, user_turns
from mini_claude.core.serialization import message_from_dict, message_to_dict

#: 会话文件格式版本。缺该字段的旧文件按 v1 处理（向后兼容）。
SESSION_SCHEMA_VERSION = 1

LoadStatus = Literal["ok", "corrupt", "unsupported_version"]


@dataclass(frozen=True)
class SessionData:
    """会话文件的读取结果。

    `status` 让调用方区分「不存在」（返回 None）/「损坏」/「版本不兼容」，
    而不是像旧实现那样一律当作 None → 用户只看到"加载失败"，无从判断原因。
    """
    meta: dict[str, Any] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)
    status: LoadStatus = "ok"

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _project_dir(cwd: str, paths: StoragePaths | None = None) -> Path:
    """会话存储目录。路径由 StoragePaths 统一推导（测试用 StoragePaths(root=tmp) 注入）。"""
    return ensure_dir((paths or DEFAULT_PATHS).sessions_dir(cwd))


# 消息 <-> dict 的实现在 core/serialization.py；此处 re-export 供既有调用方使用。
__all__ = [
    "SESSION_SCHEMA_VERSION",
    "SessionData",
    "message_to_dict",
    "message_from_dict",
    "save_session",
    "list_sessions",
    "load_session",
    "load_session_data",
]


# ─── 持久化 ─────────────────────────────────────────────────

def save_session(
    session_id: str,
    messages: list[Message],
    *,
    cwd: str,
    metadata: dict[str, Any] | None = None,
    paths: StoragePaths | None = None,
) -> Path:
    """保存会话。自动补元数据（created_at 保留、updated_at 刷新、首条用户消息、消息数）。

    metadata 给 /resume 列表用——展示时不加载全部消息，只读元数据。
    """
    d = _project_dir(cwd, paths)
    # 会话 id 会被拼进文件名 → 清洗，防目录穿越（与归档目录同一套规则）
    name = safe_storage_id(session_id)
    path = d / f"{name}.json"
    tmp = d / f".{name}.tmp"

    old_meta: dict[str, Any] = {}
    if path.exists():
        try:
            old_meta = json.loads(path.read_text()).get("metadata", {})
        except Exception:
            pass

    meta = dict(metadata or {})
    meta.setdefault("created_at", old_meta.get("created_at") or time.time())
    meta["updated_at"] = time.time()
    meta["n_messages"] = len(messages)
    # 轮数与首条消息都**不算内部提醒**（nag 注入的 user 消息）：
    # `/resume` 列表上的"N 轮 / 首句"要跟用户记得的对话一致。
    meta["n_turns"] = user_turns(messages)
    for m in messages:
        if isinstance(m, UserMessage) and m.content and not is_todo_reminder(m):
            meta["first_user"] = m.content.strip().splitlines()[0][:60]
            break

    data = {
        "version": SESSION_SCHEMA_VERSION,
        "metadata": meta,
        "messages": [message_to_dict(m) for m in messages],
    }
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    os.replace(tmp, path)
    return path


def list_sessions(cwd: str, paths: StoragePaths | None = None) -> list[dict[str, Any]]:
    """列出项目下所有会话，按上次打开时间倒排（/resume 用）。

    只读元数据，不加载消息。
    """
    d = _project_dir(cwd, paths)
    out: list[dict[str, Any]] = []
    for path in d.glob("*.json"):
        try:
            data = json.loads(path.read_text())
            meta = data.get("metadata", {})
            out.append({
                "id": path.stem,
                "created_at": meta.get("created_at"),
                "updated_at": meta.get("updated_at") or path.stat().st_mtime,
                "first_user": meta.get("first_user", ""),
                "n_messages": meta.get("n_messages", 0),
                "n_turns": meta.get("n_turns", 0),
            })
        except Exception:
            continue
    out.sort(key=lambda e: e["updated_at"] or 0, reverse=True)
    return out


def load_session(
    session_id: str, cwd: str, paths: StoragePaths | None = None
) -> list[Message] | None:
    """兼容入口：只返回消息（失败一律 None）。需要区分原因时用 `load_session_data`。"""
    data = load_session_data(session_id, cwd, paths)
    if data is None or not data.ok:
        return None
    return data.messages


def load_session_data(
    session_id: str, cwd: str, paths: StoragePaths | None = None
) -> SessionData | None:
    """读取会话：返回 `SessionData`；文件不存在返回 None。

    - 缺 `version` → 按 v1 读（旧文件照常可用）
    - `version` 高于当前支持 → `status="unsupported_version"`（不当作损坏）
    - JSON 坏了 / 结构不对 / 消息解析失败 → `status="corrupt"`
    """
    path = _project_dir(cwd, paths) / f"{safe_storage_id(session_id)}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return SessionData(status="corrupt")

    if not isinstance(data, dict):
        return SessionData(status="corrupt")

    version = data.get("version", 1)
    if not isinstance(version, int) or version < 1:
        return SessionData(status="corrupt")
    if version > SESSION_SCHEMA_VERSION:
        return SessionData(status="unsupported_version")

    raw_messages = data.get("messages", [])
    if not isinstance(raw_messages, list):
        return SessionData(status="corrupt")
    try:
        messages = [message_from_dict(m) for m in raw_messages]
    except Exception:
        return SessionData(status="corrupt")

    meta = data.get("metadata", {})
    if not isinstance(meta, dict):
        meta = {}
    return SessionData(meta=meta, messages=messages, status="ok")
