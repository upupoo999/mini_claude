"""session/store —— JSON 持久化（迁移自旧 services/session/store.py）。

按项目 cwd 的 hash 隔离目录，原子写入（tmp + rename）。

消息 ↔ dict 的序列化在 `core/serialization.py`（W4-T2 搬移），这里只 re-export，
保证既有 import 路径不破（`context` 已改为直接依赖 core）。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from mini_claude.config.paths import DEFAULT as DEFAULT_PATHS, StoragePaths, ensure_dir
from mini_claude.core.messages import Message, UserMessage
from mini_claude.core.serialization import message_from_dict, message_to_dict


def _project_dir(cwd: str, paths: StoragePaths | None = None) -> Path:
    """会话存储目录。路径由 StoragePaths 统一推导（测试用 StoragePaths(root=tmp) 注入）。"""
    return ensure_dir((paths or DEFAULT_PATHS).sessions_dir(cwd))


# 消息 <-> dict 的实现在 core/serialization.py；此处 re-export 供既有调用方使用。
__all__ = ["message_to_dict", "message_from_dict", "save_session", "list_sessions", "load_session"]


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
    path = d / f"{session_id}.json"
    tmp = d / f".{session_id}.tmp"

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
    meta["n_turns"] = sum(1 for m in messages if isinstance(m, UserMessage))
    for m in messages:
        if isinstance(m, UserMessage) and m.content:
            meta["first_user"] = m.content.strip().splitlines()[0][:60]
            break

    data = {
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
    path = _project_dir(cwd, paths) / f"{session_id}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return [message_from_dict(m) for m in data.get("messages", [])]
    except Exception:
        return None
