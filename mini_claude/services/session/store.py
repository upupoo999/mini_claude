"""Session management — JSON file persistence for conversation history.
Sessions are stored per-project under ~/.mini-claude/projects/<hash>/sessions/."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from typing import Any

MAX_SESSIONS = 50


def _project_hash() -> str:
    return hashlib.sha256(str(Path.cwd()).encode()).hexdigest()[:16]


def _session_dir() -> Path:
    d = Path.home() / ".mini-claude" / "projects" / _project_hash() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_session(session_id: str, data: dict[str, Any]) -> None:
    d = _session_dir()
    path = d / f"{session_id}.json"
    tmp = d / f".{session_id}.tmp"
    tmp.write_text(json.dumps(data, indent=2, default=str))
    os.replace(tmp, path)
    _cleanup_old_sessions(d)


def _cleanup_old_sessions(d: Path) -> None:
    files = sorted(d.glob("*.json"), key=lambda f: f.stat().st_mtime)
    for f in files[:-MAX_SESSIONS]:
        f.unlink(missing_ok=True)


def load_session(session_id: str) -> dict[str, Any] | None:
    path = _session_dir() / f"{session_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def list_sessions() -> list[dict[str, Any]]:
    d = _session_dir()
    results = []
    for f in sorted(d.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            data = json.loads(f.read_text())
            if "metadata" in data:
                results.append(data["metadata"])
        except Exception:
            pass
    return results


def get_latest_session_id() -> str | None:
    sessions = list_sessions()
    return sessions[0].get("id") if sessions else None


# Consistent public API aliases
save_session_data = save_session
load_session_data = load_session
list_sessions_data = list_sessions
get_latest_session_data = get_latest_session_id
