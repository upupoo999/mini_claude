"""context/archiver —— 压缩快照归档（PreCompact 全量快照）。

每次压缩前把「完整上下文」存成 compact-<seq>.json（全量，不是增量）。
- compact-N.json = 第 N 次压缩前的完整上下文（含当时的摘要 + 活跃轮次）
- /restore <seq> = 回到该时间点（加载该快照替换当前历史）
- 元信息用于 /history 预览（首末条用户消息，判断回档到哪个阶段）

按会话隔离（W4-T1）：路径为 `projects/<hash>/archives/<session_id>/compact-<seq>.json`。
旧实现把所有会话都写在 `runs/session/` 下，`/history` 能看到别的项目的归档、
`/restore` 可能把别的会话的历史灌进当前会话。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from mini_claude.config.paths import DEFAULT as DEFAULT_PATHS, StoragePaths, ensure_dir
from mini_claude.core.messages import Message
from mini_claude.core.todos import is_todo_reminder
from mini_claude.core.serialization import message_from_dict, message_to_dict


class CompactArchiver:
    def __init__(
        self,
        *,
        paths: StoragePaths | None = None,
        cwd: str | Path | None = None,
    ):
        # 路径由 StoragePaths 推导（测试用 StoragePaths(root=tmp) 注入隔离）；
        # cwd = 工作区，决定 projects/<hash>/ 是哪一段。
        self._paths = paths or DEFAULT_PATHS
        self._cwd = str(cwd) if cwd is not None else str(Path.cwd())

    def _run_dir(self, session_id: str) -> Path:
        # 惰性建目录：只在实际写入时创建
        return ensure_dir(self._paths.archives_dir(self._cwd, session_id))

    def snapshot(
        self,
        run_id: str,
        messages: list[Message],
        *,
        trigger: str,
        seq: int,
        dropped_tool_rounds: int = 0,
        dropped_turns: int = 0,
    ) -> Path:
        """压缩前调用：把完整上下文存为全量快照，返回文件路径。"""
        system, turns = _split_for_meta(messages)
        meta = {
            "seq": seq,
            "trigger": trigger,
            "timestamp": time.time(),
            "session_id": run_id,
            "turns_count": len(turns),
            "message_count": len(messages),
            # W4b：本次"真的删了多少"（空删不会归档，所以这里必然 > 0）
            "dropped_tool_rounds": dropped_tool_rounds,
            "dropped_turns": dropped_turns,
            "first_user": _first_text(turns),
            "last_user": _last_text(turns),
        }
        data = {
            "meta": meta,
            "messages": [message_to_dict(m) for m in messages],
        }
        path = self._run_dir(run_id) / f"compact-{seq}.json"
        tmp = self._run_dir(run_id) / f".compact-{seq}.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        tmp.replace(path)
        return path

    def list_archives(self, run_id: str) -> list[dict[str, Any]]:
        """列出该 run 的所有归档（按 seq 升序），带元信息供 /history 预览。"""
        d = self._run_dir(run_id)
        if not d.exists():
            return []
        result = []
        for p in sorted(d.glob("compact-*.json")):
            try:
                data = json.loads(p.read_text())
                result.append(data.get("meta", {"seq": _seq_from_name(p.name)}))
            except Exception:
                continue
        return result

    def load_archive(self, run_id: str, seq: int) -> list[Message] | None:
        """加载指定归档的完整消息历史（restore 用）；不存在返回 None。"""
        path = self._run_dir(run_id) / f"compact-{seq}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            return [message_from_dict(m) for m in data.get("messages", [])]
        except Exception:
            return None

    def latest_seq(self, run_id: str) -> int:
        archives = self.list_archives(run_id)
        return archives[-1]["seq"] if archives else 0


def _seq_from_name(name: str) -> int:
    try:
        return int(name.replace("compact-", "").replace(".json", ""))
    except ValueError:
        return 0


def _split_for_meta(messages: list[Message]):
    from .turns import split_turns
    return split_turns(messages)


def _is_user_text(m: Message) -> bool:
    """能不能当作"用户说的话"（预览用）。内部提醒不算 —— 它不是用户输入的。"""
    return (
        isinstance(m, Message)
        and m.role == "user"
        and bool(m.content)
        and not is_todo_reminder(m)
    )


def _first_text(turns: list[list[Message]]) -> str:
    for t in turns:
        for m in t:
            if _is_user_text(m):
                return m.content[:60]
    return ""


def _last_text(turns: list[list[Message]]) -> str:
    for t in reversed(turns):
        for m in t:
            if _is_user_text(m):
                return m.content[:60]
    return ""
