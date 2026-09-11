"""CheckpointManager —— write/edit 执行前的文件快照（容错底线）。

设计（对齐 session/store 的项目分区约定）：
    ~/.mini_claude/projects/<sha256(cwd)[:16]>/checkpoints/
        manifest.json        有界队列（默认 50 条，FIFO 淘汰最旧）
        ckpt-<seq>.bak       每个检查点一个备份文件

- 按「工作区（cwd hash）」管理而非按 session：改坏了往往发生在上一次会话，
  工作区级才能跨会话恢复；FIFO 上限保证磁盘有界。
- 每条记录：{seq, file, tool, ts, existed, backup}
  existed=False 表示当时文件不存在（undo 时删除该文件）。
- undo(n)：n 是「最近第 n 条」（1 基于），回滚到该修改之前，
  并丢弃其后的所有检查点（它们的快照已失效）。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from mini_claude.config.paths import DEFAULT as DEFAULT_PATHS, StoragePaths, ensure_dir, project_key

DEFAULT_MAX_ENTRIES = 50


class CheckpointManager:
    def __init__(
        self,
        root: Path | None = None,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        paths: StoragePaths | None = None,
    ):
        self._root = Path(root) if root else (paths or DEFAULT_PATHS).projects_dir()
        self._max_entries = max_entries

    # ── 内部 ────────────────────────────────────────────────

    def _workspace_dir(self, cwd: str | Path) -> Path:
        return self._root / project_key(cwd) / "checkpoints"

    @staticmethod
    def _abs(path: str, cwd: str | Path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else (Path(cwd) / p)

    def _manifest_path(self, cwd) -> Path:
        return self._workspace_dir(cwd) / "manifest.json"

    def _load(self, cwd) -> list[dict]:
        p = self._manifest_path(cwd)
        if not p.is_file():
            return []
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

    def _save(self, cwd, entries: list[dict]) -> None:
        d = ensure_dir(self._workspace_dir(cwd))
        (d / "manifest.json").write_text(
            json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _next_seq(entries: list[dict]) -> int:
        return max((e.get("seq", 0) for e in entries), default=0) + 1

    # ── 对外 ────────────────────────────────────────────────

    def checkpoint(self, cwd: str | Path, file_path: str, tool: str) -> str | None:
        """修改前调用：记录旧内容。返回备份文件名（ckpt-<seq>.bak）或 None。"""
        cwd = Path(cwd).resolve()
        abs_path = self._abs(file_path, cwd).resolve()
        # 工作区外不检查点（权限层已拦，这里防御）
        if not str(abs_path).startswith(str(cwd) + os.sep) and str(abs_path) != str(cwd):
            return None

        entries = self._load(cwd)
        seq = self._next_seq(entries)
        d = self._workspace_dir(cwd)
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None   # 检查点是 best-effort：目录建不了就跳过，别挡正常写入

        existed = abs_path.is_file()
        backup = None
        if existed:
            backup = f"ckpt-{seq:04d}.bak"
            try:
                (d / backup).write_bytes(abs_path.read_bytes())
            except OSError:
                return None  # 读不了就不检查点，别挡正常写入

        entries.append({
            "seq": seq,
            "file": str(abs_path),
            "tool": tool,
            "ts": int(time.time()),
            "existed": existed,
            "backup": backup,
        })

        # FIFO：超出上限丢最旧，并删对应备份文件
        if len(entries) > self._max_entries:
            dropped = entries[: len(entries) - self._max_entries]
            del entries[: len(entries) - self._max_entries]
            for e in dropped:
                if e.get("backup"):
                    try:
                        (d / e["backup"]).unlink()
                    except OSError:
                        pass

        self._save(cwd, entries)
        return backup

    def dir_for(self, cwd: str | Path) -> Path:
        """某工作区的检查点目录（展示给用户看备份文件在哪）。"""
        return self._workspace_dir(cwd)

    def list(self, cwd: str | Path) -> list[dict]:
        """最近的在最前。"""
        return list(reversed(self._load(cwd)))

    def undo(self, cwd: str | Path, n: int) -> dict | None:
        """回滚最近第 n 条（1 基于）。返回被回滚的条目；n 非法返回 None。"""
        entries = self._load(cwd)
        newest_first = list(reversed(entries))
        if not (1 <= n <= len(newest_first)):
            return None
        target = newest_first[n - 1]
        d = self._workspace_dir(cwd)

        file = Path(target["file"])
        if target.get("existed") and target.get("backup"):
            backup = d / target["backup"]
            if backup.is_file():
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(backup.read_bytes())
        else:
            if file.is_file():
                file.unlink()

        # 丢弃最近 n 条（含目标）并删它们的备份文件
        drop = entries[len(entries) - n:]
        keep = entries[: len(entries) - n]
        for e in drop:
            if e.get("backup"):
                try:
                    (d / e["backup"]).unlink()
                except OSError:
                    pass
        self._save(cwd, keep)
        return target
