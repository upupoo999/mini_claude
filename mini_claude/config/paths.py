"""StoragePaths —— 存储路径的唯一来源。

背景：以前各处用 `MINI_CLAUDE_HOME` 环境变量 + 硬编码 `~/.mini-claude` 拼路径，
同一个约定散落在 8 个文件里，改名要改 8 处。这里收口成一个纯数据对象。

两级存储：
- 全局 `~/.mini_claude/`       跟机器走：凭据、跨项目数据（会话 / 轨迹 / 统计 / 本机技能）
- 项目 `<workspace>/.mini_claude/` 跟仓库走：只属于该仓库的内容（mcp 配置 / 项目技能 / plan / 记忆）

设计约定：
- 本模块是**纯推导**：方法只返回 Path，不创建目录、不落盘（副作用交给调用方）。
- 需要落盘时用 `ensure_dir()`（0700）与 `write_private()`（0600）。
- 测试 / 便携场景用 `StoragePaths(root=tmp_path)` 注入，不再依赖环境变量。
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

#: 全局目录名（下划线）。旧目录 `~/.mini-claude`（连字符）为历史命名。
ROOT_DIR_NAME = ".mini_claude"
LEGACY_ROOT_DIR_NAME = ".mini-claude"

#: 项目级目录名，置于工作区根下。
PROJECT_DIR_NAME = ROOT_DIR_NAME

DIR_MODE = 0o700
FILE_MODE = 0o600


def project_key(cwd: str | os.PathLike[str]) -> str:
    """工作区 → 稳定短哈希。

    与旧 `session/store.py::_project_dir` 算法保持一致（`str(cwd)` 的 sha256 前 16 位），
    保证升级后仍能读回既有会话，不因改名丢历史。
    """
    return hashlib.sha256(str(cwd).encode()).hexdigest()[:16]


#: 存储用的 id 白名单：只允许字母数字与 `._-`（会话 id 会被拼进路径）
_UNSAFE_STORAGE_ID = re.compile(r"[^A-Za-z0-9._-]")


def safe_storage_id(raw: str, fallback: str = "session") -> str:
    """把任意 id 清洗成可安全拼进路径的一段（防目录穿越）。

    只保留 `[A-Za-z0-9._-]`；去掉首尾的 `.`（`..` 会变成空 → 回退 fallback）。
    """
    safe = _UNSAFE_STORAGE_ID.sub("_", str(raw)).strip(". ")
    return safe or fallback


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    """创建目录（含父级）并确保权限为 0700。已存在也会纠正权限。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    try:
        p.chmod(DIR_MODE)
    except OSError:  # 例如 Windows 挂载盘不支持 chmod
        pass
    return p


def write_private(path: str | os.PathLike[str], text: str) -> Path:
    """原子写入敏感文件：先写同目录临时文件（0600）再 rename，避免写坏原文件。"""
    p = Path(path)
    ensure_dir(p.parent)
    tmp = p.parent / f".{p.name}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, p)
    try:
        p.chmod(FILE_MODE)
    except OSError:
        pass
    return p


@dataclass(frozen=True)
class StoragePaths:
    """从一个根目录推导全部存储路径。字段只有一个 `root`，因此可自由注入。"""

    root: Path = field(default_factory=lambda: Path.home() / ROOT_DIR_NAME)

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).expanduser())

    # ── 全局：配置与机器级数据 ────────────────────────────────
    def config_file(self) -> Path:
        """`~/.mini_claude/config.toml`：配置（唯一入口；TOML，对齐 Codex）。"""
        return self.root / "config.toml"

    def legacy_config_file(self) -> Path:
        """`~/.mini_claude/config.json`：W4-T7 之前的配置格式（只用于迁移提示）。"""
        return self.root / "config.json"

    def settings_file(self) -> Path:
        """`~/.mini_claude/settings.json`：用户级权限规则。"""
        return self.root / "settings.json"

    def claude_md_file(self) -> Path:
        """`~/.mini_claude/CLAUDE.md`：用户级全局指令。"""
        return self.root / "CLAUDE.md"

    def skills_dir(self) -> Path:
        """`~/.mini_claude/skills/`：用户级技能。"""
        return self.root / "skills"

    def runs_dir(self) -> Path:
        """`~/.mini_claude/runs/`：运行轨迹 JSONL。"""
        return self.root / "runs"

    def stats_dir(self) -> Path:
        """`~/.mini_claude/stats/`：token 记账。"""
        return self.root / "stats"

    def projects_dir(self) -> Path:
        """`~/.mini_claude/projects/`：按工作区隔离的数据根。"""
        return self.root / "projects"

    def project_data_dir(self, cwd: str | os.PathLike[str]) -> Path:
        """`projects/<hash>/`：某个工作区的数据目录。"""
        return self.projects_dir() / project_key(cwd)

    def sessions_dir(self, cwd: str | os.PathLike[str]) -> Path:
        """某工作区的会话历史目录。"""
        return self.project_data_dir(cwd) / "sessions"

    def checkpoints_dir(self, cwd: str | os.PathLike[str]) -> Path:
        """某工作区的文件检查点目录（`/undo`）。"""
        return self.project_data_dir(cwd) / "checkpoints"

    def archives_dir(self, cwd: str | os.PathLike[str], session_id: str) -> Path:
        """某会话的压缩归档目录：`projects/<hash>/archives/<session_id>/`。

        按会话隔离（W4-T1）：旧实现把所有会话的归档都写在 `runs/session/` 下，
        `/history` 与 `/restore` 会跨会话串档。
        """
        return self.project_data_dir(cwd) / "archives" / safe_storage_id(session_id)

    @property
    def legacy_root(self) -> Path:
        """旧全局目录 `~/.mini-claude/`，仅用于迁移期兼容（T9）。"""
        return self.root.parent / LEGACY_ROOT_DIR_NAME

    # ── 项目级：跟随工作区 ────────────────────────────────────
    def project_root(self, cwd: str | os.PathLike[str]) -> Path:
        """`<workspace>/.mini_claude/`。"""
        return Path(cwd) / PROJECT_DIR_NAME

    def project_settings_file(self, cwd: str | os.PathLike[str]) -> Path:
        return self.project_root(cwd) / "settings.json"

    def mcp_file(self, cwd: str | os.PathLike[str]) -> Path:
        """`<workspace>/.mini_claude/mcp.json`。"""
        return self.project_root(cwd) / "mcp.json"

    def memory_file(self, cwd: str | os.PathLike[str]) -> Path:
        """`<workspace>/.mini_claude/memory.md`：项目长期记忆。"""
        return self.project_root(cwd) / "memory.md"

    def plans_dir(self, cwd: str | os.PathLike[str]) -> Path:
        """`<workspace>/.mini_claude/plans/`：plan 产出（用户可编辑）。"""
        return self.project_root(cwd) / "plans"

    def skills_dirs(self, cwd: str | os.PathLike[str]) -> list[Path]:
        """技能搜索路径，**项目级优先**于用户级。"""
        return [self.project_root(cwd) / "skills", self.skills_dir()]


#: 全局默认实例。需要隔离时显式传入 `StoragePaths(root=...)`。
DEFAULT = StoragePaths()
