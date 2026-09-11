"""CLAUDE.md 注入 —— 动态 Memory 层（对齐 Claude Code）。

读取层级（合并注入一次）：
  ① 用户级 ~/.mini_claude/CLAUDE.md（全局指令，先注入）
  ② 项目级 ./CLAUDE.md（项目指令，后注入）
@import 支持：CLAUDE.md 里单独一行 `@./path/to/file` → 递归读引用文件内容
  （相对 CLAUDE.md 所在目录；防环 + 深度上限）
"""
from __future__ import annotations

from pathlib import Path

from mini_claude.config.paths import StoragePaths
from mini_claude.core.protocols import ContextItem, ContextSource

MAX_IMPORT_DEPTH = 3


class ClaudeMdSource(ContextSource):
    def __init__(self, cwd: str | None = None, user_md: str | None = None):
        self._cwd = cwd
        # user_md 可注入（测试隔离）；默认 ~/.mini_claude/CLAUDE.md
        self._user_md = Path(user_md) if user_md else StoragePaths().claude_md_file()

    async def collect(self, task: str, history) -> list[ContextItem]:
        parts: list[str] = []

        user_content = self._read_with_imports(self._user_md)
        if user_content:
            parts.append("# Global instructions (~/.mini_claude/CLAUDE.md)\n" + user_content)

        proj = Path(self._cwd or Path.cwd()) / "CLAUDE.md"
        proj_content = self._read_with_imports(proj)
        if proj_content:
            parts.append("# Project instructions (CLAUDE.md)\n" + proj_content)

        if not parts:
            return []
        return [ContextItem(kind="memory", text="\n\n".join(parts))]

    def _read_with_imports(
        self, path: Path, depth: int = 0, seen: set[Path] | None = None
    ) -> str:
        """读文件并展开 @import 引用（单独一行以 @ 开头）。防环 + 限深度。"""
        if depth > MAX_IMPORT_DEPTH:
            return ""
        seen = seen or set()
        try:
            resolved = path.resolve()
        except OSError:
            return ""
        if resolved in seen:
            return ""                      # 防环
        try:
            lines = path.read_text().splitlines()
        except OSError:
            return ""
        seen = seen | {resolved}

        out: list[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("@") and len(stripped) > 1:
                ref = stripped[1:].strip()
                imported = self._read_with_imports(
                    path.parent / ref, depth + 1, seen
                )
                if imported:
                    out.append(imported)
                continue
            out.append(line)
        return "\n".join(out)
