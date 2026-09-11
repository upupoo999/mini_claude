"""context/memory —— 极简长期记忆（A+B 混合：CLAUDE.md 为主力，memory 补充动态偏好）。

设计（不做索引/检索——中文关键词检索不可靠，且 benchmark 用不到）：
- 单文件 .mini_claude/memory.md，整文件注入（带大小保护）
- 写入：write_memory(content, topic=None)，同 topic 覆盖（解决"Python→Java"冲突）
- 原子写（tmp+rename）防损坏
"""
from __future__ import annotations

import time
from pathlib import Path

from mini_claude.config.paths import StoragePaths
from mini_claude.core.protocols import ContextItem, ContextSource

MAX_MEMORY_LINES = 200       # 注入上限：行数
MAX_MEMORY_CHARS = 25_000    # 注入上限：字符数（对齐 Claude Code 25KB）
TRUNCATE_NOTE = "\n... (memory truncated, consider organizing .mini_claude/memory.md)"


def memory_file(cwd: str | None = None) -> Path:
    return StoragePaths().memory_file(cwd or Path.cwd())


def _truncate(content: str) -> str:
    lines = content.splitlines()
    if len(lines) > MAX_MEMORY_LINES:
        lines = lines[:MAX_MEMORY_LINES] + [TRUNCATE_NOTE]
    text = "\n".join(lines)
    if len(text) > MAX_MEMORY_CHARS:
        text = text[:MAX_MEMORY_CHARS] + TRUNCATE_NOTE
    return text


class MemorySource(ContextSource):
    """读 memory.md 整文件注入（带大小保护）。"""

    def __init__(self, cwd: str | None = None):
        self._cwd = cwd

    async def collect(self, task: str, history) -> list[ContextItem]:
        path = memory_file(self._cwd)
        if not path.exists():
            return []
        try:
            content = path.read_text().strip()
        except OSError:
            return []
        if not content:
            return []
        return [ContextItem(kind="memory", text=f"# Memory\n{_truncate(content)}")]


def append_memory(
    content: str, topic: str | None = None, cwd: str | None = None
) -> str:
    """追加/覆盖一条记忆。同 topic 覆盖旧条目（解决偏好变更冲突）。"""
    path = memory_file(cwd)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M")
    line = f"- [{topic}] {content.strip()}" if topic else f"- {content.strip()}"

    body = path.read_text() if path.exists() else "# Memory\n"
    # 同 topic 覆盖：移除旧的同 topic 行
    if topic:
        kept = [l for l in body.splitlines() if not l.startswith(f"- [{topic}] ")]
        body = "\n".join(kept).rstrip() + "\n"
    elif body.count(line) > 0:
        return "Already in memory (duplicate)."

    body = body.rstrip() + f"\n## {ts}\n{line}\n"
    # 原子写
    tmp = path.with_name(".memory.tmp")
    tmp.write_text(body)
    tmp.replace(path)
    return f"Saved to memory: {line}"
