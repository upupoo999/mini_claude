"""Memory system — 4-type file-based memory with MEMORY.md index.
Mirrors Claude Code's memory architecture: single hash directory per project,
MEMORY.md auto-maintained, TF-IDF dedup on save."""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from ..utils import parse_frontmatter, format_frontmatter

# ─── Types ──────────────────────────────────────────────────

VALID_TYPES = {"user", "feedback", "project", "reference"}
MAX_INDEX_LINES = 200
MAX_INDEX_BYTES = 25000


class MemoryEntry:
    __slots__ = ("name", "description", "type", "filename", "content",
                "tags", "usage_count", "mtime", "scope")

    def __init__(
        self,
        name: str,
        description: str,
        type: str,
        filename: str,
        content: str,
        *,
        tags: list[str] | None = None,
        usage_count: int = 0,
        mtime: float = 0.0,
        scope: str = "project",
    ):
        self.name = name
        self.description = description
        self.type = type
        self.filename = filename
        self.content = content
        self.tags = tags or []
        self.usage_count = usage_count
        self.mtime = mtime
        self.scope = scope


# ─── Paths ──────────────────────────────────────────────────


def _project_hash() -> str:
    return hashlib.sha256(str(Path.cwd()).encode()).hexdigest()[:16]


def get_memory_dir() -> Path:
    d = Path.home() / ".mini-claude" / "projects" / _project_hash() / "memory"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get_index_path() -> Path:
    return get_memory_dir() / "MEMORY.md"


# ─── Slugify ────────────────────────────────────────────────


def _slugify(text: str) -> str:
    # Keep alphanumeric + CJK; replace everything else with _
    s = re.sub(r"[^a-z0-9一-鿿㐀-䶿豈-﫿]+", "_", text.lower())
    s = s.strip("_")
    return s[:40]


# ─── Helpers ────────────────────────────────────────────────


def _atomic_write(path: Path, content: str) -> None:
    """Write file atomically via temp + rename. Prevents corruption on crash."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)  # os.replace() is atomic on POSIX


def _extract_first_sentence(text: str) -> str:
    """Extract first meaningful sentence for Previously summary."""
    for delim in [". ", "。\n", "。", ".\n", "\n\n", "\n"]:
        idx = text.find(delim)
        if idx > 0:
            return text[:idx + len(delim.rstrip())].strip()
    return text[:80]


# ═══════════════════════════════════════════════════════════════
# MemoryManager
# ═══════════════════════════════════════════════════════════════

class MemoryManager:
    """Unified memory manager — single hash directory per project.

    All memory files live under ~/.mini-claude/projects/{sha256(cwd)[:16]}/memory/.
    MEMORY.md is auto-maintained as an index.
    """

    # Dedup thresholds (character-bigram Jaccard similarity, 0.0–1.0)
    DEDUP_OVERWRITE_THRESHOLD = 0.75   # near-identical → overwrite
    DEDUP_MERGE_THRESHOLD = 0.15       # same topic → merge with Previously

    def __init__(self, workspace: Path | None = None):
        self._workspace = workspace or Path.cwd()
        self._memory_dir = get_memory_dir()

    # ── Dedup helpers ────────────────────────────────────────

    @staticmethod
    def _char_bigrams(text: str) -> set[str]:
        """Extract alphanumeric + CJK bigrams for fuzzy dedup on short text."""
        clean = re.sub(r'[^\w一-鿿]', '', text.lower())
        if len(clean) < 2:
            return {clean} if clean else set()
        return {clean[i:i+2] for i in range(len(clean) - 1)}

    @staticmethod
    def _jaccard(text1: str, text2: str) -> float:
        """Jaccard similarity on character bigrams."""
        bg1 = MemoryManager._char_bigrams(text1)
        bg2 = MemoryManager._char_bigrams(text2)
        if not bg1 or not bg2:
            return 0.0
        inter = len(bg1 & bg2)
        union = len(bg1 | bg2)
        return inter / union if union > 0 else 0.0

    def _find_duplicate(self, content: str, filename: str) -> tuple[MemoryEntry, float] | None:
        """Return (entry, score) to dedup against, or None.
        Priority: 1) exact filename match, 2) bigram Jaccard threshold.
        """
        # 1. Exact filename collision → always dedup with score 1.0
        filepath = self._memory_dir / filename
        if filepath.exists():
            try:
                result = parse_frontmatter(filepath.read_text())
                meta = result.meta
                entry = MemoryEntry(
                    name=meta.get("name", ""),
                    description=meta.get("description", ""),
                    type=meta.get("type", "project"),
                    filename=filename, content=result.body,
                    mtime=filepath.stat().st_mtime,
                )
                return (entry, 1.0)
            except Exception:
                pass

        # 2. Content similarity scan
        best_entry = None
        best_score = 0.0
        for entry in self.list():
            score = self._jaccard(content, entry.content)
            if score > best_score:
                best_score = score
                best_entry = entry
        if best_entry is not None and best_score >= self.DEDUP_MERGE_THRESHOLD:
            return (best_entry, best_score)
        return None

    # ── CRUD ─────────────────────────────────────────────────

    def save(self, content: str, *,
             name: str, description: str = "", type: str = "project",
             tags: list[str] | None = None) -> MemoryEntry:
        filename = f"{type}_{_slugify(name)}.md"

        dup_result = self._find_duplicate(content, filename)
        if dup_result is not None:
            dup, score = dup_result
            if score > self.DEDUP_OVERWRITE_THRESHOLD:
                return self._overwrite(dup, content,
                                       name=name, description=description,
                                       type=type, tags=tags,
                                       keep_prev_line=True)
            else:
                return self._merge(dup, content,
                                   name=name, description=description,
                                   type=type, tags=tags)

        return self._write_new(content, name=name, description=description,
                               type=type, tags=tags)

    def _overwrite(self, old: MemoryEntry, content: str, *,
                   name: str, description: str, type: str,
                   tags: list[str] | None,
                   keep_prev_line: bool) -> MemoryEntry:
        """Overwrite existing file. Optionally preserve old Previously line."""
        prev_match = re.search(r'<!-- Previously \(.*?\): .*? -->', old.content)
        prev_line = prev_match.group(0) if (keep_prev_line and prev_match) else None
        new_text = (content + "\n\n" + prev_line) if prev_line else content

        text = format_frontmatter(
            {"name": name, "description": description, "type": type}, new_text)
        filepath = self._memory_dir / old.filename
        _atomic_write(filepath, text)
        mtime = filepath.stat().st_mtime if filepath.exists() else time.time()
        entry = MemoryEntry(
            name=name, description=description, type=type,
            filename=old.filename, content=new_text,
            tags=tags or [], usage_count=0, mtime=mtime,
        )
        self._update_index()
        return entry

    def _merge(self, old: MemoryEntry, content: str, *,
               name: str, description: str, type: str,
               tags: list[str] | None) -> MemoryEntry:
        """Merge: write new content + 1 Previously line from old content."""
        old_summary = _extract_first_sentence(old.content)
        prev_date = datetime.fromtimestamp(old.mtime, tz=timezone.utc).strftime("%Y-%m-%d")
        prev_line = f"<!-- Previously ({prev_date}): {old_summary} -->"
        merged = re.sub(r'<!-- Previously \(.*?\): .*? -->\n*', '', content).strip()
        merged = merged + "\n\n" + prev_line

        text = format_frontmatter(
            {"name": name, "description": description, "type": type}, merged)
        filepath = self._memory_dir / old.filename
        _atomic_write(filepath, text)
        mtime = filepath.stat().st_mtime if filepath.exists() else time.time()
        entry = MemoryEntry(
            name=name, description=description, type=type,
            filename=old.filename, content=merged,
            tags=tags or [], usage_count=0, mtime=mtime,
        )
        self._update_index()
        return entry

    def _write_new(self, content: str, *,
                   name: str, description: str, type: str,
                   tags: list[str] | None) -> MemoryEntry:
        """Create a brand-new memory file."""
        filename = f"{type}_{_slugify(name)}.md"
        text = format_frontmatter(
            {"name": name, "description": description, "type": type}, content)
        filepath = self._memory_dir / filename
        _atomic_write(filepath, text)
        mtime = filepath.stat().st_mtime if filepath.exists() else time.time()
        entry = MemoryEntry(
            name=name, description=description, type=type,
            filename=filename, content=content,
            tags=tags or [], usage_count=0, mtime=mtime,
        )
        self._update_index()
        return entry

    def load(self, filename: str) -> MemoryEntry | None:
        filepath = self._memory_dir / filename
        if not filepath.exists():
            return None
        try:
            result = parse_frontmatter(filepath.read_text())
            meta = result.meta
            stat = filepath.stat()
            return MemoryEntry(
                name=meta.get("name", ""),
                description=meta.get("description", ""),
                type=meta.get("type", "project"),
                filename=filename, content=result.body,
                mtime=stat.st_mtime,
            )
        except Exception:
            return None

    def list(self) -> list[MemoryEntry]:
        """List all memories in the hash directory, sorted by mtime desc."""
        d = self._memory_dir
        entries: list[MemoryEntry] = []
        for f in sorted(d.glob("*.md"), key=lambda x: x.stat().st_mtime, reverse=True):
            if f.name == "MEMORY.md":
                continue
            try:
                result = parse_frontmatter(f.read_text())
                meta = result.meta
                if not meta.get("name") or not meta.get("type"):
                    continue
                t = meta["type"] if meta["type"] in VALID_TYPES else "project"
                stat = f.stat()
                entries.append(MemoryEntry(
                    name=meta["name"],
                    description=meta.get("description", ""),
                    type=t, filename=f.name, content=result.body,
                    mtime=stat.st_mtime,
                ))
            except Exception:
                pass
        entries.sort(key=lambda e: e.mtime, reverse=True)
        return entries

    def forget(self, filename: str) -> bool:
        filepath = self._memory_dir / filename
        if not filepath.exists():
            return False
        filepath.unlink()
        self._update_index()
        return True

    def stats(self) -> dict:
        d = self._memory_dir
        files = [f for f in d.glob("*.md") if f.name != "MEMORY.md"]
        return {"count": len(files), "dir": str(d)}

    # ── Index ─────────────────────────────────────────────────

    def _update_index(self) -> None:
        """Rebuild MEMORY.md from current memory files."""
        d = self._memory_dir
        lines: list[str] = []
        for f in sorted(d.glob("*.md"), key=lambda x: x.stat().st_mtime, reverse=True):
            if f.name == "MEMORY.md":
                continue
            try:
                result = parse_frontmatter(f.read_text())
                meta = result.meta
                desc = meta.get("description", "")
                desc_short = (desc[:120] + "...") if len(desc) > 120 else desc
                lines.append(
                    f"- **[{meta.get('name', '')}]({f})** "
                    f"({meta.get('type', '')}) — {desc_short}"
                )
            except Exception:
                pass
        content = "\n".join(["# Memory Index", ""] + lines)
        _atomic_write(d / "MEMORY.md", content)


# ═══════════════════════════════════════════════════════════════
# Module-level convenience functions (delegate to MemoryManager)
# ═══════════════════════════════════════════════════════════════

_default_manager: MemoryManager | None = None


def _get_manager() -> MemoryManager:
    global _default_manager
    if _default_manager is None:
        _default_manager = MemoryManager()
    return _default_manager


def list_memories() -> list[MemoryEntry]:
    return _get_manager().list()


def save_memory(name: str, description: str, type: str, content: str) -> str:
    mgr = _get_manager()
    entry = mgr.save(content, name=name, description=description, type=type)
    return entry.filename


def delete_memory(filename: str) -> bool:
    return _get_manager().forget(filename)


def load_memory_index() -> str:
    """Read MEMORY.md from the hash path, with size/line truncation."""
    index_path = _get_index_path()
    if not index_path.exists():
        return ""
    content = index_path.read_text()
    lines = content.split("\n")
    if len(lines) > MAX_INDEX_LINES:
        content = "\n".join(lines[:MAX_INDEX_LINES]) + (
            "\n\n[... truncated, too many memory entries ...]")
    if len(content.encode()) > MAX_INDEX_BYTES:
        content = content[:MAX_INDEX_BYTES] + (
            "\n\n[... truncated, index too large ...]")
    return content


# ─── Memory Age / Freshness ────────────────────────────────

def memory_age(mtime_ms: float) -> str:
    days = max(0, int((time.time() * 1000 - mtime_ms) / 86_400_000))
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{days} days ago"


def memory_freshness_warning(mtime_ms: float) -> str:
    days = max(0, int((time.time() * 1000 - mtime_ms) / 86_400_000))
    if days <= 1:
        return ""
    return (f"This memory is {days} days old. Memories are point-in-time observations, "
            "not live state — claims about code behavior may be outdated. "
            "Verify against current code before asserting as fact.")


# ─── System prompt section ──────────────────────────────────


def build_memory_prompt_section() -> str:
    index = load_memory_index()
    memory_dir = str(get_memory_dir())

    return f"""# Memory System

You have a persistent, file-based memory system at `{memory_dir}`.

## Memory Types
- **user**: User's role, preferences, knowledge level
- **feedback**: Corrections and guidance from the user (include Why + How to apply)
- **project**: Ongoing work, goals, deadlines, decisions
- **reference**: Pointers to external resources (URLs, tools, dashboards)

## How to Save Memories
Use the write_file tool to create a memory file with YAML frontmatter:

```markdown
---
name: memory name
description: one-line description
type: user|feedback|project|reference
---
Memory content here.
```

Save to: `{memory_dir}/`
Filename format: `{{type}}_{{slugified_name}}.md`

The MEMORY.md index is auto-updated when you write to the memory directory — do NOT update it manually.

## What NOT to Save
- Code patterns or architecture (read the code instead)
- Git history (use git log)
- Anything already in CLAUDE.md
- Ephemeral task details

## When to Recall
When the user asks you to remember or recall, or when prior context seems relevant.
When you need to read a memory, use the read_file tool with the path shown in the index.
{chr(10) + "## Current Memory Index" + chr(10) + index if index else chr(10) + "(No memories saved yet.)"}"""
