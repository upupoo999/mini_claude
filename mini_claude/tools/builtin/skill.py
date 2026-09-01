"""Skill —— 可复用技能包（对齐 Claude Code skills）。

目录约定：
    <workspace>/.mini-claude/skills/<name>/SKILL.md   项目级
    ~/.mini-claude/skills/<name>/SKILL.md             用户级
SKILL.md = frontmatter（name + description）+ 正文（怎么做这件事）。

两级加载：
    ① 列表常驻：SkillSource 每轮把 name+description 注入上下文（模型知道有什么技能）
    ② 内容按需：read_skill(name) 工具读 SKILL.md 全文（模型要用时才读，省 token）

安全：read() 只允许读 list() 里发现的名字（路径穿越天然被挡）。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mini_claude.core.protocols import ToolContext, ToolResult
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.permissions import ToolCapabilities


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str
    path: Path        # SKILL.md 完整路径
    source: str       # "project" / "user"


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """极简 frontmatter 解析：--- 包裹的 key: value（value 去掉引号）。"""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip().strip("\"'")
    body = "\n".join(lines[end + 1:]).strip()
    return meta, body


class SkillLibrary:
    """扫描技能目录 + 提供 list/read。"""

    def __init__(self, dirs: list[Path] | None = None):
        # 项目级在前（优先级高），用户级在后
        cwd = Path.cwd()
        self._dirs = list(dirs or [
            cwd / ".mini-claude" / "skills",
            Path.home() / ".mini-claude" / "skills",
        ])

    def _discover(self) -> list[SkillInfo]:
        found: list[SkillInfo] = []
        seen: set[str] = set()
        for d in self._dirs:
            if not d.is_dir():
                continue
            for skill_dir in sorted(d.iterdir()):
                if not skill_dir.is_dir():
                    continue
                md = skill_dir / "SKILL.md"
                if not md.is_file():
                    continue
                try:
                    text = md.read_text(encoding="utf-8")
                except OSError:
                    continue
                meta, _ = _parse_frontmatter(text)
                name = meta.get("name") or skill_dir.name
                if name in seen:
                    continue
                seen.add(name)
                found.append(SkillInfo(
                    name=name,
                    description=meta.get("description", ""),
                    path=md,
                    source="project" if d == self._dirs[0] else "user",
                ))
        return found

    def list(self) -> list[SkillInfo]:
        return self._discover()

    def read(self, name: str) -> str | None:
        """按名字读 SKILL.md 全文；只接受 list() 里的名字（防路径穿越）。"""
        for info in self._discover():
            if info.name == name:
                try:
                    return info.path.read_text(encoding="utf-8")
                except OSError:
                    return None
        return None

    def as_context_item_text(self) -> str | None:
        """技能列表（每轮注入用）。无技能返回 None。"""
        skills = self._discover()
        if not skills:
            return None
        lines = ["# Available skills", ""]
        for s in skills:
            desc = (s.description or "").replace("\n", " ").strip()
            lines.append(f"- {s.name}: {desc}")
        lines.append("")
        lines.append(
            "When a skill matches the task, call read_skill(name) to load its "
            "full instructions before proceeding."
        )
        return "\n".join(lines)


def make_read_skill_tool(library: SkillLibrary) -> BuiltinTool:
    async def _run(args: dict, ctx: ToolContext) -> ToolResult:
        name = str(args.get("name", "")).strip()
        if not name:
            return ToolResult(ok=False, is_error=True, output="Error: 需要 name")
        content = library.read(name)
        if content is None:
            known = ", ".join(s.name for s in library.list()) or "(none)"
            return ToolResult(
                ok=False, is_error=True,
                output=f"Error: unknown skill '{name}'. Available: {known}",
            )
        return ToolResult(ok=True, output=content)

    return BuiltinTool(
        name="read_skill",
        description=(
            "Load the full instructions of a skill by name. First check the "
            "available skills list injected in your context; call this only "
            "when a skill matches the current task."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "skill name"},
            },
            "required": ["name"],
        },
        capabilities=ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
        _run=_run,
    )
