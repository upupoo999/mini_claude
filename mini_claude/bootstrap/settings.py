"""bootstrap/settings —— 从 settings.json 加载权限规则。

数据格式（与 Claude Code 对齐）：
  { "permissions": { "allow": ["Bash", "Read(~/.env)"], "ask": [...], "deny": ["Bash(sudo *)"] } }
来源：~/.mini_claude/settings.json（用户）+ ./.mini_claude/settings.json（项目）
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from mini_claude.config.paths import StoragePaths
from mini_claude.tools.permissions import PermissionRule

Behavior = Literal["allow", "ask", "deny"]

# 工具名(模式)，如 "Bash(git pull:*)"
_RULE_RE = re.compile(r"^([a-zA-Z_]+)\((.+)\)$")


def _parse_rule(entry: str, behavior: Behavior) -> PermissionRule | None:
    entry = entry.strip()
    if not entry:
        return None
    m = _RULE_RE.match(entry)
    if m:
        return PermissionRule(tool=m.group(1), behavior=behavior, pattern=m.group(2))
    return PermissionRule(tool=entry, behavior=behavior)


def _load_rules_from_file(path: Path) -> list[PermissionRule]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except Exception:
        return []
    perms = data.get("permissions", {})
    rules: list[PermissionRule] = []
    for behavior in ("deny", "ask", "allow"):
        for entry in perms.get(behavior, []):
            rule = _parse_rule(entry, behavior)  # type: ignore[arg-type]
            if rule:
                rules.append(rule)
    return rules


def load_permission_rules() -> list[PermissionRule]:
    """用户 + 项目 settings 合并（deny 规则在前，保证优先级）。"""
    paths = StoragePaths()
    rules: list[PermissionRule] = []
    rules.extend(_load_rules_from_file(paths.settings_file()))
    rules.extend(_load_rules_from_file(paths.project_settings_file(Path.cwd())))
    return rules
