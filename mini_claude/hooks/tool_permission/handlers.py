import re
from pathlib import Path
import json

from ...Tool import ToolDefinition


PermissionMode = str  # "default" | "plan" | "acceptEdits" | "bypassPermissions" | "dontAsk"


DANGEROUS_PATTERNS = [
    re.compile(r"\brm\s"),
    re.compile(r"\bgit\s+(push|reset|clean|checkout\s+\.)"),
    re.compile(r"\bsudo\b"),
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bdd\s"),
    re.compile(r">\s*/dev/(?!null\b)"),  # allow stderr redirection to /dev/null
    re.compile(r"\bkill\b"),
    re.compile(r"\bpkill\b"),
    re.compile(r"\breboot\b"),
    re.compile(r"\bshutdown\b"),
    re.compile(r"\bdel\s", re.IGNORECASE),
    re.compile(r"\brmdir\s", re.IGNORECASE),
    re.compile(r"\bformat\s", re.IGNORECASE),
    re.compile(r"\btaskkill\s", re.IGNORECASE),
    re.compile(r"\bRemove-Item\s", re.IGNORECASE),
    re.compile(r"\bStop-Process\s", re.IGNORECASE),
]

# Commands that modify the system environment — need confirmation
SYSTEM_MODIFY_PATTERNS = [
    re.compile(r"\b(pip\d?|python\d?\.\d+ -m pip)\s+install\b"),
    re.compile(r"\b(pip\d?|python\d?\.\d+ -m pip)\s+uninstall\b"),
    re.compile(r"\bnpm\s+(i|install)\s+(-g\s+|--global\s+)"),
    re.compile(r"\bnpm\s+(uninstall|remove|rm)\s+(-g\s+|--global\s+)"),
    re.compile(r"\byarn\s+(global\s+)?add\b"),
    re.compile(r"\b(apt|apt-get|dnf|yum|pacman|brew|choco)\s+install\b"),
    re.compile(r"\b(apt|apt-get|dnf|yum|pacman|brew)\s+(remove|uninstall|purge)\b"),
    re.compile(r"\bcargo\s+install\b"),
    re.compile(r"\bgem\s+install\b"),
    re.compile(r"\bconda\s+install\b"),
    re.compile(r"\bsnap\s+install\b"),
]


def is_dangerous(command: str) -> bool:
    return any(p.search(command) for p in DANGEROUS_PATTERNS)


def is_system_modify(command: str) -> bool:
    return any(p.search(command) for p in SYSTEM_MODIFY_PATTERNS)


# ─── Sensitive path patterns ────────────────────────────────────


SENSITIVE_PATH_PATTERNS = [
    re.compile(r"(^|/)\.env(\..*)?$"),           # .env, .env.local, .env.production
    re.compile(r"(^|/)(credentials?|secrets?|password|token|apikey)[^/]*$", re.I),
    re.compile(r"\.(pem|key|p12|pfx|jks|keystore)$", re.I),
    re.compile(r"(^|/)\.git/credentials$"),
    re.compile(r"(^|/)\.ssh/"),
    re.compile(r"(^|/)\.aws/credentials$"),
    re.compile(r"(^|/)\.gnupg/"),
    re.compile(r"(^|/)id_rsa"),                    # SSH private keys
    re.compile(r"(^|/)shadow$"),                   # /etc/shadow
    re.compile(r"(^|/)passwd$"),                   # /etc/passwd (sensitive info)
]


def is_sensitive_path(path: str) -> bool:
    """Check if path matches sensitive patterns."""
    return any(p.search(path) for p in SENSITIVE_PATH_PATTERNS)


def is_outside_workspace(path: str, cwd: str | None = None) -> bool:
    """Check if path is outside the project workspace."""
    import os
    try:
        abs_path = Path(path).expanduser().resolve()
        workspace = Path(cwd or Path.cwd()).resolve()
        return not str(abs_path).startswith(str(workspace) + os.sep) and str(abs_path) != str(workspace)
    except Exception:
        return False  # Invalid path → treat as inside (fail-open on parse error)


# Common shell commands (to filter out when extracting paths)
_COMMON_COMMANDS = {
    'ls', 'cat', 'head', 'tail', 'wc', 'grep', 'find', 'sort', 'uniq',
    'echo', 'pwd', 'whoami', 'date', 'uname', 'which', 'whereis',
    'file', 'stat', 'du', 'df', 'tree', 'mkdir', 'touch', 'cp', 'mv',
    'chmod', 'chown', 'rm', 'rmdir', 'ln', 'tar', 'zip', 'unzip',
    'git', 'npm', 'yarn', 'pip', 'python', 'node', 'java', 'go', 'rustc',
    'make', 'gcc', 'clang', 'docker', 'kubectl', 'ssh', 'scp', 'rsync',
    'curl', 'wget', 'ping', 'netstat', 'ps', 'top', 'htop', 'kill', 'pkill',
    'env', 'export', 'source', 'cd', 'pushd', 'popd',
}


def _extract_paths_from_cmd(cmd: str) -> list[str]:
    """Extract potential path arguments from a shell command string.

    Simple heuristic: split by whitespace, filter out flags (-*) and common commands.
    Not perfect but covers most cases without tree-sitter.
    """
    parts = cmd.split()
    paths = []
    for p in parts:
        # Skip flags like -la, --help
        if p.startswith('-'):
            continue
        # Skip common commands
        if p.lower() in _COMMON_COMMANDS:
            continue
        # Skip if it looks like a command modifier (pipe, redirect, etc.)
        if p in ('|', '>', '<', '&&', '||', ';', '&', '2>', '2>&1'):
            continue
        # Potential path
        paths.append(p)
    return paths


# ─── Permission rules (.mini-claude/settings.json) ───────────────


def _parse_rule(rule: str) -> dict:
    m = re.match(r"^([a-z_]+)\((.+)\)$", rule)
    if m:
        return {"tool": m.group(1), "pattern": m.group(2)}
    return {"tool": rule, "pattern": None}


def _load_settings(file_path: Path) -> dict | None:
    if not file_path.exists():
        return None
    try:
        return json.loads(file_path.read_text())
    except Exception:
        return None


_cached_rules: dict | None = None


def load_permission_rules() -> dict:
    global _cached_rules
    if _cached_rules is not None:
        return _cached_rules

    allow: list[dict] = []
    deny: list[dict] = []

    user_settings = _load_settings(Path.home() / ".mini-claude" / "settings.json")
    project_settings = _load_settings(Path.cwd() / ".mini-claude" / "settings.json")

    for settings in [user_settings, project_settings]:
        if not settings or "permissions" not in settings:
            continue
        perms = settings["permissions"]
        for r in perms.get("allow", []):
            allow.append(_parse_rule(r))
        for r in perms.get("deny", []):
            deny.append(_parse_rule(r))

    _cached_rules = {"allow": allow, "deny": deny}
    return _cached_rules


def _matches_rule(rule: dict, tool_name: str, inp: dict) -> bool:
    if rule["tool"] != tool_name:
        return False
    if rule["pattern"] is None:
        return True

    value = ""
    if tool_name == "run_shell":
        value = inp.get("command", "")
    elif "file_path" in inp:
        value = inp["file_path"]
    else:
        return True

    pattern = rule["pattern"]
    if pattern.endswith("*"):
        return value.startswith(pattern[:-1])
    return value == pattern


def _check_permission_rules(tool_name: str, inp: dict) -> str | None:
    rules = load_permission_rules()
    for rule in rules["deny"]:
        if _matches_rule(rule, tool_name, inp):
            return "deny"
    for rule in rules["allow"]:
        if _matches_rule(rule, tool_name, inp):
            return "allow"
    return None


def check_permission(
    tool: ToolDefinition,
    inp: dict,
    mode: str = "default",
    plan_file_path: str | None = None,
) -> dict:
    """Returns {"action": "allow"|"deny"|"confirm", "message": ...}

    Decision chain (first match wins):
    1. bypassPermissions → allow
    2. settings.json deny rules → deny
    3. settings.json allow rules → allow
    4. custom_permissions callback → delegate
    5. read_only → allow
    6. plan mode: plan_safe → allow, otherwise deny
    7. acceptEdits mode: non-read_only → allow
    8. is_destructive → confirm
    9. fallback: non-read_only → confirm (fail-closed)
    """
    if mode == "bypassPermissions":
        return {"action": "allow"}

    # Settings.json allow/deny rules (highest priority, user can override anything)
    rule_result = _check_permission_rules(tool.name, inp)
    if rule_result == "deny":
        return {"action": "deny", "message": f"Denied by permission rule for {tool.name}"}
    if rule_result == "allow":
        return {"action": "allow"}

    # Custom permissions callback (tool-specific logic, e.g., run_shell)
    if tool.custom_permissions:
        return tool.custom_permissions(inp, mode)

    # Read-only tools: auto-allow
    if tool.read_only:
        return {"action": "allow"}

    # Plan mode: only plan_safe tools allowed
    if mode == "plan":
        if not tool.plan_safe:
            return {"action": "deny", "message": f"Blocked in plan mode: {tool.name}"}
        # write_file/edit_file in plan mode: only allow writing the plan file
        if tool.name in ("write_file", "edit_file"):
            file_path = inp.get("file_path") or inp.get("path")
            if plan_file_path and file_path == plan_file_path:
                return {"action": "allow"}
            return {"action": "deny", "message": f"Blocked in plan mode: {tool.name}"}
        return {"action": "allow"}

    # acceptEdits mode: auto-allow non-read_only tools
    if mode == "acceptEdits" and not tool.read_only:
        return {"action": "allow"}

    # Special: tools handled at QueryEngine level are always allowed
    if tool.name in ("enter_plan_mode", "exit_plan_mode", "skill", "agent"):
        return {"action": "allow"}

    # Destructive tools: always confirm (unless dontAsk — let it fall through)
    if tool.is_destructive:
        confirm_msg = tool.description[:80]
        if tool.name == "run_shell":
            confirm_msg = inp.get("command", confirm_msg)
        if mode == "dontAsk":
            pass  # fall through to Step 9, where dontAsk → allow
        else:
            return {"action": "confirm", "message": confirm_msg}

    # Write to new/non-existent file: extra confirm (unless dontAsk)
    if tool.name in ("write_file", "edit_file"):
        file_path = inp.get("file_path", "")
        if not Path(file_path).exists():
            if mode == "dontAsk":
                pass  # fall through to Step 9
            else:
                return {"action": "confirm", "message": f"{tool.name} new file: {file_path}"}

    # Fallback: non-read-only tools
    if mode == "dontAsk":
        return {"action": "allow"}
    return {"action": "confirm", "message": f"{tool.name}: {tool.description[:80]}"}


def reset_permission_cache() -> None:
    global _cached_rules
    _cached_rules = None
