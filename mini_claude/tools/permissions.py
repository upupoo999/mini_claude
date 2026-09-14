"""Permission policy —— allow/ask/deny 决策模型（对齐 Claude Agent SDK 标准）。

职责边界：
- 策略只做「决策」，绝不问人（问人是 ApprovalHandler 的事，由 loop 注入）
- 决策顺序：① 规则引擎（deny > ask > allow，任何模式都生效）
             ② 模式预设（bypass / plan / dontAsk / acceptEdits / default）
             ③ 工具能力默认值 + 工具特定检查（危险命令/敏感路径）
             ④ fail-closed：默认 ask
- 旧代码的 9 步 if-else 阶梯被规则引擎 + 模式预设替代；
  正则检测（危险命令/敏感路径）保留，但降级为「工具特定检查」。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mini_claude.core.protocols import PermissionDecision, PermissionPolicy, Tool


# ═══════════════════════════════════════════════════════════════
# 规则模型（数据驱动，来自 settings.json）
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class PermissionRule:
    """一条声明式权限规则。tool 支持通配 "*"。"""
    tool: str
    behavior: Literal["allow", "ask", "deny"]
    pattern: str | None = None   # 命令前缀/路径（如 "git pull:*"、"~/.env"）


# ═══════════════════════════════════════════════════════════════
# 工具能力元数据（BuiltinTool 携带，策略读取作为默认值）
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ToolCapabilities:
    read_only: bool = False          # 只读 → 默认 allow
    plan_safe: bool = False          # plan 模式下可用
    is_destructive: bool = False     # 破坏性 → 默认 ask
    concurrency_safe: bool = False   # 可并行执行
    timeout_s: float | None = None   # 单次调用超时（None = 不设限；由 executor 强制执行）
    pinned: bool = False             # 常驻状态：所在"工具回合"不参与压缩（W6 的 todo 用）


# ═══════════════════════════════════════════════════════════════
# 正则检测（从旧 hooks/tool_permission/handlers.py 迁移）
# ═══════════════════════════════════════════════════════════════

DANGEROUS_PATTERNS = [
    re.compile(r"\brm\s"),
    re.compile(r"\bgit\s+(?:push|reset|clean|revert|checkout\s+\.|branch\s+-[dD]|stash\s+drop|rm\s+-r\b)"),
    re.compile(r"\bsudo\b"),
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bdd\s"),
    re.compile(r">\s*/dev/(?!null\b)"),
    re.compile(r"\bkill\b"),
    re.compile(r"\bpkill\b"),
    re.compile(r"\bkillall\b"),
    re.compile(r"\breboot\b"),
    re.compile(r"\bshutdown\b"),
    re.compile(r"\bchmod\s+(?:-R\s+)?[0-7]{3,4}\b"),
    re.compile(r"\bchown\b"),
    re.compile(r"\b(?:curl|wget)\b[^\n|;]*\|\s*(?:sudo\s+)?(?:ba)?sh\b"),
    re.compile(r"\bdel\s", re.IGNORECASE),
    re.compile(r"\brmdir\s", re.IGNORECASE),
    re.compile(r"\bformat\s", re.IGNORECASE),
    re.compile(r"\btaskkill\s", re.IGNORECASE),
    re.compile(r"\bRemove-Item\s", re.IGNORECASE),
    re.compile(r"\bStop-Process\s", re.IGNORECASE),
]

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
    re.compile(r"\buv\s+(?:add|remove|sync|pip\s+install|tool\s+install)\b"),
    re.compile(r"\bpnpm\s+(?:add|install|remove)\b"),
    re.compile(r"\bbun\s+(?:add|install|remove)\b"),
    re.compile(r"\bpoetry\s+add\b"),
    re.compile(r"\bgo\s+install\b"),
    re.compile(r"\bdocker\s+(?:pull|run|build|push|rmi|system\s+prune)\b"),
]

SENSITIVE_PATH_PATTERNS = [
    re.compile(r"(^|/)\.env(\..*)?$"),
    re.compile(r"(^|/)(credentials?|secrets?|password|token|apikey)[^/]*$", re.I),
    re.compile(r"\.(pem|key|p12|pfx|jks|keystore)$", re.I),
    re.compile(r"(^|/)\.git/credentials$"),
    re.compile(r"(^|/)\.ssh/"),
    re.compile(r"(^|/)\.aws/credentials$"),
    re.compile(r"(^|/)\.gnupg/"),
    re.compile(r"(^|/)id_rsa"),
    re.compile(r"(^|/)shadow$"),
    re.compile(r"(^|/)passwd$"),
]

_COMMON_COMMANDS = {
    "ls", "cat", "head", "tail", "wc", "grep", "find", "sort", "uniq",
    "echo", "pwd", "whoami", "date", "uname", "which", "whereis",
    "file", "stat", "du", "df", "tree", "mkdir", "touch", "cp", "mv",
    "chmod", "chown", "rm", "rmdir", "ln", "tar", "zip", "unzip",
    "git", "npm", "yarn", "pip", "python", "node", "java", "go", "rustc",
    "make", "gcc", "clang", "docker", "kubectl", "ssh", "scp", "rsync",
    "curl", "wget", "ping", "netstat", "ps", "top", "htop", "kill", "pkill",
    "env", "export", "source", "cd", "pushd", "popd",
}


def is_dangerous(command: str) -> bool:
    return any(p.search(command) for p in DANGEROUS_PATTERNS)


def is_system_modify(command: str) -> bool:
    return any(p.search(command) for p in SYSTEM_MODIFY_PATTERNS)


def is_sensitive_path(path: str) -> bool:
    # 模板类（.env.example / .env.sample / .env.template）不含真实密钥，放行
    if re.search(r"\.env\.(example|sample|template)$", path, re.IGNORECASE):
        return False
    return any(p.search(path) for p in SENSITIVE_PATH_PATTERNS)


def is_outside_workspace(path: str, cwd: str | None = None) -> bool:
    try:
        workspace = Path(cwd or Path.cwd()).resolve()
        # expandvars：先展开 $HOME/$VAR 等环境变量，再 expanduser（~）；
        # 相对路径基于 workspace 解析（与工具 resolve() 同源，而不是进程 cwd）
        p = Path(os.path.expandvars(path)).expanduser()
        if not p.is_absolute():
            p = workspace / p
        abs_path = p.resolve()
        return not str(abs_path).startswith(str(workspace) + os.sep) and str(abs_path) != str(workspace)
    except Exception:
        return False  # 解析失败 → 视为工作区内（fail-open on parse error，与旧代码一致）


# plan 模式放行的只读 shell 命令（对齐 Claude Code：plan 允许只读 bash）
PLAN_SAFE_SHELL_PREFIXES = {
    "ls", "cat", "head", "tail", "grep", "find", "pwd", "echo", "which", "wc",
    "diff", "stat", "tree", "less", "more", "sed", "awk",
}


def _is_plan_safe_shell(cmd: str) -> bool:
    first = cmd.strip().split()
    return bool(first) and first[0] in PLAN_SAFE_SHELL_PREFIXES


def _extract_paths_from_cmd(cmd: str) -> list[str]:
    """从 shell 命令里粗提取可能路径（去掉 flag 和常见命令）。"""
    parts = cmd.split()
    paths = []
    for p in parts:
        if p.startswith("-"):
            continue
        if p.lower() in _COMMON_COMMANDS:
            continue
        if p in ("|", ">", "<", "&&", "||", ";", "&", "2>", "2>&1"):
            continue
        paths.append(p)
    return paths


def _is_venv_tool(path: str) -> bool:
    """项目自己的 venv 工具（.venv/bin/*）——允许执行。

    conda/python -m venv 建的 .venv/bin/python 常是软链到系统解释器，
    跟随解析会判成"工作区外"造成误伤。这是正常 venv 行为，豁免工作区检查
    （只对 run_shell 的路径提取生效；read/write 的软链防护仍保留）。
    """
    norm = path.replace("\\", "/")
    return ".venv/bin/" in norm and norm.startswith((".venv/bin/", "./.venv/bin/"))


# ═══════════════════════════════════════════════════════════════
# 决策辅助
# ═══════════════════════════════════════════════════════════════

def _allow(reason: str) -> PermissionDecision:
    return PermissionDecision(action="allow", reason=reason)


def _ask(reason: str) -> PermissionDecision:
    return PermissionDecision(action="ask", reason=reason)


def _deny(reason: str) -> PermissionDecision:
    return PermissionDecision(action="deny", reason=reason)


# ═══════════════════════════════════════════════════════════════
# 默认权限策略
# ═══════════════════════════════════════════════════════════════

class DefaultPermissionPolicy(PermissionPolicy):
    """标准权限策略：规则引擎 → 模式预设 → 能力/工具特定检查 → fail-closed。

    check() 是纯函数（只读 self 的配置），不问人、无副作用。
    """

    def __init__(
        self,
        mode: str = "default",
        rules: list[PermissionRule] | None = None,
        capabilities: dict[str, ToolCapabilities] | None = None,
        plan_file_path: str | None = None,
    ):
        self._mode = mode
        self._rules = rules or []
        self._caps = capabilities or {}
        self._plan_file_path = plan_file_path

    # ── 运行期可变状态（loop 调用）──────────────────────────

    def set_mode(self, mode: str) -> None:
        self._mode = mode

    def set_plan_file(self, path: str | None) -> None:
        self._plan_file_path = path

    def _caps_for(self, tool: Tool) -> ToolCapabilities | None:
        """能力元数据：优先查表，回退读工具自身 capabilities。

        MCP 工具是 bootstrap 后注册的（create_agent 之后才 attach），
        不在构造期的 capabilities 表里；工具自身携带的能力应同样生效。
        """
        return self._caps.get(tool.name) or getattr(tool, "capabilities", None)

    # ── 主入口 ──────────────────────────────────────────────

    def check(
        self,
        tool: Tool,
        args: dict,
        mode: str | None = None,
        cwd: str | None = None,
    ) -> PermissionDecision:
        m = mode or self._mode
        self._cwd = cwd

        # ① 规则引擎：deny > ask > allow，任何模式都生效（deny 永远赢）
        rule_decision = self._match_rules(tool.name, args)
        if rule_decision is not None:
            return rule_decision

        # ② 模式预设
        if m == "bypassPermissions":
            return _allow("bypassPermissions mode")
        if m == "plan":
            return self._check_plan(tool, args, self._cwd)
        if m == "dontAsk":
            # mode=None：外层前缀已经说了是 dontAsk，理由里不用再重复模式名
            d = self._decide_default(tool, args, self._cwd, mode=None)
            if d.action == "ask":
                return _deny(f"dontAsk auto-deny: {d.reason}")
            return d
        if m == "acceptEdits":
            caps = self._caps_for(tool)
            # 非只读且非 run_shell → 自动放行（编辑类）
            if tool.name != "run_shell" and (caps is None or not caps.read_only):
                return _allow("acceptEdits auto-allow")
            # run_shell / 只读工具 → 走默认检查
            return self._decide_default(tool, args, self._cwd, mode="acceptEdits")

        # ③ default：能力 + 工具特定检查 + fail-closed
        return self._decide_default(tool, args, self._cwd)

    # ── 规则引擎 ────────────────────────────────────────────

    def _match_rules(self, tool_name: str, args: dict) -> PermissionDecision | None:
        deny_d: PermissionDecision | None = None
        ask_d: PermissionDecision | None = None
        allow_d: PermissionDecision | None = None
        for rule in self._rules:
            if rule.tool != "*" and rule.tool != tool_name:
                continue
            if not self._rule_matches(rule, tool_name, args):
                continue
            if rule.behavior == "deny":
                deny_d = _deny(f"deny rule: {rule.tool}({rule.pattern})")
            elif rule.behavior == "ask":
                ask_d = _ask(f"ask rule: {rule.tool}({rule.pattern})")
            else:
                allow_d = _allow(f"allow rule: {rule.tool}({rule.pattern})")
        # deny > ask > allow
        return deny_d or ask_d or allow_d

    def _rule_matches(self, rule: PermissionRule, tool_name: str, args: dict) -> bool:
        if rule.pattern is None:
            return True
        if tool_name == "run_shell":
            cmd = args.get("command", "")
            if rule.pattern.endswith("*"):
                return cmd.startswith(rule.pattern[:-1])
            return cmd == rule.pattern
        path = args.get("file_path") or args.get("path") or args.get("directory")
        if not path:
            return False
        if rule.pattern.endswith("*"):
            return path.startswith(rule.pattern[:-1])
        return path == rule.pattern

    # ── 模式：plan ──────────────────────────────────────────

    def _check_plan(self, tool: Tool, args: dict, cwd: str | None = None) -> PermissionDecision:
        # 只读 shell 放行（plan 需要探索；ls/cat/grep 等不算副作用）
        if tool.name == "run_shell":
            cmd = args.get("command", "")
            if _is_plan_safe_shell(cmd):
                return _allow("plan-safe read-only shell")
            return _deny(f"plan mode blocks mutating shell: {cmd[:80]}")

        caps = self._caps_for(tool)
        if caps is None or not caps.plan_safe:
            return _deny(f"plan mode blocks non-plan-safe tool: {tool.name}")
        if tool.name in ("write_file", "edit_file"):
            path = args.get("file_path", "")
            if self._plan_file_path and self._matches_plan_file(path, cwd):
                return _allow("write to plan file")
            return _deny(f"plan mode only allows writing plan file: {self._plan_file_path}")
        return _allow("plan-safe tool")

    def _matches_plan_file(self, path: str, cwd: str | None = None) -> bool:
        """归一化比较：模型常写相对路径，plan 文件路径是绝对路径。"""
        p = Path(os.path.expandvars(path)).expanduser()
        if not p.is_absolute():
            p = Path(cwd or Path.cwd()) / p
        try:
            return p.resolve() == Path(self._plan_file_path).resolve()
        except OSError:
            return False

    # ── default / 兜底决策 ──────────────────────────────────

    def _decide_default(
        self,
        tool: Tool,
        args: dict,
        cwd: str | None = None,
        mode: str | None = "default",
    ) -> PermissionDecision:
        """默认/兜底决策。mode 只用于「为什么需要 allow 规则」这句理由的措辞，
        None = 调用方已在原因前缀里说明模式（dontAsk），不再重复。"""
        caps = self._caps_for(tool)

        # 工具特定检查（危险命令 / 敏感路径 / 工作区边界）——必须先于只读放行，
        # 否则 read_file 读 ~/.ssh 这类敏感路径会被只读放行绕过（安全回归）
        d = self._tool_specific_check(tool, args, cwd)
        if d is not None:
            return d

        # 只读工具 → 自动放行
        if caps is not None and caps.read_only:
            return _allow(f"read-only tool: {tool.name}")

        # 破坏性工具 → ask
        if caps is not None and caps.is_destructive:
            return _ask(f"destructive tool: {tool.name}")

        # fail-closed：默认 ask（措辞带上真实模式：dontAsk / acceptEdits 下原来会错写成 default）
        where = f" in {mode} mode" if mode else ""
        return _ask(f"no allow rule for {tool.name}{where}")

    def _tool_specific_check(
        self, tool: Tool, args: dict, cwd: str | None = None
    ) -> PermissionDecision | None:
        if tool.name == "run_shell":
            cmd = args.get("command", "")
            if is_dangerous(cmd):
                return _ask(f"dangerous command: {cmd}")
            if is_system_modify(cmd):
                return _ask(f"system-modifying command: {cmd}")
            for path in _extract_paths_from_cmd(cmd):
                if _is_venv_tool(path):
                    continue   # 项目 venv 工具（.venv/bin/python 等）豁免
                if is_outside_workspace(path, cwd):
                    return _ask(f"outside workspace: {path}")
            return None

        # 文件类工具：敏感路径 / 工作区边界
        path = args.get("file_path") or args.get("path") or args.get("directory")
        if path:
            if is_sensitive_path(path):
                return _ask(f"sensitive path: {path}")
            # symlink 绕过：原始路径不敏感，但基于 run.cwd 解析后指向敏感文件（如 .env）→ 仍 ask
            try:
                p = Path(os.path.expandvars(path)).expanduser()
                if not p.is_absolute():
                    p = Path(cwd or Path.cwd()) / p
                resolved = str(p.resolve())
                if resolved != path and is_sensitive_path(resolved):
                    return _ask(f"sensitive path (resolved): {resolved}")
            except Exception:
                pass
            if is_outside_workspace(path, cwd):
                return _ask(f"outside workspace: {path}")
        return None
