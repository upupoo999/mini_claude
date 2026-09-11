"""config/migrate —— 全局目录改名（`~/.mini-claude` → `~/.mini_claude`）的搬运。

背景：W1 起全局目录统一为 `.mini_claude`（下划线）。本机旧目录里还有真实数据，
既不能让它凭空“消失”，也不能悄悄删除。

策略（保守、可重复执行）：
- **逐项补缺**：新目录里没有、旧目录里才有的项才复制；新目录已有同名 → 跳过，绝不覆盖。
- **只搬代码会用到的项**：`projects` / `runs` / `stats` / `skills` / `settings.json` / `CLAUDE.md`。
  旧目录里 5 月遗留的 `history`、`memory/`、`plans/`、`sessions/` 已无代码引用，不搬（也不删）。
- **旧目录原样保留**：不移动、不删除；要清理由用户自己决定。

触发时机：由入口显式调用（`entrypoints/cli.run_cli`），不在 import 时执行。
"""
from __future__ import annotations

import shutil

from mini_claude.config.paths import DEFAULT as DEFAULT_PATHS, StoragePaths, ensure_dir

#: 需要搬运的项（相对路径名）。目录用 copytree，文件用 copy2。
MIGRATE_ENTRIES = (
    "projects",      # 会话 / 检查点（按工作区 hash 分目录）
    "runs",          # 运行轨迹 JSONL
    "stats",         # token 记账
    "skills",        # 用户级技能
    "settings.json", # 用户级权限规则
    "CLAUDE.md",     # 用户级全局指令
)


def migrate_legacy_root(paths: StoragePaths | None = None) -> list[str]:
    """把旧全局目录里缺失的项补到新全局目录，返回本次复制的项名。

    幂等：复制过的项第二次运行会被“新目录已有”判定跳过。
    旧目录不存在时直接返回空列表。
    """
    paths = paths or DEFAULT_PATHS
    legacy = paths.legacy_root
    if not legacy.is_dir():
        return []

    copied: list[str] = []
    for name in MIGRATE_ENTRIES:
        src = legacy / name
        dst = paths.root / name
        if not src.exists() or dst.exists():
            continue
        ensure_dir(paths.root)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        copied.append(name)
    return copied
