"""runner —— 单 SWE 实例：checkout repo → headless agent 修 issue → git diff 收 patch。

预测格式（对齐 swebench）：{"instance_id": ..., "model_patch": <git diff>}
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.bootstrap.system_prompt import DEFAULT_SYSTEM_PROMPT
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.loader import load_app_config
from mini_claude.eval.runner import eval_run_config
from mini_claude.core.run import Run
from mini_claude.observability.stats import StatsHook, StatsLedger
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter

GITHUB = "https://github.com/{repo}.git"


class _ProgressPresenter:
    """eval 进度：每轮模型调用 + 当前工具，写到 stderr（不污染结果）。"""

    def __init__(self) -> None:
        self._turn = 0

    def __call__(self, event) -> None:
        import sys
        from mini_claude.core.events import ModelCallCompleted, ToolCallStarted
        if isinstance(event, ModelCallCompleted):
            self._turn += 1
            print(f"  [swe] 第 {self._turn} 轮模型调用", file=sys.stderr, flush=True)
        elif isinstance(event, ToolCallStarted):
            brief = ""
            for k in ("file_path", "command", "pattern"):
                if k in event.args:
                    brief = f"{k}={str(event.args[k])[:60]}"
                    break
            print(f"  [swe]   -> {event.name} {brief}", file=sys.stderr, flush=True)


def checkout_repo(repo: str, base_commit: str, cache_dir: Path) -> Path:
    """克隆（按 repo 缓存）并 checkout 到 base_commit，返回仓库目录。"""
    # 容器内跑时，挂载的宿主克隆会被 git safe.directory 校验拦截（root vs 宿主用户）
    subprocess.run(["git", "config", "--global", "--add", "safe.directory", "*"],
                   capture_output=True)
    repo_dir = cache_dir / repo.replace("/", "__")
    if not (repo_dir / ".git").is_dir():
        subprocess.run(["git", "clone", "--quiet", GITHUB.format(repo=repo), str(repo_dir)],
                       check=True, capture_output=True)
    # 重置脏状态 + checkout
    subprocess.run(["git", "checkout", "--", "."], cwd=repo_dir, capture_output=True)
    subprocess.run(["git", "clean", "-fd"], cwd=repo_dir, capture_output=True)
    subprocess.run(["git", "checkout", "--quiet", base_commit], cwd=repo_dir, check=True)
    return repo_dir


def collect_patch(repo_dir: Path) -> str:
    """agent 改完后收集 git diff（未提交的工作区改动）。"""
    r = subprocess.run(["git", "diff"], cwd=repo_dir, capture_output=True, text=True)
    return r.stdout.strip()


def strip_test_changes(patch: str, test_patch: str) -> str:
    """剥离与官方 test_patch 冲突的改动（SWE 评估会应用官方测试，冲突会失败）。

    保留所有不动测试文件的 hunk；test_patch 涉及的测试文件全部剔除。
    """
    if not test_patch:
        return patch
    tp_files = set(re.findall(r"^diff --git a/(\S+) b/", test_patch, re.M))
    if not tp_files:
        return patch
    sections = re.split(r"(?m)(?=^diff --git )", patch)
    keep = []
    for sec in sections:
        if not sec.strip():
            continue
        m = re.match(r"^diff --git a/(\S+) b/", sec, re.M)
        if m and m.group(1) in tp_files:
            continue   # 冲突文件：丢弃该 hunk
        keep.append(sec)
    return "".join(keep).strip()


async def run_swe_instance(
    instance: dict,
    cache_dir: Path,
    *,
    model=None,
    max_turns: int = 40,
) -> dict:
    """跑一个实例，返回预测 {instance_id, model_patch} + 元信息。"""
    instance_id = instance["instance_id"]
    problem = instance["problem_statement"]
    started = time.monotonic()

    import sys
    print(f"[swe] {instance_id}: 克隆/checkout {instance['repo']}@{instance['base_commit'][:8]}...",
          file=sys.stderr, flush=True)
    repo_dir = checkout_repo(instance["repo"], instance["base_commit"], cache_dir)
    print(f"[swe] {instance_id}: 仓库就绪，agent 开始修复...", file=sys.stderr, flush=True)

    app = load_app_config() if model is None else None
    model_config = (
        app.model if app is not None
        else ModelConfig(name=getattr(model, "name", "mock"))
    )
    run_config = eval_run_config(app, max_turns=max_turns)
    config = AgentConfig(
        model=model_config,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        tools=["read_file", "write_file", "edit_file", "run_shell", "grep_search",
               "list_files", "read_skill"],
        permission_mode="bypassPermissions",   # 容器内隔离，放行编辑
    )
    ledger = StatsLedger(path=Path(tempfile.mkdtemp(prefix="swe-stats-")) / "s.jsonl",
                         launch_id=f"swe-{uuid.uuid4().hex[:8]}")
    loop = create_agent(
        config=config,
        run_config=run_config,
        approval=AutoApproveHandler(),
        presenter=_ProgressPresenter(),
        hooks=[StatsHook(ledger, model=config.model.name)],
        model=model,
    )

    prompt = (
        f"# GitHub Issue\n{problem}\n\n"
        "在仓库中定位并修复这个 issue。要求：\n"
        "- 先 grep/读定位根因，做最小修改\n"
        "- 不要大范围探索、不要读无关文件\n"
        "- 不要运行完整测试套件（评估阶段会跑）；如需验证，只跑与修改直接相关的单个测试\n"
        "- 不要修改测试文件（评估阶段会应用官方测试）；只改源代码\n"
        "- 直接编辑文件完成修复，不要只给方案"
    )
    run = Run(run_id=uuid.uuid4().hex[:12], task=instance_id, cwd=repo_dir)
    try:
        await loop.run(run, prompt, config.system_prompt,
                       run_config=run_config)
    except Exception as e:
        patch = strip_test_changes(collect_patch(repo_dir), instance.get("test_patch", ""))
        await _close_model(loop)
        return {
            "instance_id": instance_id,
            "model_patch": patch,
            "seconds": round(time.monotonic() - started, 2),
            "tokens": ledger.summary()["total_tokens"],
            "error": f"agent error: {e}",
        }
    await _close_model(loop)

    patch = strip_test_changes(collect_patch(repo_dir), instance.get("test_patch", ""))
    import sys
    print(f"[swe] {instance_id}: patch {len(patch)} 字符，完成",
          file=sys.stderr, flush=True)
    return {
        "instance_id": instance_id,
        "model_patch": patch,
        "seconds": round(time.monotonic() - started, 2),
        "tokens": ledger.summary()["total_tokens"],
    }


async def _close_model(loop) -> None:
    mp = getattr(loop, "_model", None)
    if mp is not None and hasattr(mp, "close"):
        try:
            await mp.close()
        except Exception:
            pass
