"""runner —— 单任务评估：临时副本 → headless agent 改代码 → 跑测试 → 记录。

复用现有 harness：create_agent + AutoApproveHandler + NullPresenter + StatsHook。
模型用真实 OpenAI 兼容（OpenAIModelProvider）；测试可注入 MockModel。
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.bootstrap.system_prompt import DEFAULT_SYSTEM_PROMPT
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.loader import load_app_config
from mini_claude.config.run import RunConfig, run_config_from_app
from mini_claude.config.specs import AppConfig
from mini_claude.core.run import Run
from mini_claude.models.mock import MockModel
from mini_claude.observability.stats import StatsHook, StatsLedger
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter

from .scenarios import TaskInfo, test_command


@dataclass
class TaskResult:
    task: str
    passed: bool
    seconds: float
    tokens: int = 0
    error: str = ""
    run_id: str = ""


def copy_task(task: TaskInfo, dest: Path) -> Path:
    """复制任务到隔离工作区：只保留骨架 + 测试，排除 .meta（含参考答案）和 .docs。"""
    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in (".meta", ".docs", ".git")}
    shutil.copytree(task.task_dir, dest, ignore=_ignore)
    return dest


def eval_run_config(app: AppConfig | None, *, max_turns: int) -> RunConfig:
    """评测用的 `RunConfig` —— 与交互同一套配置口径（见 `run_config_from_app`）。

    `app=None` 表示测试注入 MockModel（不读配置）→ 退回默认值。
    `[retry]` 以前在评测里是静默失效的：60s 的重试预算会把 provider 抖动的题直接
    判死（实测 34 题里 5 题栽在这上面），分数被低估却看不出原因。
    """
    base = run_config_from_app(app) if app is not None else RunConfig()
    return replace(base, max_turns=max_turns)


async def run_task(
    task: TaskInfo,
    *,
    model=None,               # None → 真实 OpenAI 兼容；测试注入 MockModel
    max_turns: int = 30,
    work_root: str | None = None,
) -> TaskResult:
    """跑单个任务。返回 pass/fail + 用时 + tokens。"""
    started = time.monotonic()

    # ① 临时副本（隔离；排除 .meta 参考答案 / .docs 说明）
    work = Path(tempfile.mkdtemp(prefix="eval-", dir=work_root)) / task.name
    copy_task(task, work)

    # ② headless agent
    # model=None → 真实 OpenAI 兼容（读 ~/.mini_claude/config.toml）
    # model=MockModel → 测试注入，config.model.name 只是记账标签（不触发读配置）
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
    # ledger 放临时目录（避免写 ~/.mini_claude，容器/沙箱内也可写）
    ledger = StatsLedger(
        path=Path(tempfile.mkdtemp(prefix="eval-stats-", dir=work_root)) / "s.jsonl",
        launch_id=f"eval-{uuid.uuid4().hex[:8]}",
    )
    hooks = [StatsHook(ledger, model=config.model.name)]
    loop = create_agent(
        config=config,
        run_config=run_config,
        approval=AutoApproveHandler(),
        presenter=NullPresenter(),
        hooks=hooks,
        model=model,
    )

    # ③ 跑
    from mini_claude.eval.scenarios import task_prompt
    prompt = task_prompt(task)
    run = Run(run_id=uuid.uuid4().hex[:12], task=task.name, cwd=work)
    try:
        await loop.run(run, prompt, config.system_prompt, run_config=run_config)
    except Exception as e:
        shutil.rmtree(work, ignore_errors=True)
        return TaskResult(task=task.name, passed=False, seconds=time.monotonic() - started,
                          tokens=ledger.summary()["total_tokens"], error=f"agent error: {e}",
                          run_id=run.run_id)

    # ④ 验证：跑任务测试
    cmd = test_command(task)
    try:
        proc = subprocess.run(
            cmd, shell=True, cwd=str(work),
            capture_output=True, text=True, timeout=120,
            env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        passed = proc.returncode == 0
        err = "" if passed else (proc.stdout or proc.stderr or "")[-500:]
    except subprocess.TimeoutExpired:
        passed = False
        err = "test timeout"

    shutil.rmtree(work, ignore_errors=True)
    return TaskResult(
        task=task.name, passed=passed,
        seconds=round(time.monotonic() - started, 2),
        tokens=ledger.summary()["total_tokens"],
        error=err, run_id=run.run_id,
    )
