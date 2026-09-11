"""bootstrap/agent_factory —— 组装 AgentLoop（composition root）。

唯一知道具体实现的地方：OpenAIModelProvider、内置工具、DefaultPermissionPolicy 等。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from mini_claude.config.agent import AgentConfig
from mini_claude.config.run import RunConfig
from mini_claude.context.assembler import ContextAssembler
from mini_claude.context.skill_source import SkillSource
from mini_claude.context.claude_md import ClaudeMdSource
from mini_claude.context.memory import MemorySource
from mini_claude.context.summarizer import LLMSummarizer
from mini_claude.observability.stats import StatsLedger
from mini_claude.core.protocols import ApprovalHandler, Delta, ModelProvider
from mini_claude.models.openai import OpenAIModelProvider
from mini_claude.runtime.hooks import BaseHook, HookDispatcher
from mini_claude.runtime.loop import AgentLoop
from mini_claude.runtime.subagent import run_subagent
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.builtin.skill import SkillLibrary, make_read_skill_tool
from mini_claude.tools.builtin.delegate import make_delegate_task_tool
from mini_claude.execution import ExecutionEnv
from mini_claude.tools.checkpoint import CheckpointManager
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, PermissionRule, ToolCapabilities
from mini_claude.tools.mcp import (
    MCPServerConfig,
    MCPManager,
    discover_mcp_config,
    load_mcp_config,
)
from mini_claude.tools.registry import ToolRegistry
from mini_claude.transport.presenter import NullPresenter, Presenter

import logging

logger = logging.getLogger(__name__)


def _build_assembler(
    run_config: RunConfig,
    model: ModelProvider | None = None,
    skill_library: SkillLibrary | None = None,
) -> ContextAssembler:
    """组装上下文：CLAUDE.md / memory / skill 源 + LLM 摘要器。"""
    assembler = ContextAssembler(
        config=run_config,
        summarizer=LLMSummarizer(model) if model is not None else None,
    )
    assembler.add_source(ClaudeMdSource())            # 持久指令（A：CLAUDE.md）
    assembler.add_source(MemorySource())              # 动态偏好（B：极简 memory）
    if skill_library is not None:
        assembler.add_source(SkillSource(skill_library))  # 技能列表常驻
    return assembler


def _build_capabilities(registry: ToolRegistry) -> dict[str, ToolCapabilities]:
    """从注册的内置工具提取能力元数据（供权限策略读取）。"""
    caps: dict[str, ToolCapabilities] = {}
    for name, tool in registry._tools.items():
        caps[name] = tool.capabilities
    return caps


def create_agent(
    *,
    config: AgentConfig,
    run_config: RunConfig,
    approval: ApprovalHandler,
    presenter: Presenter | None = None,
    rules: list[PermissionRule] | None = None,
    model: ModelProvider | None = None,   # 测试可注入 MockModel
    hooks: list[BaseHook] | None = None,  # 生命周期钩子（PreToolUse/PostToolUse 等）
    delta_sink: Callable[[Delta], None] | None = None,  # L2 流式增量旁路（REPL 传）
    plan_file: str | None = None,  # plan 模式：允许写入的 plan 文件路径
    mcp_servers: list[MCPServerConfig] | None = None,  # 显式指定 MCP 服务器
    mcp_config_path: str | None = None,  # 指定 mcp.json；None → 自动发现 .mini_claude/mcp.json
    checkpoint_root: str | None = None,  # 覆盖检查点存储根（测试用）；None → 默认 ~/.mini_claude/projects
    skills_dirs: list[Path] | None = None,  # 覆盖技能目录（测试用）；None → 项目+用户默认
    bash_env: ExecutionEnv | None = None,  # 执行后端（默认 LocalExecEnv；L2 注入 BwrapExecEnv）
    stats_ledger: StatsLedger | None = None,  # 子 agent 记账（None → 不计）
) -> AgentLoop:
    # 模型
    model_provider = model or OpenAIModelProvider(config.model)

    # 工具
    registry = ToolRegistry()
    register_builtin_tools(registry, bash_env)
    skill_library = SkillLibrary(skills_dirs)
    registry.register(make_read_skill_tool(skill_library))  # Skill：内容按需

    # Subagent：委托只读探索（复用同一个模型，独立上下文/预算）
    async def _delegate(task, cwd, on_progress=None):
        return await run_subagent(
            model=model_provider, task=task, cwd=cwd, on_progress=on_progress,
            ledger=stats_ledger, model_name=config.model.name,
        )
    registry.register(make_delegate_task_tool(_delegate))
    checkpoints = CheckpointManager(
        root=Path(checkpoint_root) if checkpoint_root else None
    )
    executor = ToolExecutor(registry, checkpoints=checkpoints)

    # 权限
    policy = DefaultPermissionPolicy(
        mode=config.permission_mode,
        rules=rules or [],
        capabilities=_build_capabilities(registry),
    )
    if config.permission_mode == "plan" and plan_file:
        policy.set_plan_file(plan_file)

    # 呈现（事件 sink）
    event_sink: Presenter = presenter or NullPresenter()

    # MCP：解析服务器列表（显式 > 配置文件 > 自动发现），只建管理骨架不连接
    if mcp_servers is None:
        if mcp_config_path is None:
            discovered = discover_mcp_config(Path.cwd())
            mcp_config_path = str(discovered) if discovered else None
        if mcp_config_path is not None and os.path.isfile(mcp_config_path):
            try:
                mcp_servers = load_mcp_config(mcp_config_path)
            except Exception as e:
                logger.warning("MCP config %s invalid, ignored: %s", mcp_config_path, e)
                mcp_servers = []
        else:
            mcp_servers = []

    loop = AgentLoop(
        model=model_provider,
        registry=registry,
        executor=executor,
        policy=policy,
        approval=approval,
        tool_names=config.tools,
        run_config=run_config,
        event_sink=event_sink,
        assembler=_build_assembler(run_config, model_provider, skill_library),
        hooks=HookDispatcher(hooks),
        delta_sink=delta_sink,
    )
    if mcp_servers:
        loop.mcp_manager = MCPManager(mcp_servers)  # 骨架：连接在 attach_mcp_tools 时做
    loop.checkpoint_manager = checkpoints  # /undo 用
    loop.skill_library = skill_library    # /skill 命令用
    loop.model_name = config.model.name   # banner / 状态栏
    loop.permission_mode = config.permission_mode
    return loop



async def attach_mcp_tools(loop: AgentLoop) -> list:
    """连接 MCP 服务器并注册远端工具（composition root 的 async 接入点）。

    create_agent 保持同步（测试在 async 上下文里调用它），真正的 stdio
    连接放到这里、由 CLI 的 _main 在 run 之前调用一次。
    - mcp 库未安装 / 连接失败 → 记警告并跳过，不影响 agent 其他功能
    - 注册进 registry + 追加到 tool_names（模型就能看到这些工具）
    """
    manager = getattr(loop, "mcp_manager", None)
    if manager is None:
        return []
    try:
        from mini_claude.tools.mcp import build_mcp_tools
    except ImportError as e:
        logger.warning("MCP disabled (mcp python package not installed): %s", e)
        return []
    try:
        adapters = await build_mcp_tools(manager)
    except Exception as e:
        logger.warning("MCP connect failed, continuing without MCP tools: %s", e)
        return []
    for adapter in adapters:
        loop._registry.register(adapter)
        loop._tool_names.append(adapter.name)
    logger.info(
        "MCP: registered %d tool(s): %s",
        len(adapters), [a.name for a in adapters],
    )
    return adapters
