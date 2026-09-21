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
from mini_claude.context.memory import MemorySource, append_memory
from mini_claude.context.state import CompressionState
from mini_claude.context.summarizer import LLMSummarizer
from mini_claude.context.todo_inject import TodoSnapshotInjector
from mini_claude.core.protocols import ApprovalHandler, Delta, ModelProvider
from mini_claude.core.todos import TodoBoard
from mini_claude.models.openai import OpenAIModelProvider
from mini_claude.models.retry import RetryingModelProvider
from mini_claude.runtime.hooks import BaseHook, HookDispatcher
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.builtin.skill import SkillLibrary, make_read_skill_tool
from mini_claude.execution import ExecutionEnv
from mini_claude.tools.checkpoint import CheckpointManager
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, PermissionRule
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
    compress_observers: list | None = None,
    registry: ToolRegistry | None = None,
) -> ContextAssembler:
    """组装上下文：CLAUDE.md / memory / skill 源 + LLM 摘要器 + 压缩后挂点。"""
    assembler = ContextAssembler(
        config=run_config,
        summarizer=LLMSummarizer(model) if model is not None else None,
        pinned_tools=_pinned_tool_names(registry),
    )
    assembler.add_source(ClaudeMdSource())            # 持久指令（A：CLAUDE.md）
    assembler.add_source(MemorySource())              # 动态偏好（B：极简 memory）
    if skill_library is not None:
        assembler.add_source(SkillSource(skill_library))  # 技能列表常驻
    for observer in compress_observers or ():
        assembler.add_compress_observer(observer)     # 压缩后重注入（W6 的 todo 等）
    return assembler


def _pinned_tool_names(registry: ToolRegistry | None) -> frozenset[str]:
    """声明了 `pinned` 的工具名（W4b：常驻状态所在的工具回合免疫压缩）。

    这里只看能力元数据，不判断具体是哪个工具 —— W6 的 todo 只要声明
    `ToolCapabilities(pinned=True)` 就自动生效，压缩层零改动。
    """
    if registry is None:
        return frozenset()
    return frozenset(
        name for name, caps in registry.capabilities().items() if caps.pinned
    )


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
    compress_observers: list | None = None,  # 压缩后挂点（CompressObserver；W6 注册 todo）
) -> AgentLoop:
    # 模型：装配**唯一**的重试点。
    # `[retry].attempts = 0` 时不包 → 行为退回"异常直通 loop"，这也是紧急回滚开关。
    # 注入的 model（测试 / 评测用的 Mock）同样会被包：装饰器对"不抛错的模型"完全透明。
    model_provider = model or OpenAIModelProvider(config.model)
    if run_config.retry_attempts > 0:
        model_provider = RetryingModelProvider(
            model_provider,
            attempts=run_config.retry_attempts,
            max_elapsed_s=run_config.retry_max_elapsed_s,
        )

    # 工具
    registry = ToolRegistry()
    # 待办投影（W6-T5）：工具往它写、loop 靠它发现变化并广播、状态栏读它。
    # 同一份实例交给两边 —— 这是"同一份状态"的接线点。
    todo_board = TodoBoard()
    register_builtin_tools(
        registry, bash_env, memory_writer=append_memory, todo_board=todo_board
    )
    skill_library = SkillLibrary(skills_dirs)

    # 压缩后重注入（W6-T6）：待办快照。板子为空时观察者什么都不补 ——
    # 所以没启用 todo_write 的装配多注册这一个也不产生任何注入。
    observers = list(compress_observers or ())
    observers.append(TodoSnapshotInjector(todo_board))
    registry.register(make_read_skill_tool(skill_library))  # Skill：内容按需

    checkpoints = CheckpointManager(
        root=Path(checkpoint_root) if checkpoint_root else None
    )
    executor = ToolExecutor(registry, checkpoints=checkpoints)

    # 权限
    policy = DefaultPermissionPolicy(
        mode=config.permission_mode,
        rules=rules or [],
        capabilities=registry.capabilities(),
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
        session_factory=SessionManager,
        tool_names=config.tools,
        run_config=run_config,
        event_sink=event_sink,
        assembler=_build_assembler(
            run_config, model_provider, skill_library, observers, registry
        ),
        # 会话级压缩状态：每会话一份（loop 在会话空闲时按需创建）
        state_factory=CompressionState,
        hooks=HookDispatcher(hooks),
        delta_sink=delta_sink,
        todo_board=todo_board,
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
        loop.add_tool(adapter)
    logger.info(
        "MCP: registered %d tool(s): %s",
        len(adapters), [a.name for a in adapters],
    )
    return adapters
