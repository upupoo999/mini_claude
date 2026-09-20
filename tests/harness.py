"""测试夹具 —— 公共桩的唯一出处（被多个文件用到的那种）。

为什么有它：同一个栈（内置工具 + `bypassPermissions` + 自动批准 + `SessionManager`）
在十几个测试文件里各写了一遍 `setUp` / `make_loop`。代价不只是行数：
- 改一次构造签名要动十几处；
- 各文件手里的 `CAPS` 会慢慢漂移（谁改了 `concurrency_safe` 不再有人发现）。

收进来的判据是**被两个以上文件用到的**东西；只在一个文件里出现的桩
（`_SpyExecutor` / `_SlowThenDoneModel` 之类）留在原文件，别把这里变成杂物间。

用法：
    from tests.harness import CAPS, TOOL_NAMES, AutoApprove, make_loop
    loop = make_loop(MockModel(["done"]))                # 标准栈
    loop = make_loop(model, tool_names=["read_file"])     # 覆盖任意 AgentLoop 参数

    from tests.harness import run_repl_once               # 入口层
    result = await run_repl_once(["做点事", "exit"])
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, NamedTuple
from unittest import mock

from mini_claude.config.run import RunConfig
from mini_claude.core.protocols import Delta, ModelResponse, Tool
from mini_claude.models.mock import MockModel
from mini_claude.runtime.hooks import HookDispatcher
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry

#: 测试里最常用的一批工具（名字与真实内置工具一致）
TOOL_NAMES = ["read_file", "write_file", "edit_file", "run_shell", "grep_search", "list_files"]

#: 每个工具的能力取值，与 `tools/builtin/*` 声明的一致（除了 `concurrency_safe` 见下）
_CAPS_TABLE: dict[str, ToolCapabilities] = {
    "read_file": ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
    "grep_search": ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
    "list_files": ToolCapabilities(read_only=True, plan_safe=True, concurrency_safe=True),
    "write_file": ToolCapabilities(plan_safe=True),
    "edit_file": ToolCapabilities(plan_safe=True),
    "run_shell": ToolCapabilities(),
}


def caps(*names: str, concurrent: bool = False) -> dict[str, ToolCapabilities]:
    """按名字取一份能力表。

    `concurrent=False`（默认）会把只读工具的 `concurrency_safe` 关掉：
    大多数用例要的是**确定的执行顺序**，真并行的语义由专门的文件测。
    """
    out = {}
    for n in names:
        # 没登记过的工具（测试自造的桩）按最保守的能力：非只读、不可并发
        c = _CAPS_TABLE.get(n, ToolCapabilities())
        if not concurrent and c.concurrency_safe:
            c = ToolCapabilities(read_only=c.read_only, plan_safe=c.plan_safe)
        out[n] = c
    return out


#: 标准 6 件套（非并发版）—— 与旧测试文件里的 `CAPS` 逐字等价
CAPS = caps(*TOOL_NAMES)


class AutoApprove:
    """永远批准。`think` 模拟"人在思考"（异步等待，事件循环仍在转）。"""

    def __init__(self, *, allow: bool = True, think: float = 0.0) -> None:
        self.allow = allow
        self.think = think
        self.calls = 0
        self.last_note = ""

    async def ask(self, decision, tool, args) -> bool:
        self.calls += 1
        if self.think:
            await asyncio.sleep(self.think)
        return self.allow


class RecordingModel(MockModel):
    """MockModel + 记录每次调用收到的消息（验证注入 / nag / 提醒）。

    只覆写 `stream`：`MockModel.complete` 本来就转调 `self.stream`，
    所以这样两种调用路径（有/无 `delta_sink`）都能记到。
    """

    def __init__(self, script: list[Any]):
        super().__init__(script)
        self.seen_messages: list[list[Any]] = []

    async def stream(
        self,
        messages: list[Any],
        tools: list[Tool] | None = None,
        on_delta: Callable[[Delta], None] | None = None,
    ) -> ModelResponse:
        self.seen_messages.append(list(messages))
        return await super().stream(messages, tools, on_delta)

    def users(self, index: int = -1) -> list[str]:
        """第 index 次调用看到的用户消息内容（默认最后一次）。"""
        from mini_claude.core.messages import UserMessage
        return [m.content for m in self.seen_messages[index] if isinstance(m, UserMessage)]


class HangingModel:
    """永远不返回（模拟模型调用挂死 / 被中断）。"""

    async def complete(self, messages, tools=None):
        await asyncio.sleep(3600)

    async def stream(self, messages, tools=None, on_delta=None):
        await asyncio.sleep(3600)


def builtin_registry(*extra: Any) -> ToolRegistry:
    """注册了内置工具的 registry（可再挂额外工具）。"""
    registry = ToolRegistry()
    register_builtin_tools(registry)
    for tool in extra:
        registry.register(tool)
    return registry


def make_loop(
    model,
    *,
    registry: ToolRegistry | None = None,
    executor: Any = None,
    tool_names: list[str] | None = None,
    mode: str = "bypassPermissions",
    rules: Any = None,
    capabilities: dict[str, ToolCapabilities] | None = None,
    approval: Any = None,
    hooks: Any = None,
    session_factory: Any = None,
    run_config: RunConfig | None = None,
    **loop_kwargs: Any,
) -> AgentLoop:
    """标准测试栈：内置工具 + 命名参数 + 自动批准，其余参数按需覆盖。

    `hooks` 收列表或 `HookDispatcher`（两种写法在各文件里都有，统一在这里转）。
    其余 `**loop_kwargs` 原样传给 `AgentLoop`（`delta_sink` / `event_sink` / `assembler` 等）。
    """
    registry = registry or builtin_registry()
    if tool_names is None:
        tool_names = TOOL_NAMES
    if capabilities is None:
        capabilities = caps(*tool_names)
    if hooks is not None and not isinstance(hooks, HookDispatcher):
        hooks = HookDispatcher(hooks)
    return AgentLoop(
        model=model,
        registry=registry,
        executor=executor or ToolExecutor(registry),
        policy=DefaultPermissionPolicy(mode=mode, rules=rules, capabilities=capabilities),
        approval=approval if approval is not None else AutoApprove(),
        session_factory=session_factory or SessionManager,
        tool_names=list(tool_names),
        run_config=run_config or RunConfig(),
        hooks=hooks,
        **loop_kwargs,
    )


# ── 入口层（REPL）─────────────────────────────────────────────
# 把 `entrypoints/repl.py` 跑一遍要把终端交互全部打桩（输入、TTY 判定、落盘、
# 三处 console）—— 这段脚手架在四个用例里各写了一遍，接口还各不相同。


class ReplRun(NamedTuple):
    """一次 `run_repl` 的结果。"""

    tasks: list[str]        #: 被真正发起的轮次（按顺序）
    printed: list[str]      #: 期间打印出来的行（三个 console 的并集）
    saved: Any              #: `save_session` 的替身（`saved.called` / `saved.call_count`）
    session: Any            #: 跑完之后的会话（`loop.session`）


async def run_repl_once(answers, *, tty: bool = False, on_run: Any = None) -> ReplRun:
    """把 REPL 主循环跑一遍，喂入 `answers` 当作逐次的用户输入。

    - 元素是异常**类型**时抛出它（模拟 Ctrl+C / Ctrl+D）；
    - 输入耗尽 = EOF：`tty=False`（默认，= 测试进程真实的样子）时 REPL 直接结束。
      要用 `tty=True` 就得保证 `answers` 以 `exit` / Ctrl+C 收尾，否则 EOF 会空转。
    - `on_run(loop, task, session)` 决定"这一轮怎么结束"（正常 / 中止 / 取消）；
      不给就是正常一轮：记账 + 写进会话历史。

    所有打印都被截流进 `ReplRun.printed`，**不会漏到真 stdout**：repl / ui / commands
    三个模块共用同一个 `Console` 实例（`ui._console`），patch 它的 `print` 三边一起静音；
    启动 logo 另外单独打桩（不然会走 pyfiglet 往真终端画大字）。
    """
    from mini_claude.entrypoints import repl, ui

    tasks: list[str] = []
    printed: list[str] = []

    class _Loop:
        #: repl 启动 banner / 状态栏要读的几个属性
        model_name = "mock"
        permission_mode = "default"
        _policy = None
        stats_ledger = None

        def __init__(self) -> None:
            self.session = SessionManager("")

        async def run(self, run, task, prompt, session=None, run_config=None):
            tasks.append(task)      # 先记账：中止/取消的轮次也算"发起过"
            if on_run is not None:
                return await on_run(self, task, session)
            self.session.add_user(task)

    queue = iter(answers)

    def fake_input(_prompt=""):
        try:
            nxt = next(queue)
        except StopIteration:
            raise EOFError
        if isinstance(nxt, type) and issubclass(nxt, BaseException):
            raise nxt
        return nxt

    loop = _Loop()
    with mock.patch.object(repl, "_HAS_PT", False), \
         mock.patch.object(repl, "_stdin_is_tty", return_value=tty), \
         mock.patch.object(ui, "render_logo"), \
         mock.patch.object(ui._console, "print",
                           side_effect=lambda *a, **k: printed.append(str(a[0]) if a else "")), \
         mock.patch.object(repl, "save_session") as saved, \
         mock.patch.object(repl, "load_session_data", return_value=None), \
         mock.patch("builtins.input", side_effect=fake_input):
        await repl.run_repl(loop, "sys")

    return ReplRun(tasks, printed, saved, loop.session)
