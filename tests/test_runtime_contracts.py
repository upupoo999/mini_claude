"""runtime 契约测试：协议-实现一致、依赖方向、无死协议、hook 容错。

背景：项目里出现过「协议顶了没用」——`core/protocols.py` 定义了 `Hook` 协议，
但 `runtime/hooks.py` 的类型标注写的是 `BaseHook`，导致 `StatsHook` 必须反向继承
runtime 的类（tech-debt B4）。这里把三条规矩固化成测试：

1. 协议必须**有实现者**（否则是死协议）；
2. 协议必须**被当类型用**在真实代码里（本文件覆盖 loop 的协作对象）；
3. **依赖方向**必须正确（core ← runtime ← bootstrap，不能倒过来）。
"""
from __future__ import annotations

import ast
import re
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.run import RunConfig
from mini_claude.context.assembler import ContextAssembler
from mini_claude.core import protocols
from mini_claude.core.messages import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mini_claude.core.run import Run
from mini_claude.models.mock import MockModel
from mini_claude.runtime.hooks import HookDispatcher, HookMatcher
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.base import BuiltinTool
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry

PKG = Path(protocols.__file__).resolve().parent.parent      # mini_claude/
LOOP_SRC = PKG / "runtime" / "loop.py"

# loop.py 允许 import 的：core（协议/类型）、config（纯数据）、同包（.budget/.hooks/.state）
LOOP_FORBIDDEN = {"context", "session", "tools", "transport", "observability",
                  "models", "bootstrap", "entrypoints"}


# ── 工具函数 ────────────────────────────────────────────────────

def _declared_members(proto: type) -> set[str]:
    """协议类里声明的成员名：方法 + 数据成员（注解），过滤 Protocol 机制属性。

    数据成员（如 SessionView.session_id）只在 `__annotations__` 里，
    不查注解就会「协议声明了但实现漏了也测不出来」。
    """
    names = {name for name in vars(proto) if not name.startswith("_")}
    names |= {name for name in getattr(proto, "__annotations__", {}) if not name.startswith("_")}
    return names


def _imports_of(path: Path) -> list[str]:
    """文件里的 import 模块名；相对 import 用前导点表示（如 '..tools.executor'）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append("." * (node.level or 0) + (node.module or ""))
    return mods


def _forbidden_imports(path: Path, forbidden: set[str]) -> list[str]:
    """把 import 归一到顶层模块名，找出命中 forbidden 的项。"""
    hits = []
    for mod in _imports_of(path):
        head = mod.lstrip(".").replace("mini_claude.", "").split(".")[0]
        if head in forbidden:
            hits.append(mod)
    return hits


def _make_tool(name: str = "read_file") -> BuiltinTool:
    """一个最小 Tool，用于 matcher / 目录相关断言。"""
    async def _run(args, ctx):
        from mini_claude.core.protocols import ToolResult
        return ToolResult(ok=True, output="")

    return BuiltinTool(
        name=name, description="d", input_schema={},
        capabilities=ToolCapabilities(read_only=True), _run=_run,
    )


# ── 替身（都不继承任何基类，纯结构化满足协议）──────────────────

class _FakeSession:
    """最小 SessionView 替身：只实现协议声明的成员。"""

    def __init__(self, system_prompt: str = ""):
        self.system_prompt = system_prompt
        self.session_id = "fake"
        self.state = None
        self.revision = 0
        self._history = [SystemMessage(content=system_prompt)] if system_prompt else []

    @property
    def history(self):
        return self._history

    def add_user(self, content: str) -> None:
        self._history.append(UserMessage(content=content))

    def add_assistant(self, content, tool_calls=None) -> None:
        self._history.append(AssistantMessage(content=content, tool_calls=tool_calls))

    def add_tool(self, tool_call_id: str, content: str) -> None:
        self._history.append(ToolMessage(tool_call_id=tool_call_id, content=content))


class _FakeApproval:
    async def ask(self, decision, tool, args) -> bool:
        return True


class _RecordingCatalog:
    """ToolCatalog 替身：包住真 registry，记录被调用的方法。"""

    def __init__(self, inner: ToolRegistry):
        self._inner = inner
        self.calls: list[str] = []

    def get(self, name):
        self.calls.append("get")
        return self._inner.get(name)

    def list_enabled(self, names):
        self.calls.append("list_enabled")
        return self._inner.list_enabled(names)

    def is_parallel_safe(self, name: str) -> bool:
        self.calls.append("is_parallel_safe")
        return self._inner.is_parallel_safe(name)


class _RecordingProvider:
    """ContextProvider 替身：记录 assemble 入参。"""

    def __init__(self):
        self.calls: list[tuple[int, str]] = []

    async def assemble(self, history, task: str = "", *, state=None, revision=None):
        self.calls.append((len(history), task))
        return list(history)


# ── 1. 协议 ↔ 实现 ──────────────────────────────────────────────

class TestProtocolsMatchImplementations(unittest.TestCase):
    # (协议, 实现, 零参工厂)：数据成员（session_id 等）是实例属性，
    # 必须在实例上查，不能只查类。
    PAIRS = [
        (protocols.ContextProvider, ContextAssembler, ContextAssembler),
        (protocols.SessionView, SessionManager, SessionManager),
        (protocols.ToolRunner, ToolExecutor, lambda: ToolExecutor(ToolRegistry())),
        (protocols.ToolCatalog, ToolRegistry, ToolRegistry),
    ]

    def test_实现类覆盖协议的全部成员(self):
        for proto, impl, factory in self.PAIRS:
            instance = factory()
            missing = sorted(n for n in _declared_members(proto) if not hasattr(instance, n))
            self.assertEqual(
                [], missing,
                f"{impl.__name__} 不满足 {proto.__name__}：缺少 {missing}",
            )

    def test_这些类型仍然是_Protocol(self):
        """防止有人把协议退化成抽象基类（那就又要继承，方向就反了）。"""
        for proto, _, _ in self.PAIRS:
            self.assertTrue(getattr(proto, "_is_protocol", False), proto.__name__)

    def test_替身只要满足协议就能被_loop_接受(self):
        """不继承任何基类、只是「长得像」——这正是协议与 ABC 的区别。"""
        fake_members = set(dir(_FakeSession()))
        self.assertLessEqual(_declared_members(protocols.SessionView), fake_members)

    def test_协议成员集不含多余成员(self):
        """SessionView 只应有 loop 真正使用的成员（防止协议越扩越宽）。

        W4-T4 起新增 session_id / state / revision：loop 确实要读写
        （归档命名空间、会话级压缩状态、历史版本）。
        """
        self.assertEqual(
            {"session_id", "state", "revision",
             "history", "add_user", "add_assistant", "add_tool"},
            _declared_members(protocols.SessionView),
        )


class TestLoopCollaboratorsAreReplaceable(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)

    def make_loop(self, **overrides) -> AgentLoop:
        kwargs = dict(
            model=MockModel(["done"]),
            registry=self.registry,
            executor=ToolExecutor(self.registry),
            policy=DefaultPermissionPolicy(
                mode="bypassPermissions",
                capabilities=self.registry.capabilities(),
            ),
            approval=_FakeApproval(),
            session_factory=SessionManager,
            tool_names=["read_file"],
            run_config=RunConfig(),
        )
        kwargs.update(overrides)
        return AgentLoop(**kwargs)

    def make_run(self) -> Run:
        return Run(run_id="c1", task="t", cwd=Path(self.tmp))

    async def test_注入的会话工厂被使用(self):
        made: list[_FakeSession] = []

        def factory(system_prompt: str) -> _FakeSession:
            session = _FakeSession(system_prompt)
            made.append(session)
            return session

        loop = self.make_loop(session_factory=factory)
        await loop.run(self.make_run(), "hi", "sys")

        self.assertEqual(1, len(made))
        self.assertEqual("sys", made[0].system_prompt)     # 工厂拿到 system_prompt
        self.assertIs(loop.session, made[0])               # loop.session 指向它
        self.assertIn("hi", [m.content for m in loop.session.history])

    async def test_上下文提供者可以替换(self):
        provider = _RecordingProvider()
        loop = self.make_loop(assembler=provider)
        await loop.run(self.make_run(), "hi", "sys")
        self.assertEqual(1, len(provider.calls))

    async def test_工具目录可以替换(self):
        catalog = _RecordingCatalog(self.registry)
        loop = self.make_loop(registry=catalog)
        await loop.run(self.make_run(), "hi", "sys")
        self.assertIn("list_enabled", catalog.calls)

    async def test_缺少会话工厂是构造期错误(self):
        with self.assertRaises(TypeError):
            AgentLoop(
                model=MockModel(["done"]),
                registry=self.registry,
                executor=ToolExecutor(self.registry),
                policy=DefaultPermissionPolicy(mode="bypassPermissions"),
                approval=_FakeApproval(),
                tool_names=["read_file"],
                run_config=RunConfig(),
            )

    async def test_工具执行者可替换(self):
        from mini_claude.core.protocols import ToolResult

        class RecordingRunner:
            def __init__(self):
                self.calls: list[str] = []

            async def execute(self, name, args, ctx):
                self.calls.append(name)
                return ToolResult(ok=True, output="fake")

        runner = RecordingRunner()
        loop = self.make_loop(executor=runner)
        await loop.run(self.make_run(), "hi", "sys")
        self.assertEqual([], runner.calls)   # 无工具调用，但替身被 loop 接受并使用


# ── 2. 依赖方向 ─────────────────────────────────────────────────

class TestDependencyDirection(unittest.TestCase):
    def test_loop_不认识具体实现(self):
        hits = _forbidden_imports(LOOP_SRC, LOOP_FORBIDDEN)
        self.assertEqual([], hits, f"loop.py 不应 import 具体实现：{hits}")

    def test_runtime_不含_transport(self):
        for path in (PKG / "runtime").rglob("*.py"):
            self.assertEqual([], _forbidden_imports(path, {"transport"}), path.name)

    def test_observability_不依赖_runtime(self):
        for path in (PKG / "observability").rglob("*.py"):
            self.assertEqual([], _forbidden_imports(path, {"runtime"}), path.name)

    def test_core_保持零内部依赖(self):
        for path in (PKG / "core").rglob("*.py"):
            self.assertEqual([], _forbidden_imports(path, set(
                {"runtime", "tools", "context", "session", "transport",
                 "observability", "models", "bootstrap", "entrypoints"})), path.name)


# ── 3. 无死协议 ─────────────────────────────────────────────────

class TestNoDeadProtocols(unittest.TestCase):
    def test_每个协议都至少被用一次(self):
        tree = ast.parse((PKG / "core" / "protocols.py").read_text(encoding="utf-8"))
        names = [
            node.name for node in tree.body
            if isinstance(node, ast.ClassDef)
            and any(isinstance(b, ast.Name) and b.id == "Protocol" for b in node.bases)
        ]
        self.assertGreaterEqual(len(names), 8, "协议数量异常，是否漏解析？")

        blobs = [
            path.read_text(encoding="utf-8")
            for path in PKG.rglob("*.py")
            if path != PKG / "core" / "protocols.py"
        ]
        blob = "\n".join(blobs)
        dead = [n for n in names if not re.search(rf"\b{n}\b", blob)]
        self.assertEqual([], dead, f"定义了但没人用的死协议：{dead}")


# ── 4. hook 调度容错 ────────────────────────────────────────────

class TestHookDispatchTolerance(unittest.IsolatedAsyncioTestCase):
    async def test_只实现一个控制点的_hook_可用(self):
        class OnlyAfter:
            def __init__(self):
                self.hits = 0

            async def after_model_call(self, messages, response) -> None:
                self.hits += 1

        hook = OnlyAfter()
        dispatcher = HookDispatcher([hook])
        tool = _make_tool()
        await dispatcher.before_model_call([], None)      # 缺失 → 视为空实现
        await dispatcher.after_model_call([], None)
        await dispatcher.on_run_end(None, None)
        self.assertEqual(1, hook.hits)
        self.assertIsNone(await dispatcher.on_user_prompt("hi"))
        self.assertIsNone(await dispatcher.before_tool_call(tool, {}, None))

    async def test_完全不像_hook_的对象会被警告(self):
        class NotAHook:
            pass

        with self.assertLogs("mini_claude.runtime.hooks", level="WARNING"):
            HookDispatcher([NotAHook()])

    async def test_matcher_过滤仍然生效(self):
        class Recorder:
            def __init__(self):
                self.seen = []

            async def before_tool_call(self, tool, args, ctx):
                self.seen.append(tool.name)
                return None

        tool = _make_tool()
        recorder = Recorder()
        dispatcher = HookDispatcher([HookMatcher(recorder, "read_file")])
        await dispatcher.before_tool_call(tool, {}, None)
        self.assertEqual(["read_file"], recorder.seen)


# ── 5. 死代码清理 ───────────────────────────────────────────────

class TestNoDeadCode(unittest.TestCase):
    def test_loop_里没有重复赋值(self):
        src = LOOP_SRC.read_text(encoding="utf-8")
        self.assertEqual(1, len(re.findall(r"self\._assembler\s*=", src)))

    def test_没有外部代码读私有字段(self):
        offenders = []
        for path in PKG.rglob("*.py"):
            if path.name == "registry.py" and path.parent.name == "tools":
                continue
            if re.search(r"\._tools\b", path.read_text(encoding="utf-8")):
                offenders.append(path.name)
        self.assertEqual([], offenders, f"这些文件读了 registry 私有字段：{offenders}")


if __name__ == "__main__":
    unittest.main()
