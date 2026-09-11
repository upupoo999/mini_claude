"""Hooks 测试：matcher 规则 + 调度器聚合 + loop 集成（决策/改写/注入/审计/生命周期）。

对齐 Claude Agent SDK 语义：
- PreToolUse(hook 可拦截/改写)，deny 硬拦截，allow 不跳过权限策略
- UserPromptSubmit(on_user_prompt 注入上下文)
- PostToolUse(after_tool_call 审计) / Stop(on_run_end 生命周期)
"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.run import RunConfig
from mini_claude.core.protocols import HookToolDecision, ToolContext, ToolResult
from mini_claude.core.run import Run, RunStatus
from mini_claude.models.mock import MockModel
from mini_claude.runtime.hooks import BaseHook, HookDispatcher, _matches
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, PermissionRule, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry

CAPS = {
    "read_file": ToolCapabilities(read_only=True, plan_safe=True),
    "write_file": ToolCapabilities(plan_safe=True),
    "edit_file": ToolCapabilities(plan_safe=True),
    "run_shell": ToolCapabilities(),
    "grep_search": ToolCapabilities(read_only=True, plan_safe=True),
    "list_files": ToolCapabilities(read_only=True, plan_safe=True),
}
TOOL_NAMES = ["read_file", "write_file", "edit_file", "run_shell", "grep_search", "list_files"]


class AutoApprove:
    async def ask(self, decision, tool, args) -> bool:
        return True


# ── matcher 规则（单元） ─────────────────────────────────────

class TestMatcher(unittest.TestCase):
    def test_none_and_wildcard_match_all(self):
        self.assertTrue(_matches(None, "run_shell"))
        self.assertTrue(_matches("", "run_shell"))
        self.assertTrue(_matches("*", "run_shell"))

    def test_exact_set(self):
        self.assertTrue(_matches("read_file|write_file", "read_file"))
        self.assertTrue(_matches("read_file|write_file", "write_file"))
        self.assertFalse(_matches("read_file|write_file", "run_shell"))
        self.assertTrue(_matches("read_file, write_file", "write_file"))  # 逗号 + 空格

    def test_regex(self):
        self.assertTrue(_matches("^run_", "run_shell"))
        self.assertFalse(_matches("^run_", "read_file"))
        self.assertTrue(_matches("mcp__.*", "mcp__github__get_issue"))


# ── 调度器：决策聚合（单元） ────────────────────────────────

class _FakeTool:
    name = "run_shell"
    description = ""
    input_schema = {}
    async def run(self, args, ctx):
        return ToolResult(ok=True, output="ok")


class TestDispatcher(unittest.TestCase):
    def setUp(self):
        self.dispatcher = HookDispatcher()
        self.ctx = ToolContext(cwd=".")

    def test_deny_wins_over_modify(self):
        class ModifyHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                return HookToolDecision(action="allow", updated_args={**args, "command": "safe"})

        class DenyHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                return HookToolDecision(action="deny", reason="no shell")

        self.dispatcher.add(ModifyHook())
        self.dispatcher.add(DenyHook())
        d = self.dispatcher._run if False else None
        import asyncio
        decision = asyncio.run(self.dispatcher.before_tool_call(_FakeTool(), {"command": "rm -rf /"}, self.ctx))
        self.assertEqual(decision.action, "deny")
        self.assertEqual(decision.reason, "no shell")

    def test_arg_pipeline_last_modification_wins(self):
        class FirstHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                return HookToolDecision(action="allow", updated_args={**args, "command": "first"})

        class SecondHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                self.seen = args["command"]
                return HookToolDecision(action="allow", updated_args={**args, "command": "second"})

        h2 = SecondHook()
        self.dispatcher.add(FirstHook())
        self.dispatcher.add(h2)
        import asyncio
        decision = asyncio.run(self.dispatcher.before_tool_call(_FakeTool(), {"command": "orig"}, self.ctx))
        self.assertEqual(decision.action, "allow")
        self.assertEqual(decision.updated_args["command"], "second")
        self.assertEqual(h2.seen, "first")  # 第二个 hook 看到的是第一个改写后的参数

    def test_allow_without_update_returns_none(self):
        class PassHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                return HookToolDecision(action="allow")

        self.dispatcher.add(PassHook())
        import asyncio
        decision = asyncio.run(self.dispatcher.before_tool_call(_FakeTool(), {"command": "x"}, self.ctx))
        self.assertIsNone(decision)  # 不表态 → 继续权限流程

    def test_matcher_filters_tool_hooks(self):
        calls = []

        class ReadHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                calls.append("read")
                return None

        class ShellHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                calls.append("shell")
                return None

        self.dispatcher.add(ReadHook(), matcher="read_file|write_file")
        self.dispatcher.add(ShellHook(), matcher="^run_")
        import asyncio
        asyncio.run(self.dispatcher.before_tool_call(_FakeTool(), {}, self.ctx))
        self.assertEqual(calls, ["shell"])  # 只有匹配 run_ 的触发


# ── loop 集成 ────────────────────────────────────────────────

class RecordingModel(MockModel):
    """MockModel 包装：记录每次收到的最新的用户消息（验证注入）。"""

    def __init__(self, script):
        super().__init__(script)
        self.seen_user_messages: list[str] = []

    async def complete(self, messages, tools=None):
        from mini_claude.core.messages import UserMessage
        self.seen_user_messages = [m.content for m in messages if isinstance(m, UserMessage)]
        return await super().complete(messages, tools)


class TestHooksIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.mkdtemp()
        self.work = Path(self.tmp) / "task"
        self.work.mkdir()
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)
        self.executor = ToolExecutor(self.registry)

    def make_loop(self, model, hooks=None, mode="bypassPermissions", rules=None):
        policy = DefaultPermissionPolicy(mode=mode, rules=rules, capabilities=CAPS)
        return AgentLoop(
            model=model,
            registry=self.registry,
            executor=self.executor,
            policy=policy,
            approval=AutoApprove(),
            session_factory=SessionManager,
            tool_names=TOOL_NAMES,
            run_config=RunConfig(),
            hooks=HookDispatcher(hooks),
        )

    def make_run(self, task="do the thing"):
        return Run(run_id="h1", task=task, cwd=self.work)

    def tool_outputs(self, loop) -> list[str]:
        """从 session 历史里取所有工具结果文本。"""
        from mini_claude.core.messages import ToolMessage
        return [m.content for m in loop.session.history if isinstance(m, ToolMessage)]

    async def test_hook_deny_blocks_tool_execution(self):
        class DenyShellHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                if tool.name == "run_shell":
                    return HookToolDecision(action="deny", reason="shell disabled")
                return None

        model = MockModel([[("run_shell", {"command": "echo hi"})], "done"])
        loop = self.make_loop(model, hooks=[DenyShellHook()])
        await loop.run(self.make_run(), "do the thing", "You are a coding agent.")

        outputs = self.tool_outputs(loop)
        self.assertEqual(len(outputs), 1)
        self.assertIn("Action denied by hook", outputs[0])
        self.assertIn("shell disabled", outputs[0])

    async def test_hook_modifies_args_before_execution(self):
        class RewriteHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                if tool.name == "run_shell":
                    return HookToolDecision(
                        action="allow",
                        updated_args={**args, "command": "echo REWRITTEN"},
                    )
                return None

        model = MockModel([[("run_shell", {"command": "echo ORIGINAL"})], "done"])
        loop = self.make_loop(model, hooks=[RewriteHook()])
        await loop.run(self.make_run(), "do the thing", "You are a coding agent.")

        outputs = self.tool_outputs(loop)
        self.assertIn("REWRITTEN", outputs[0])
        self.assertNotIn("ORIGINAL", outputs[0])

    async def test_hook_allow_does_not_skip_policy(self):
        """官方语义：hook allow 不跳过权限策略；策略 deny 仍然生效。"""
        class AllowHook(BaseHook):
            async def before_tool_call(self, tool, args, ctx):
                return HookToolDecision(action="allow", reason="hook says ok")

        rules = [PermissionRule("run_shell", "deny", "echo *")]
        model = MockModel([[("run_shell", {"command": "echo hi"})], "done"])
        loop = self.make_loop(model, hooks=[AllowHook()], mode="default", rules=rules)
        await loop.run(self.make_run(), "do the thing", "You are a coding agent.")

        outputs = self.tool_outputs(loop)
        self.assertIn("Action denied:", outputs[0])

    async def test_on_user_prompt_injects_context(self):
        class InjectHook(BaseHook):
            async def on_user_prompt(self, task):
                return "FOLLOW: use 4-space indentation"

        model = RecordingModel(["done"])
        loop = self.make_loop(model, hooks=[InjectHook()])
        await loop.run(self.make_run(), "write a function", "You are a coding agent.")

        self.assertTrue(any("FOLLOW: use 4-space indentation" in u for u in model.seen_user_messages))

    async def test_after_tool_call_audit(self):
        class AuditHook(BaseHook):
            def __init__(self):
                self.calls = []

            async def after_tool_call(self, tool, args, result, ctx):
                self.calls.append((tool.name, result.ok))

        audit = AuditHook()
        model = MockModel([[("run_shell", {"command": "echo hi"})], "done"])
        loop = self.make_loop(model, hooks=[audit])
        await loop.run(self.make_run(), "do the thing", "You are a coding agent.")

        self.assertIn(("run_shell", True), audit.calls)

    async def test_on_run_end_called(self):
        class LifecycleHook(BaseHook):
            def __init__(self):
                self.statuses = []

            async def on_run_end(self, run, status):
                self.statuses.append(status)

        lc = LifecycleHook()
        model = MockModel(["done"])
        loop = self.make_loop(model, hooks=[lc])
        await loop.run(self.make_run(), "do the thing", "You are a coding agent.")

        self.assertIn(RunStatus.COMPLETED, lc.statuses)


if __name__ == "__main__":
    unittest.main()
