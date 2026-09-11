"""Plan 模式测试：状态机 / 指令段 / 权限拦截 / 路径。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.system_prompt import DEFAULT_SYSTEM_PROMPT, execute_plan_section, plan_mode_section
from mini_claude.entrypoints.plan import PlanState, generate_plan_path
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities


class FakeTool:
    def __init__(self, name):
        self.name = name
        self.description = ""
        self.input_schema = {}
    async def run(self, args, ctx):
        return None


CAPS = {
    "read_file": ToolCapabilities(read_only=True, plan_safe=True),
    "grep_search": ToolCapabilities(read_only=True, plan_safe=True),
    "list_files": ToolCapabilities(read_only=True, plan_safe=True),
    "write_file": ToolCapabilities(plan_safe=True),
    "edit_file": ToolCapabilities(plan_safe=True),
    "run_shell": ToolCapabilities(),
}


class TestPlanState(unittest.TestCase):
    def setUp(self):
        self.base = "You are Mini Claude."
        self.plan = PlanState(self.base)

    def test_enter_activates_and_generates_path(self):
        prompt = self.plan.enter()
        self.assertTrue(self.plan.is_active)
        self.assertIsNotNone(self.plan.path)
        self.assertIn("# Plan Mode", prompt)
        self.assertIn(self.plan.path, prompt)

    def test_execute_exits_and_points_to_plan(self):
        self.plan.enter()
        prompt = self.plan.execute()
        self.assertFalse(self.plan.is_active)
        self.assertIsNone(self.plan.path)
        self.assertIn("# Execute Plan", prompt)
        self.assertIn(".mini_claude/plans/plan-", prompt)  # 路径保留在指令里

    def test_revise_keeps_active_and_injects_feedback(self):
        self.plan.enter()
        prompt = self.plan.revise("用双 token")
        self.assertTrue(self.plan.is_active)
        self.assertIn("用双 token", prompt)
        self.assertIn("# Plan Mode", prompt)   # 仍在 plan 模式

    def test_cancel_returns_base(self):
        self.plan.enter()
        prompt = self.plan.cancel()
        self.assertFalse(self.plan.is_active)
        self.assertEqual(prompt, self.base)

    def test_commands_in_inactive_state_are_safe(self):
        # 非 plan 状态：execute/cancel/revise 不崩，prompt 不变
        self.assertEqual(self.plan.execute(), self.base)
        self.assertEqual(self.plan.cancel(), self.base)
        self.assertEqual(self.plan.revise("x"), self.base)


class TestPlanSections(unittest.TestCase):
    def test_plan_section_contains_path_and_workflow(self):
        s = plan_mode_section("/tmp/plan-abc.md")
        self.assertIn("/tmp/plan-abc.md", s)
        self.assertIn("read-only plan mode", s)

    def test_execute_section_contains_path(self):
        s = execute_plan_section("/tmp/plan-abc.md")
        self.assertIn("/tmp/plan-abc.md", s)
        self.assertIn("read_file", s)


class TestPlanPath(unittest.TestCase):
    def test_path_is_unique_and_under_workspace(self):
        tmp = tempfile.mkdtemp()
        p1 = generate_plan_path(tmp)
        p2 = generate_plan_path(tmp)
        self.assertNotEqual(p1, p2)
        self.assertTrue(str(Path(tmp) / ".mini_claude" / "plans") in p1)


class TestPlanPermissions(unittest.TestCase):
    def test_plan_mode_blocks_sources_allows_plan_file(self):
        tmp = tempfile.mkdtemp()
        plan_path = str(Path(tmp) / ".mini_claude" / "plans" / "plan-x.md")
        policy = DefaultPermissionPolicy(mode="plan", capabilities=CAPS, plan_file_path=plan_path)

        # 探索放行
        self.assertEqual(policy.check(FakeTool("read_file"), {"file_path": "src/a.py"}).action, "allow")
        # 写 plan 文件放行
        self.assertEqual(policy.check(FakeTool("write_file"), {"file_path": plan_path}).action, "allow")
        # 写源文件拒绝
        self.assertEqual(policy.check(FakeTool("write_file"), {"file_path": "src/a.py"}).action, "deny")
        # run_shell 拒绝（非 plan_safe）
        self.assertEqual(policy.check(FakeTool("run_shell"), {"command": "pytest"}).action, "deny")


if __name__ == "__main__":
    unittest.main()
