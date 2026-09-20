"""Skill —— 技能列表常驻 + read_skill 内容按需。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.context.skill_source import SkillSource
from mini_claude.core.protocols import ToolContext
from mini_claude.core.run import Run
from mini_claude.entrypoints.commands import handle_repl_command
from mini_claude.models.mock import MockModel
from mini_claude.tools.builtin.skill import SkillLibrary, make_read_skill_tool
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter

DOCX_SKILL = """---
name: docx
description: "Use this skill for Word documents (.docx). Triggers: 'Word doc', '.docx'."
---

# DOCX creation

A `.docx` is a ZIP archive of XML files. Write a `docx` (npm) script.
"""


def _make_skill_dirs(tmp: str) -> tuple[Path, Path]:
    proj = Path(tmp) / "proj"
    user = Path(tmp) / "user"
    (proj / ".mini_claude" / "skills" / "docx").mkdir(parents=True)
    (proj / ".mini_claude" / "skills" / "docx" / "SKILL.md").write_text(DOCX_SKILL)
    (user / ".mini_claude" / "skills" / "code-review").mkdir(parents=True)
    (user / ".mini_claude" / "skills" / "code-review" / "SKILL.md").write_text(
        "---\nname: code-review\ndescription: Review Python code for bugs.\n---\n\nReview checklist...\n"
    )
    return proj, user


class TestSkillLibrary(unittest.TestCase):
    def test_discover_and_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj, user = _make_skill_dirs(tmp)
            lib = SkillLibrary(dirs=[
                proj / ".mini_claude" / "skills",
                user / ".mini_claude" / "skills",
            ])
            skills = lib.list()
            self.assertEqual({s.name for s in skills}, {"docx", "code-review"})
            self.assertIn("Word documents", next(s.description for s in skills if s.name == "docx"))

            content = lib.read("docx")
            self.assertIn("# DOCX creation", content)
            self.assertIsNone(lib.read("nonexistent"))   # 防穿越/未知

    def test_duplicate_name_project_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj, user = _make_skill_dirs(tmp)
            # 用户级也放一个 docx（名字重复 → 项目级优先）
            (user / ".mini_claude" / "skills" / "docx").mkdir()
            (user / ".mini_claude" / "skills" / "docx" / "SKILL.md").write_text(
                "---\nname: docx\ndescription: user-level docx\n---\n"
            )
            lib = SkillLibrary(dirs=[
                proj / ".mini_claude" / "skills",
                user / ".mini_claude" / "skills",
            ])
            docx = [s for s in lib.list() if s.name == "docx"]
            self.assertEqual(len(docx), 1)
            self.assertEqual(docx[0].source, "project")


class TestSkillTool(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        proj, user = _make_skill_dirs(self.tmp)
        self.lib = SkillLibrary(dirs=[
            Path(self.tmp) / "proj" / ".mini_claude" / "skills",
            Path(self.tmp) / "user" / ".mini_claude" / "skills",
        ])
        self.tool = make_read_skill_tool(self.lib)
        self.ctx = ToolContext(cwd=proj)

    async def test_read_valid(self):
        r = await self.tool.run({"name": "docx"}, self.ctx)
        self.assertTrue(r.ok)
        self.assertIn("# DOCX creation", r.output)

    async def test_read_unknown(self):
        r = await self.tool.run({"name": "nope"}, self.ctx)
        self.assertFalse(r.ok)
        self.assertIn("unknown skill", r.output)

    async def test_skill_source(self):
        src = SkillSource(self.lib)
        items = await src.collect("make a docx", [])
        self.assertEqual(len(items), 1)
        self.assertIn("docx", items[0].text)
        self.assertNotIn("# DOCX creation", items[0].text)   # 列表不含正文


class TestSkillLoop(unittest.IsolatedAsyncioTestCase):
    async def test_loop_read_skill(self):
        tmp = tempfile.mkdtemp()
        proj, user = _make_skill_dirs(tmp)
        work = Path(tmp) / "work"
        work.mkdir()
        config = AgentConfig(
            model=ModelConfig(name="mock"), system_prompt="s",
            tools=["read_skill", "run_shell"], permission_mode="bypassPermissions",
        )
        model = MockModel([
            [("read_skill", {"name": "docx"})],
            "done",
        ])
        loop = create_agent(
            config=config, run_config=RunConfig(),
            approval=AutoApproveHandler(), presenter=NullPresenter(), model=model,
            skills_dirs=[
                proj / ".mini_claude" / "skills",
                user / ".mini_claude" / "skills",
            ],
        )
        run = Run(run_id="skill1", task="make docx", cwd=work)
        final = await loop.run(run, "make docx", config.system_prompt)
        self.assertEqual(final.content, "done")

    async def test_skill_content_with_markup_brackets(self):
        """SKILL.md 含 [ ] 方括号时 /skill 显示不崩（rich markup 转义）。"""
        tmp = tempfile.mkdtemp()
        proj = Path(tmp) / "proj"
        d = proj / ".mini_claude" / "skills" / "weird"
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            "---\nname: weird\ndescription: has brackets\n---\n[/* content */] and [ERROR]\n"
        )
        config = AgentConfig(
            model=ModelConfig(name="mock"), system_prompt="s",
            tools=["read_skill"], permission_mode="default",
        )
        loop = create_agent(
            config=config, run_config=RunConfig(),
            approval=AutoApproveHandler(), presenter=NullPresenter(),
            model=MockModel(["done"]),
            skills_dirs=[proj / ".mini_claude" / "skills"],
        )
        self.assertTrue(await handle_repl_command(loop, None, "/skill weird"))

    async def test_skill_command(self):
        tmp = tempfile.mkdtemp()
        proj, user = _make_skill_dirs(tmp)
        config = AgentConfig(
            model=ModelConfig(name="mock"), system_prompt="s",
            tools=["read_skill"], permission_mode="default",
        )
        loop = create_agent(
            config=config, run_config=RunConfig(),
            approval=AutoApproveHandler(), presenter=NullPresenter(),
            model=MockModel(["done"]),
            skills_dirs=[
                proj / ".mini_claude" / "skills",
                user / ".mini_claude" / "skills",
            ],
        )
        self.assertTrue(await handle_repl_command(loop, None, "/skill"))
        self.assertTrue(await handle_repl_command(loop, None, "/skill docx"))
        self.assertTrue(await handle_repl_command(loop, None, "/skill nope"))


if __name__ == "__main__":
    unittest.main()
