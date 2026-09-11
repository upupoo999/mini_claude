"""deny 补充说明：用户拒绝工具时，备注随拒绝结果发给模型。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.run import RunConfig
from mini_claude.core.run import Run
from mini_claude.models.mock import MockModel
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy
from mini_claude.tools.registry import ToolRegistry


class _NoteDeny:
    def __init__(self) -> None:
        self.last_note = "别用 rm，用安全的方式"

    async def ask(self, d, t, a):
        return False


class TestDenyNote(unittest.IsolatedAsyncioTestCase):
    async def test_deny_note_sent_to_model(self):
        tmp = tempfile.mkdtemp()
        reg = ToolRegistry()
        register_builtin_tools(reg)
        caps = {n: t.capabilities for n, t in reg._tools.items()}
        loop = AgentLoop(
            model=MockModel([
                [("run_shell", {"command": "rm -rf x"})],
                "ok",
            ]),
            registry=reg,
            executor=ToolExecutor(reg),
            policy=DefaultPermissionPolicy(mode="default", capabilities=caps),
            approval=_NoteDeny(),
            session_factory=SessionManager,
            tool_names=["run_shell"],
            run_config=RunConfig(),
        )
        run = Run(run_id="dn1", task="t", cwd=Path(tmp))
        final = await loop.run(run, "t", "s")
        self.assertEqual(final.content, "ok")
        texts = " ".join(getattr(m, "content", "") or "" for m in loop.session.history)
        self.assertIn("别用 rm", texts)          # 备注进了模型上下文
        self.assertIn("User denied", texts)


if __name__ == "__main__":
    unittest.main()
