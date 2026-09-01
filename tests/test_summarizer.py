"""LLM 摘要器测试：真实实现 + assembler 集成（压缩时摘要注入）。"""
import os
import tempfile
import unittest

os.environ.setdefault("MINI_CLAUDE_HOME", tempfile.mkdtemp(prefix="mini-claude-sum-"))

from mini_claude.config.run import RunConfig
from mini_claude.context.archiver import CompactArchiver
from mini_claude.context.assembler import ContextAssembler
from mini_claude.context.summarizer import LLMSummarizer, _turns_to_text
from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from mini_claude.models.mock import MockModel


def make_turns(n: int) -> list[Message]:
    msgs: list[Message] = [SystemMessage(content="sys")]
    for i in range(n):
        msgs.append(UserMessage(content=f"需求{i}"))
        msgs.append(AssistantMessage(content=f"回答{i}"))
    return msgs


class TestLLMSummarizer(unittest.IsolatedAsyncioTestCase):
    async def test_summarize_returns_model_content(self):
        model = MockModel(["FAKE SUMMARY: 完成了登录模块"])
        summ = LLMSummarizer(model)
        turns = [[UserMessage(content="需求0"), AssistantMessage(content="做登录")],
                 [UserMessage(content="需求1"), AssistantMessage(content="做上传")]]
        out = await summ.summarize(turns)
        self.assertEqual(out, "FAKE SUMMARY: 完成了登录模块")

    async def test_empty_turns_returns_empty(self):
        summ = LLMSummarizer(MockModel(["x"]))
        self.assertEqual(await summ.summarize([]), "")

    def test_turns_to_text_labels_and_truncates(self):
        turns = [
            [UserMessage(content="hi"), AssistantMessage(content="ok")],
            [AssistantMessage(content=None, tool_calls=[ToolCall(id="t1", name="run_shell", arguments={"command": "pytest"})]),
             ToolMessage(tool_call_id="t1", content="2 passed")],
        ]
        text = _turns_to_text(turns)
        self.assertIn("[用户] hi", text)
        self.assertIn("[工具(t1)] 2 passed", text)


class TestAssemblerWithSummarizer(unittest.IsolatedAsyncioTestCase):
    async def test_compression_injects_llm_summary(self):
        tmp = tempfile.mkdtemp()
        asm = ContextAssembler(
            config=RunConfig(
                max_context_window=100000, compress_threshold=0.9,
                compress_turns=3, compress_force_turns=99,
                keep_recent_turns=2, compress_cooldown=0,
            ),
            archiver=CompactArchiver(runs_dir=tmp),
            summarizer=LLMSummarizer(MockModel(["FAKE: 已完成登录和上传"])),
        )
        msgs = make_turns(5)
        out = await asm.assemble(msgs)
        # 摘要注入 system
        system = [m for m in out if isinstance(m, SystemMessage)][0]
        self.assertIn("FAKE: 已完成登录和上传", system.content)
        # 触发压缩：canonical 保留最近 2 轮
        self.assertEqual(sum(1 for m in msgs if isinstance(m, UserMessage)), 2)


if __name__ == "__main__":
    unittest.main()
