"""上下文工程测试：估算 / 压缩安全阀 / 组装注入。"""
import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.paths import StoragePaths
from mini_claude.context.archiver import CompactArchiver
from mini_claude.context.assembler import ContextAssembler
from mini_claude.context.compressor import (
    SNIP_PLACEHOLDER,
    snip_stale_readonly,
    truncate_oversized_tool_results,
)
from mini_claude.context.token_estimator import TokenEstimator
from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from mini_claude.core.protocols import ContextItem, ContextSource

# 归档写入临时目录（不碰真实 ~/.mini_claude）
TMP_PATHS = StoragePaths(root=Path(tempfile.mkdtemp(prefix="mini-claude-ctx-")))


def make_assembler(**kw) -> ContextAssembler:
    return ContextAssembler(archiver=CompactArchiver(paths=TMP_PATHS), **kw)


class TestTokenEstimator(unittest.TestCase):
    def test_cjk_more_expensive_per_char(self):
        est = TokenEstimator()
        cjk = est.estimate("这是一段中文内容用于测试")
        ascii_ = est.estimate("hello world this is ascii text")
        # CJK ~1.5 chars/token，ASCII ~4 chars/token → 同字符数中文 token 更多
        self.assertGreater(cjk / len("这是一段中文内容用于测试"),
                           ascii_ / len("hello world this is ascii text"))

    def test_estimate_messages(self):
        est = TokenEstimator()
        msgs = [SystemMessage(content="sys"), UserMessage(content="hello")]
        self.assertGreater(est.estimate_messages(msgs), 0)


class TestCompressor(unittest.TestCase):
    def build_history(self, n_reads=4):
        # 多次 read_file + 一次 run_shell，模拟长会话
        msgs: list[Message] = [SystemMessage(content="sys")]
        for i in range(n_reads):
            msgs.append(AssistantMessage(content=None, tool_calls=[ToolCall(id=f"r{i}", name="read_file", arguments={"file_path": f"f{i}.py"})]))
            msgs.append(ToolMessage(tool_call_id=f"r{i}", content=f"file {i} content " + "x" * 100))
        msgs.append(AssistantMessage(content=None, tool_calls=[ToolCall(id="s0", name="run_shell", arguments={"command": "pytest"})]))
        msgs.append(ToolMessage(tool_call_id="s0", content="2 failed, 3 passed"))
        return msgs

    def test_snip_keeps_recent_and_never_snips_shell(self):
        msgs = self.build_history(n_reads=4)  # 4 次 read，keep_recent=3 → 剪 1 个
        out = snip_stale_readonly(msgs, keep_recent=3)
        # run_shell 结果绝不剪
        shell = [m for m in out if m.role == "tool" and m.tool_call_id == "s0"][0]
        self.assertEqual(shell.content, "2 failed, 3 passed")
        # 最旧的 read 被替换为占位符，保留最近 3 个
        snip_count = sum(1 for m in out if m.role == "tool" and m.content == SNIP_PLACEHOLDER)
        self.assertEqual(snip_count, 1)
        kept_reads = [m for m in out if m.role == "tool" and m.tool_call_id.startswith("r") and m.content.startswith("file")]
        self.assertEqual(len(kept_reads), 3)
        # 被剪的是最旧的 r0
        self.assertIn("r0", [m.tool_call_id for m in out if m.role == "tool" and m.content == SNIP_PLACEHOLDER])

    def test_truncate_oversized(self):
        msgs = [ToolMessage(tool_call_id="t0", content="a" * 30000)]
        out = truncate_oversized_tool_results(msgs, budget=15000)
        self.assertLess(len(out[0].content), 15000)
        self.assertIn("truncated", out[0].content)


class TestAssembler(unittest.IsolatedAsyncioTestCase):
    async def test_inject_context_items_after_system(self):
        class FakeSource(ContextSource):
            async def collect(self, task, history):
                return [ContextItem(kind="skill", text="Follow the repo convention.")]

        asm = make_assembler()
        asm.add_source(FakeSource())
        history = [SystemMessage(content="base"), UserMessage(content="task")]
        out = await asm.assemble(history, task="task")
        self.assertIn("Follow the repo convention.", out[0].content)

    async def test_no_compression_when_under_threshold(self):
        asm = make_assembler(max_window=200000, threshold=0.85)
        history = [SystemMessage(content="sys"), UserMessage(content="hi")]
        out = await asm.assemble(history)
        self.assertEqual(out, history)  # 未超限不动

    async def test_compression_when_over_threshold(self):
        asm = make_assembler(max_window=1000, threshold=0.5)
        big = "y" * 5000
        history = [SystemMessage(content="sys"), UserMessage(content=big)]
        out = await asm.assemble(history)
        # 单轮且超限：触发 Layer 1/2 窗口化但只有 1 轮 → 不丢，返回原消息（system+user 保留）
        self.assertEqual(len(out), len(history))
        self.assertEqual(out[1], history[1])  # user 内容不剪


if __name__ == "__main__":
    unittest.main()
