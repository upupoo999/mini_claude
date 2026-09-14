"""W4-T4：压缩状态与会话绑定。

三件事必须成立，否则「真实 usage + 增量估算」（T5）会在错误的基线上算：
1. `CompressionState` 的基线只在历史没被换过时有效
2. `SessionManager` 每次整体替换历史都会 +1 revision（回退可被自动发现）
3. `AgentLoop` 按会话建状态、把 usage 回填进状态与 meta
"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.paths import StoragePaths
from mini_claude.config.run import RunConfig
from mini_claude.context.archiver import CompactArchiver
from mini_claude.context.assembler import ContextAssembler
from mini_claude.context.state import CompressionState
from mini_claude.core.messages import SystemMessage
from mini_claude.core.protocols import Delta, ModelResponse, Usage
from mini_claude.core.run import Run
from mini_claude.models.mock import MockModel
from mini_claude.runtime.loop import AgentLoop
from mini_claude.session.manager import SessionManager
from mini_claude.tools.builtin import register_builtin_tools
from mini_claude.tools.executor import ToolExecutor
from mini_claude.tools.permissions import DefaultPermissionPolicy, ToolCapabilities
from mini_claude.tools.registry import ToolRegistry

CAPS = {"run_shell": ToolCapabilities()}
TOOL_NAMES = list(CAPS)


class AutoApprove:
    async def ask(self, decision, tool, args) -> bool:
        return True


class FixedUsageModel:
    """固定 usage 的模型替身：MockModel 的 token 数写死为 1，验证不了回填。"""

    def __init__(self, prompt_tokens: int, text: str = "ok"):
        self._prompt_tokens = prompt_tokens
        self._text = text

    async def complete(self, messages, tools=None) -> ModelResponse:
        return await self.stream(messages, tools, on_delta=None)

    async def stream(self, messages, tools=None, on_delta=None) -> ModelResponse:
        if on_delta is not None:
            on_delta(Delta(text=self._text))
        return ModelResponse(
            content=self._text, tool_calls=(), finish_reason="stop",
            usage=Usage(self._prompt_tokens, 1, self._prompt_tokens + 1),
        )


class TestCompressionState(unittest.TestCase):
    def test_基线记录与失效(self):
        st = CompressionState()
        self.assertFalse(st.is_baseline_valid(revision=0))

        st.note_usage(1000, mark=7, revision=0)
        self.assertTrue(st.is_baseline_valid(revision=0))
        # 历史被整体替换 → revision 变了 → 基线不可用
        self.assertFalse(st.is_baseline_valid(revision=1))
        # 但基线值还在（调用方可以读出来参考），显式失效才清空
        self.assertEqual(st.baseline_tokens, 1000)
        st.invalidate_baseline()
        self.assertIsNone(st.baseline_tokens)

    def test_sync_revision_发现历史替换并重置(self):
        st = CompressionState()
        st.accumulated = 9
        st.turn_compress_done = True
        st.note_usage(500, mark=3, revision=0)

        # 版本没变 → 不动状态
        self.assertFalse(st.sync_revision(0))
        self.assertEqual(st.accumulated, 9)
        self.assertTrue(st.turn_compress_done, "版本没变就不该重开闸门")

        # 版本变了 → 计数归零 + 基线失效（不需要调用方记得手动 reset）
        self.assertTrue(st.sync_revision(1))
        self.assertEqual(st.accumulated, 0)
        self.assertFalse(st.turn_compress_done, "历史被整体替换 → 允许再压一次")
        self.assertIsNone(st.baseline_tokens)
        # 同版本重复同步是幂等的
        self.assertFalse(st.sync_revision(1))

    def test_adopt_usage_用于_resume_不会被立刻重置(self):
        st = CompressionState()
        st.adopt_usage(800, mark=4, revision=1)
        # 紧跟着的第一次 assemble 会带同一个 revision → 不应重置
        self.assertFalse(st.sync_revision(1))
        self.assertTrue(st.is_baseline_valid(revision=1))


class TestSessionRevision(unittest.TestCase):
    def test_整体替换历史才加版本(self):
        s = SessionManager("sys")
        self.assertEqual(s.revision, 0)

        s.add_user("hi")
        s.add_assistant("yo")
        self.assertEqual(s.revision, 0, "追加消息不算版本变化")

        s.restore([SystemMessage(content="sys")])
        self.assertEqual(s.revision, 1)
        s.replace([SystemMessage(content="sys")])
        self.assertEqual(s.revision, 2)
        s.rollback(1)
        self.assertEqual(s.revision, 3)

    def test_append_count_等于历史长度(self):
        s = SessionManager("sys")
        self.assertEqual(s.append_count, 1)
        s.add_user("hi")
        self.assertEqual(s.append_count, 2)

    def test_state_与_meta_按会话隔离(self):
        a = SessionManager("sys", session_id="s-a", meta={"last_usage": {"prompt_tokens": 1, "mark": 1}})
        b = SessionManager("sys", session_id="s-b")
        self.assertIsNone(a.state)
        self.assertEqual(a.meta["last_usage"]["prompt_tokens"], 1)
        self.assertEqual(b.meta, {})


class TestLoopBindsStatePerSession(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        registry = ToolRegistry()
        register_builtin_tools(registry)
        self.loop = AgentLoop(
            model=MockModel(["ok-1", "ok-2", "ok-3", "ok-4"]),
            registry=registry,
            executor=ToolExecutor(registry),
            policy=DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS),
            approval=AutoApprove(),
            session_factory=SessionManager,
            tool_names=TOOL_NAMES,
            run_config=RunConfig(max_turns=5),
            state_factory=CompressionState,
        )

    async def _run(self, session, run_id="r1"):
        return await self.loop.run(
            Run(run_id=run_id, task="hi", cwd=self.tmp), "hi", "sys", session=session
        )

    async def test_每个会话拿自己的状态(self):
        a = SessionManager("sys", session_id="s-a")
        b = SessionManager("sys", session_id="s-b")
        await self._run(a)
        await self._run(b, run_id="r2")
        self.assertIsInstance(a.state, CompressionState)
        self.assertIsInstance(b.state, CompressionState)
        self.assertIsNot(a.state, b.state)

    async def test_同一会话复跑不重置状态(self):
        s = SessionManager("sys", session_id="s-a")
        await self._run(s)
        s.state.accumulated = 42
        await self._run(s, run_id="r2")
        self.assertEqual(s.state.accumulated, 42, "复跑不该换掉已有状态")

    async def test_usage_回填状态与_meta(self):
        s = SessionManager("sys", session_id="s-a")
        self.loop._model = FixedUsageModel(1234)
        await self._run(s)

        self.assertEqual(s.state.baseline_tokens, 1234)
        self.assertTrue(s.state.is_baseline_valid(revision=s.revision))
        # 测量点 = 组装完（含本轮 user 消息）之后的历史长度
        self.assertEqual(s.state.baseline_mark, 2)
        self.assertEqual(s.meta["last_usage"], {"prompt_tokens": 1234, "mark": 2})

    async def test_从_meta_恢复基线并活过首次组装(self):
        s = SessionManager("sys", session_id="s-a", meta={"last_usage": {"prompt_tokens": 900, "mark": 2}})
        s.add_user("hi")   # 落盘时的历史长度 ≥ 测量点
        self.loop._bind_session_state(s)
        self.assertEqual(s.state.baseline_tokens, 900)

        asm = ContextAssembler(config=RunConfig(max_context_window=100000))
        await asm.assemble(s.history, "hi", state=s.state, revision=s.revision)
        # seen_revision 已对齐 → 首次组装不会把刚恢复的基线重置掉
        self.assertEqual(s.state.baseline_tokens, 900)
        self.assertTrue(s.state.is_baseline_valid(revision=s.revision))

    async def test_测量点超出历史则丢弃基线(self):
        # mark=99 对应的历史早被回退掉了 → 基线不可信
        s = SessionManager("sys", session_id="s-a", meta={"last_usage": {"prompt_tokens": 900, "mark": 99}})
        self.loop._bind_session_state(s)
        self.assertIsNone(s.state.baseline_tokens)

    async def test_历史回退让基线失效(self):
        s = SessionManager("sys", session_id="s-a", meta={"last_usage": {"prompt_tokens": 900, "mark": 2}})
        s.add_user("hi")
        self.loop._bind_session_state(s)
        asm = ContextAssembler(config=RunConfig(max_context_window=100000))
        await asm.assemble(s.history, "hi", state=s.state, revision=s.revision)

        # 回退到输入前的历史（ESC 中断 / /restore 走的都是 replace）
        s.replace([SystemMessage(content="sys")])
        await asm.assemble(s.history, "hi", state=s.state, revision=s.revision)
        self.assertIsNone(s.state.baseline_tokens, "历史被换掉后基线必须失效")
        self.assertEqual(s.state.accumulated, 0)

    async def test_真实usage驱动压缩(self):
        """端到端：响应回填的真实 prompt_tokens 进入下一轮判定并触发压缩。

        32k 窗口 + 真实 29k → 0.906 ≥ 0.8；纯估算（小事历史）永远到不了这个水位。
        """
        asm = ContextAssembler(
            # keep_recent_turns=1：第二轮组装时历史有 2 轮 → 至少能丢掉 1 轮，
            # 压缩才有东西可删（W4b 起"空删不归档"）
            config=RunConfig(max_context_window=32000, compress_turns=999,
                             keep_recent_turns=1),
            archiver=CompactArchiver(
                paths=StoragePaths(root=self.tmp / "home"), cwd=self.tmp
            ),
        )
        loop = AgentLoop(
            model=FixedUsageModel(29000),
            registry=ToolRegistry(),
            executor=ToolExecutor(ToolRegistry()),
            policy=DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS),
            approval=AutoApprove(),
            session_factory=SessionManager,
            tool_names=[],
            run_config=RunConfig(max_context_window=32000, compress_turns=999,
                                 keep_recent_turns=1),
            assembler=asm,
            state_factory=CompressionState,
        )
        s = SessionManager("sys", session_id="s-a")
        await loop.run(Run(run_id="r1", task="hi", cwd=self.tmp), "hi", "sys", session=s)
        self.assertEqual(s.state.last_judge_basis, "estimate", "第一轮还没有真值")
        self.assertEqual(len(asm.archiver.list_archives("s-a")), 0)

        await loop.run(Run(run_id="r2", task="再来", cwd=self.tmp), "再来", "sys", session=s)
        self.assertEqual(s.state.last_judge_basis, "baseline")
        # 真值 + 测量点之后新增的两条消息（上一轮 assistant + 本轮 user，约 9 token）
        self.assertGreaterEqual(s.state.last_judge_tokens, 29000)
        self.assertLess(s.state.last_judge_tokens, 29500)
        self.assertEqual(
            len(asm.archiver.list_archives("s-a")), 1,
            "真实水位超阈值 → 归档并压缩",
        )

    async def test_无_state_factory_时不报错(self):
        loop = AgentLoop(
            model=MockModel(["ok"]),
            registry=ToolRegistry(),
            executor=ToolExecutor(ToolRegistry()),
            policy=DefaultPermissionPolicy(mode="bypassPermissions", capabilities=CAPS),
            approval=AutoApprove(),
            session_factory=SessionManager,
            tool_names=[],
            run_config=RunConfig(max_turns=2),
        )
        s = SessionManager("sys", session_id="s-a")
        await loop.run(Run(run_id="r", task="hi", cwd=self.tmp), "hi", "sys", session=s)
        self.assertIsNone(s.state)


if __name__ == "__main__":
    unittest.main()
