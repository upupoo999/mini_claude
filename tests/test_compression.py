"""上下文压缩测试：轮次切分 / 窗口化 / Layer0 修复 / 归档 / 分级触发 / restore。"""
import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.run import RunConfig
from mini_claude.config.paths import StoragePaths
from mini_claude.context.archiver import CompactArchiver
from mini_claude.context.assembler import ContextAssembler
from mini_claude.context.compressor import snip_stale_readonly, truncate_oversized_tool_results, window_drop
from mini_claude.context.turns import drop_oldest_turns, split_turns
from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)


def make_turns(n: int, content_len: int = 50) -> list[Message]:
    msgs: list[Message] = [SystemMessage(content="sys")]
    for i in range(n):
        msgs.append(UserMessage(content=f"req{i} " + "x" * content_len))
        msgs.append(AssistantMessage(content=f"answer{i}"))
    return msgs


def cfg(**kw) -> RunConfig:
    base = dict(
        max_context_window=100000,
        compress_threshold=0.9,     # token 不参与（用轮次触发）
        compress_turns=3,           # 活跃轮次 ≥3 触发
        compress_force_turns=6,     # 累计 ≥6 强制
        keep_recent_turns=2,
        keep_recent_force=1,
        compress_cooldown=0,
    )
    base.update(kw)
    return RunConfig(**base)


def tmp_paths(root: str | Path) -> StoragePaths:
    """归档写入临时根（不碰真实 ~/.mini_claude）。"""
    return StoragePaths(root=Path(root))


# ── 轮次切分 / 窗口化 ─────────────────────────────────────────

class TestTurns(unittest.TestCase):
    def test_split_turns(self):
        msgs = make_turns(3)
        system, turns = split_turns(msgs)
        self.assertEqual(len(system), 1)
        self.assertEqual(len(turns), 3)
        self.assertIsInstance(turns[0][0], UserMessage)

    def test_drop_oldest_keeps_recent(self):
        system, turns = split_turns(make_turns(5))
        kept, dropped = drop_oldest_turns(system, turns, keep_recent=2)
        self.assertEqual(len(dropped), 3)
        self.assertEqual(len(kept), 1 + 2 * 2)  # system + 2轮*2条
        self.assertEqual(dropped[0][0].content[:4], "req0")
        self.assertTrue(any("req4" in m.content for m in kept))

    def test_drop_hard_floor_one(self):
        system, turns = split_turns(make_turns(5))
        kept, dropped = drop_oldest_turns(system, turns, keep_recent=0)
        self.assertEqual(len(dropped), 4)   # 至少保留 1 轮
        self.assertEqual(len(kept), 1 + 2)


# ── Layer 0 修复验证 ──────────────────────────────────────────

class TestLayer0Fixes(unittest.TestCase):
    def test_truncate_skips_run_shell(self):
        msgs = [
            AssistantMessage(content=None, tool_calls=[
                ToolCall(id="r1", name="read_file", arguments={"file_path": "a.py"}),
                ToolCall(id="s1", name="run_shell", arguments={"command": "pytest"}),
            ]),
            ToolMessage(tool_call_id="r1", content="f" * 30000),
            ToolMessage(tool_call_id="s1", content="g" * 30000),
        ]
        out = truncate_oversized_tool_results(msgs)
        by_id = {m.tool_call_id: m.content for m in out if isinstance(m, ToolMessage)}
        self.assertIn("truncated", by_id["r1"])       # 只读结果被截
        self.assertNotIn("truncated", by_id["s1"])    # run_shell 永不剪
        self.assertEqual(len(by_id["s1"]), 30000)

    def test_snip_keep_zero_snips_all(self):
        msgs = [
            AssistantMessage(content=None, tool_calls=[ToolCall(id="r0", name="read_file", arguments={})]),
            ToolMessage(tool_call_id="r0", content="file content"),
        ]
        out = snip_stale_readonly(msgs, keep_recent=0)
        self.assertIn("snipped", out[1].content)


# ── 归档 ──────────────────────────────────────────────────────

class TestArchiver(unittest.IsolatedAsyncioTestCase):
    async def test_snapshot_list_load(self):
        tmp = tempfile.mkdtemp()
        arch = CompactArchiver(paths=tmp_paths(tmp))
        msgs = make_turns(3)
        arch.snapshot("s1", msgs, trigger="trigger", seq=1)
        arch.snapshot("s1", msgs[:5], trigger="manual", seq=2)

        entries = arch.list_archives("s1")
        self.assertEqual([e["seq"] for e in entries], [1, 2])
        self.assertEqual(entries[0]["trigger"], "trigger")
        self.assertEqual(entries[0]["turns_count"], 3)
        self.assertIn("req0", entries[0]["first_user"])

        loaded = arch.load_archive("s1", 1)
        self.assertIsNotNone(loaded)
        self.assertEqual(len(loaded), len(msgs))
        self.assertIsNone(arch.load_archive("s1", 99))
        self.assertEqual(arch.latest_seq("s1"), 2)
        # 归档元信息带会话 id，便于自查（W4-T1）
        self.assertEqual(entries[0]["session_id"], "s1")

    async def test_namespaces_are_isolated(self):
        """两个会话的归档互不可见（W4-T1：旧实现共用 runs/session/）。"""
        tmp = tempfile.mkdtemp()
        arch = CompactArchiver(paths=tmp_paths(tmp))
        msgs = make_turns(3)
        arch.snapshot("session-a", msgs, trigger="trigger", seq=1)

        self.assertEqual(arch.latest_seq("session-a"), 1)
        self.assertEqual(arch.latest_seq("session-b"), 0)
        self.assertEqual(arch.list_archives("session-b"), [])
        self.assertIsNone(arch.load_archive("session-b", 1))

    async def test_archives_live_under_project_dir(self):
        """落盘位置：projects/<hash>/archives/<session_id>/。"""
        tmp = Path(tempfile.mkdtemp())
        paths = tmp_paths(tmp / "home")
        arch = CompactArchiver(paths=paths, cwd=tmp / "workspace")
        p = arch.snapshot("s-1", make_turns(2), trigger="manual", seq=1)
        self.assertEqual(
            p.parent, paths.archives_dir(tmp / "workspace", "s-1")
        )
        self.assertIn("archives", str(p))


# ── 分级触发（assembler）──────────────────────────────────────

class TestAssemblerCompression(unittest.IsolatedAsyncioTestCase):
    def make(self, tmp, **kw) -> ContextAssembler:
        return ContextAssembler(
            config=cfg(**kw),
            archiver=CompactArchiver(paths=tmp_paths(tmp)),
        )

    async def test_safe_no_compression(self):
        asm = self.make(tempfile.mkdtemp())
        msgs = make_turns(2)  # 活跃 2 < 3
        out = await asm.assemble(msgs)
        self.assertEqual(len(out), len(msgs))

    async def test_trigger_layer1_archives_and_trims_canonical(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        msgs = make_turns(5)          # 活跃 5 ≥ 3 → Layer 1
        out = await asm.assemble(msgs)
        # 归档 1 份
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)
        # canonical 就地更新：system + 最近 2 轮
        self.assertEqual(len(msgs), 1 + 2 * 2)
        # 返回 = canonical（注入无 source）
        self.assertEqual(len(out), len(msgs))
        # 状态重置：累计 = 保留轮数
        self.assertEqual(asm.state.accumulated, 2)

    async def test_force_after_accumulated_turns(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        msgs = make_turns(5)
        await asm.assemble(msgs)      # trigger → keep2, 累计重置为 2
        # 再加 4 轮 → 活跃 2+4=6 ≥ 6 → force
        extra = [UserMessage(content="new"), AssistantMessage(content="a")] * 4
        msgs.extend(extra)
        await asm.assemble(msgs)
        archives = asm.archiver.list_archives("session")
        self.assertEqual(len(archives), 2)          # 两次归档
        self.assertEqual(archives[1]["trigger"], "force")
        self.assertEqual(asm.state.accumulated, 1)   # force keep_recent_force=1 重置

    async def test_summarizer_injected(self):
        tmp = tempfile.mkdtemp()
        async def fake_summarizer(dropped):
            return "FAKE SUMMARY: 完成了登录模块"
        asm = ContextAssembler(
            config=cfg(), archiver=CompactArchiver(paths=tmp_paths(tmp)), summarizer=fake_summarizer,
        )
        msgs = make_turns(5)
        out = await asm.assemble(msgs)
        self.assertTrue(any("FAKE SUMMARY" in m.content for m in out if isinstance(m, SystemMessage)))

    async def test_manual_force_compress(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        msgs = make_turns(8)
        out = await asm.force_compress(msgs)   # /compact：keep_recent_manual=8
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)
        # manual keep_recent_manual 默认 8 → 8 轮全保留，不丢（但归档一次）
        self.assertEqual(len(out), len(msgs))

    async def test_cooling_prevents_rapid_recompress(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp, compress_cooldown=5)
        msgs = make_turns(5)
        await asm.assemble(msgs)     # trigger #1 → 累计重置为 2
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)
        # 加 1 轮 → 活跃 3 ≥ 3 但累计 3 < 2+5 → 冷却，不触发
        msgs.append(UserMessage(content="extra"))
        msgs.append(AssistantMessage(content="x"))
        await asm.assemble(msgs)
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)   # 仍是 1 份

    async def test_restore_flow(self):
        """/restore：session.replace 换历史 → revision 变化 → 计数与基线自动失效。

        W4-T4 起不再依赖调用方记得 `reset_state()`：assemble 每次带 revision，
        发现版本变了就自己重置（所以 /restore 里的手动 reset 可以删掉）。
        """
        from mini_claude.session.manager import SessionManager
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        session = SessionManager("")
        session.restore(make_turns(5))
        st = asm.state
        session.state = st
        await asm.assemble(session.history, state=st, revision=session.revision)
        self.assertGreater(st.accumulated, 0)

        # 模拟 /restore 1：换回归档里的历史（整体替换 → revision +1）
        restored = asm.archiver.load_archive(asm.namespace, 1)
        session.replace(restored)
        self.assertEqual(len(session.history), len(make_turns(5)))
        self.assertTrue(st.sync_revision(session.revision))
        self.assertEqual(st.accumulated, 0)
        self.assertIsNone(st.baseline_tokens)


if __name__ == "__main__":
    unittest.main()
