"""上下文压缩测试：轮次切分 / 窗口化 / Layer0 修复 / 归档 / 分级触发 / restore。"""
import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.run import RunConfig
from mini_claude.config.paths import StoragePaths
from mini_claude.context.archiver import CompactArchiver
from mini_claude.context.assembler import ContextAssembler
from mini_claude.context.compressor import (
    KEEP_RECENT,
    SNIP_PLACEHOLDER,
    clean_tool_outputs,
    snip_stale_readonly,
    truncate_oversized_tool_results,
    window_drop,
)
from mini_claude.context.plan import boundary_message
from mini_claude.core.serialization import message_from_dict, message_to_dict
from mini_claude.context.state import CompressionState
from mini_claude.context.turns import drop_oldest_turns, split_turns
from mini_claude.core.protocols import ContextItem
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
        self.assertEqual(out[1].content, SNIP_PLACEHOLDER)


# ── 归档 ──────────────────────────────────────────────────────

class TestArchiver(unittest.IsolatedAsyncioTestCase):
    async def test_归档预览不算内部提醒(self):
        """nag 提醒不是用户说的话：/history 里的首末句都要跳过它。"""
        from mini_claude.core.todos import parse_todos, render_reminder

        tmp = tempfile.mkdtemp()
        arch = CompactArchiver(paths=tmp_paths(tmp))
        reminder = render_reminder(
            parse_todos([{"content": "a", "activeForm": "A", "status": "pending"}]),
            stale_rounds=3,
        )
        msgs = [
            SystemMessage(content="sys"),
            UserMessage(content=reminder),      # 极端：提醒排在最前面
            UserMessage(content="真实提问"),
            AssistantMessage(content="ok"),
            UserMessage(content=reminder),
        ]
        arch.snapshot("s-rem", msgs, trigger="trigger", seq=1)

        entry = arch.list_archives("s-rem")[0]
        self.assertEqual(entry["first_user"], "真实提问")
        self.assertEqual(entry["last_user"], "真实提问")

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
        # canonical 就地更新：system + 最近 2 轮 + 1 条边界标记（W4b-T4）
        self.assertEqual(len(msgs), 1 + 2 * 2 + 1)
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
        msgs = make_turns(12)
        out = await asm.force_compress(msgs)   # /compact：keep_recent_manual=8
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)
        # manual keep_recent_manual = 8 → 丢最旧 4 轮，保留最近 8 轮
        self.assertEqual(len(out), 1 + 8 * 2 + 1)     # +1 边界标记
        self.assertEqual(len(msgs), 1 + 8 * 2 + 1)

    async def test_手动compact没东西可删时不归档(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        msgs = make_turns(3)                   # 3 轮 < keep_recent_manual=8
        out = await asm.force_compress(msgs)
        self.assertEqual(len(asm.archiver.list_archives("session")), 0)
        self.assertEqual(out, msgs)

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


# ── 压缩原子性 + 观察者重注入（W4-T6）────────────────────────

class _Recorder:
    """记录 after_compress 调用，返回固定注入项。"""

    def __init__(self, items=None, error: Exception | None = None):
        self.events = []
        self.items = items if items is not None else [ContextItem(kind="todo", text="TODO 快照")]
        self.error = error

    async def after_compress(self, event):
        self.events.append(event)
        if self.error is not None:
            raise self.error
        return list(self.items)


class TestCompressObserver(unittest.IsolatedAsyncioTestCase):
    def make(self, tmp, **kw) -> ContextAssembler:
        return ContextAssembler(
            config=cfg(**kw), archiver=CompactArchiver(paths=tmp_paths(tmp))
        )

    async def test_压缩后恰好调用一次(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        rec = _Recorder()
        asm.add_compress_observer(rec)
        msgs = make_turns(5)
        st = CompressionState()

        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(len(rec.events), 1)
        ev = rec.events[0]
        self.assertEqual(ev.trigger, "trigger")
        self.assertEqual(ev.dropped_turns, 3)
        self.assertEqual(ev.kept_turns, 2)
        # 返回项进入 pending，等下一轮注入
        self.assertEqual([i.kind for i in st.pending_injections], ["todo"])

    async def test_pending_注入一次后清空(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp, compress_cooldown=0)
        asm.add_compress_observer(_Recorder())
        msgs = make_turns(5)
        st = CompressionState()

        await asm.assemble(msgs, state=st, revision=0)     # 压缩发生 → 攒下 pending
        self.assertTrue(st.pending_injections)

        out = await asm.assemble(msgs, state=st, revision=0)
        self.assertTrue(any("TODO 快照" in (m.content or "") for m in out))
        self.assertEqual(st.pending_injections, [], "用掉即清空（只注入一次）")

        out2 = await asm.assemble(msgs, state=st, revision=0)
        self.assertFalse(any("TODO 快照" in (m.content or "") for m in out2))

    async def test_安全区不触发观察者(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        rec = _Recorder()
        asm.add_compress_observer(rec)
        await asm.assemble(make_turns(2), state=CompressionState(), revision=0)
        self.assertEqual(rec.events, [])

    async def test_手动compact也通知观察者(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        rec = _Recorder()
        asm.add_compress_observer(rec)
        st = CompressionState()

        await asm.force_compress(make_turns(12), state=st)
        self.assertEqual([e.trigger for e in rec.events], ["manual"])
        self.assertTrue(st.pending_injections)

    async def test_观察者抛错不中断压缩(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        asm.add_compress_observer(_Recorder(error=RuntimeError("boom")))
        asm.add_compress_observer(_Recorder(items=[ContextItem(kind="later", text="后一个仍生效")]))
        msgs = make_turns(5)
        st = CompressionState()

        out = await asm.assemble(msgs, state=st, revision=0)   # 不应抛错
        self.assertEqual(len(msgs), 1 + 2 * 2 + 1, "压缩照常提交（+1 边界标记）")
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)
        self.assertEqual([i.kind for i in st.pending_injections], ["later"])

    async def test_摘要失败仍完成压缩(self):
        tmp = tempfile.mkdtemp()

        async def broken(dropped):
            raise RuntimeError("summary api down")

        asm = ContextAssembler(
            config=cfg(), archiver=CompactArchiver(paths=tmp_paths(tmp)), summarizer=broken
        )
        msgs = make_turns(5)
        st = CompressionState()
        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)
        self.assertEqual(len(msgs), 1 + 2 * 2 + 1, "照常窗口化（+1 边界标记）")

    async def test_取消摘要不改历史与计数(self):
        """原子性：await 摘要时被取消 → canonical 与计数保持压缩前。"""
        tmp = tempfile.mkdtemp()
        entered = asyncio.Event()

        async def slow(dropped):
            entered.set()
            await asyncio.sleep(10)
            return "SUMMARY"

        asm = ContextAssembler(
            config=cfg(), archiver=CompactArchiver(paths=tmp_paths(tmp)), summarizer=slow
        )
        msgs = make_turns(5)
        st = CompressionState()
        before = list(msgs)

        task = asyncio.create_task(asm.assemble(msgs, state=st, revision=0))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(msgs, before, "canonical 未改")
        self.assertLess(st.last_compress_at, 0, "压缩计数未提交")
        self.assertIsNone(st.baseline_tokens)
        # 归档是压缩前落盘的完整备份：取消后留下它属于既定行为（便于排查）
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)


# ── 混合判定：真实 usage + 增量估算（W4-T5）──────────────────

class _FixedSource:
    """内容固定的 ContextSource：验证"同样的注入不重复计数"。"""

    def __init__(self, text: str):
        self._text = text

    async def collect(self, task, history):
        return [ContextItem(kind="memory", text=self._text)]


class TestHybridJudge(unittest.IsolatedAsyncioTestCase):
    def make(self, tmp, **kw) -> ContextAssembler:
        return ContextAssembler(
            config=cfg(**kw), archiver=CompactArchiver(paths=tmp_paths(tmp))
        )

    async def test_有基线时用真实值触发压缩(self):
        tmp = tempfile.mkdtemp()
        # 32k 窗口 + 真实 prompt 29k → 0.906 ≥ 0.8 触发（纯估算只有几十 token，不会触发）
        asm = self.make(tmp, max_context_window=32000, compress_turns=999)
        msgs: list[Message] = [SystemMessage(content="sys"), UserMessage(content="读源码")]
        msgs.extend(make_read_rounds(10))
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)

        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(st.last_judge_basis, "baseline")
        self.assertEqual(st.last_judge_tokens, 29000)
        archives = asm.archiver.list_archives("session")
        self.assertEqual(len(archives), 1)
        # 水位判据：只删够用的回合（最近 5 个受保护）
        self.assertEqual(archives[0]["dropped_tool_rounds"], 5)
        self.assertEqual(archives[0]["dropped_turns"], 0)

    async def test_基线失效时退回估算(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp, max_context_window=32000, compress_turns=999)
        msgs = make_turns(2)
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)

        # revision 变了（/restore、ESC 回退、/resume 到别的会话）→ 基线不可用
        await asm.assemble(msgs, state=st, revision=1)
        self.assertEqual(st.last_judge_basis, "estimate")
        self.assertLess(st.last_judge_tokens, 1000)
        self.assertEqual(len(asm.archiver.list_archives("session")), 0)

    async def test_增量只算新增消息(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp, max_context_window=1_000_000, compress_turns=999)
        msgs = make_turns(2)
        st = CompressionState()
        st.note_usage(1000, mark=len(msgs), revision=0)

        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(st.last_judge_tokens, 1000, "测量点之后没有新增 → 等于基线")

        added = [UserMessage(content="新的请求"), AssistantMessage(content="回答")]
        msgs.extend(added)
        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(
            st.last_judge_tokens,
            1000 + asm._estimator.estimate_messages(added),
            "判定 = 真值 + 仅新增部分",
        )

    async def test_无基线时等于纯估算(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp, max_context_window=1_000_000, compress_turns=999)
        msgs = make_turns(3)
        st = CompressionState()

        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(st.last_judge_basis, "estimate")
        self.assertEqual(st.last_judge_tokens, asm._estimator.estimate_messages(msgs))

    async def test_稳定注入不每轮重复计数(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp, max_context_window=1_000_000, compress_turns=999)
        asm.add_source(_FixedSource("CLAUDE.md 里的项目规范 " * 20))
        msgs = make_turns(2)
        st = CompressionState()
        st.note_usage(5000, mark=len(msgs), revision=0)

        await asm.assemble(msgs, state=st, revision=0)
        self.assertGreater(st.last_judge_tokens, 5000, "第一轮注入要算进判定")

        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(
            st.last_judge_tokens, 5000,
            "同样的注入已经包含在基线里，第二轮不该再加一份",
        )

    async def test_注入变大时只算增量(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp, max_context_window=1_000_000, compress_turns=999)
        src = _FixedSource("x" * 400)
        asm.add_source(src)
        msgs = make_turns(2)
        st = CompressionState()
        st.note_usage(5000, mark=len(msgs), revision=0)

        await asm.assemble(msgs, state=st, revision=0)
        # 第一轮之后模型回报真值（含当时的 100 token 注入）→ 这才是基线该有的样子
        st.note_usage(st.last_judge_tokens, mark=len(msgs), revision=0)
        baseline = st.last_judge_tokens

        src._text = "x" * 800        # 注入内容变长
        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(
            st.last_judge_tokens, baseline + 100,
            "注入变长只补差值（旧的那份已经在基线里）",
        )


# ── L1 内容级清理（W4b-T1）────────────────────────────────────

def make_read_rounds(
    n: int, *, name: str = "read_file", start: int = 0, content_len: int = 0
) -> list[Message]:
    """n 个只读工具回合：每个回合 = assistant(tool_call) + tool 结果。"""
    msgs: list[Message] = []
    for i in range(start, start + n):
        msgs.append(AssistantMessage(
            content=None,
            tool_calls=[ToolCall(id=f"t{i}", name=name, arguments={"file_path": f"f{i}.py"})],
        ))
        msgs.append(ToolMessage(tool_call_id=f"t{i}", content=f"content-{i}" + "x" * content_len))
    return msgs


def read_history(n_rounds: int = 10, *, name: str = "read_file") -> list[Message]:
    """一个用户轮 + n 个工具回合（W4b 真机场景的形态）。"""
    msgs: list[Message] = [SystemMessage(content="sys"), UserMessage(content="读源码并总结")]
    msgs.extend(make_read_rounds(n_rounds, name=name))
    return msgs


class TestL1CleanToolOutputs(unittest.TestCase):
    def test_默认保留数与_RunConfig_一致(self):
        """防漂移：模块默认值必须等于配置默认值。"""
        self.assertEqual(KEEP_RECENT, RunConfig().keep_recent_tool_results)

    def test_幂等_第二次无变化(self):
        msgs = make_read_rounds(8)
        once, changed1 = clean_tool_outputs(msgs)
        twice, changed2 = clean_tool_outputs(once)
        self.assertTrue(changed1)
        self.assertFalse(changed2)
        self.assertEqual(once, twice)

    def test_保留最近五个(self):
        msgs = make_read_rounds(8)
        out, changed = clean_tool_outputs(msgs)
        self.assertTrue(changed)
        snipped = [m.tool_call_id for m in out if isinstance(m, ToolMessage)
                   and m.content == SNIP_PLACEHOLDER]
        self.assertEqual(snipped, ["t0", "t1", "t2"])
        kept = [m.tool_call_id for m in out if isinstance(m, ToolMessage)
                and m.content.startswith("content-")]
        self.assertEqual(kept, ["t3", "t4", "t5", "t6", "t7"])

    def test_run_shell_永不剪(self):
        msgs = make_read_rounds(3, name="run_shell")
        out, changed = clean_tool_outputs(msgs)
        self.assertFalse(changed)
        self.assertEqual(
            [m.content for m in out if isinstance(m, ToolMessage)],
            ["content-0", "content-1", "content-2"],
        )

    def test_保护边界内的结果不剪(self):
        """B16：`protect_from` 之后（当前用户轮）的结果一律不动。

        10 个回合，结果在下标 1,3,…,19；`protect_from=10` 把后 5 个划进"当前轮"。
        旧轮候选只剩 t0–t4，再按 keep_recent=2 保留最近 2 个 → 剪掉 t0/t1/t2。
        """
        msgs = make_read_rounds(10)
        out, changed = clean_tool_outputs(msgs, keep_recent=2, protect_from=10)
        self.assertTrue(changed)
        snipped = [m.tool_call_id for m in out if isinstance(m, ToolMessage)
                   and m.content == SNIP_PLACEHOLDER]
        self.assertEqual(snipped, ["t0", "t1", "t2"])
        intact = [m.tool_call_id for m in out if isinstance(m, ToolMessage)
                  and m.content != SNIP_PLACEHOLDER]
        self.assertEqual(intact, ["t3", "t4", "t5", "t6", "t7", "t8", "t9"],
                         "t5–t9 属于当前轮，即使超出 keep_recent 也原样保留")

    def test_保护边界覆盖整段历史时不剪(self):
        msgs = make_read_rounds(6)
        out, changed = clean_tool_outputs(msgs, keep_recent=1, protect_from=0)
        self.assertFalse(changed)
        self.assertEqual(out, msgs)

    def test_超长只读结果被截断且幂等(self):
        msgs: list[Message] = [
            AssistantMessage(content=None, tool_calls=[ToolCall(id="t0", name="read_file", arguments={})]),
            ToolMessage(tool_call_id="t0", content="a" * 30_000),
        ]
        out, changed = clean_tool_outputs(msgs)
        self.assertTrue(changed)
        self.assertLess(len(out[1].content), 15_000)
        self.assertIn("truncated", out[1].content)
        _, changed2 = clean_tool_outputs(out)
        self.assertFalse(changed2)

    def test_识别旧占位符(self):
        """老会话里已是旧文案，恢复后不应被反复改写。"""
        msgs = [
            AssistantMessage(content=None, tool_calls=[ToolCall(id="t0", name="read_file", arguments={})]),
            ToolMessage(tool_call_id="t0", content="[Content snipped - re-read if needed]"),
        ]
        out, changed = clean_tool_outputs(msgs)
        self.assertFalse(changed)
        self.assertEqual(out[1].content, "[Content snipped - re-read if needed]")

    def test_全是非可剪内容时无变化(self):
        msgs = make_turns(3)
        out, changed = clean_tool_outputs(msgs)
        self.assertFalse(changed)
        self.assertEqual(out, msgs)


class TestL1InAssembler(unittest.IsolatedAsyncioTestCase):
    def make(self, tmp, **kw) -> ContextAssembler:
        # 大窗口 + 高轮次阈值 → 只跑 L1，不触发结构压缩
        base = dict(max_context_window=1_000_000, compress_turns=999, compress_force_turns=999)
        base.update(kw)
        return ContextAssembler(
            config=cfg(**base), archiver=CompactArchiver(paths=tmp_paths(tmp))
        )

    @staticmethod
    def two_turns(n_old: int = 8, n_now: int = 2, *, content_len: int = 0) -> list[Message]:
        """旧轮有 n_old 个只读回合（可剪），当前轮有 n_now 个（B16：不剪）。"""
        msgs: list[Message] = [SystemMessage(content="sys"), UserMessage(content="旧问题")]
        msgs.extend(make_read_rounds(n_old, content_len=content_len))
        msgs.append(UserMessage(content="新问题"))
        msgs.extend(make_read_rounds(n_now, start=100, content_len=content_len))
        return msgs

    async def test_L1_写回_canonical(self):
        asm = self.make(tempfile.mkdtemp())
        msgs = self.two_turns()
        await asm.assemble(msgs)
        snipped = [m for m in msgs if isinstance(m, ToolMessage) and m.content == SNIP_PLACEHOLDER]
        self.assertEqual(len(snipped), 3, "旧轮的 8 个只读结果里最旧 3 个必须被就地清理")
        self.assertEqual(len(asm.archiver.list_archives("session")), 0, "L1 不归档")

    async def test_当前轮的结果永不被剪(self):
        """B16：轮内结果 = 活的工作记忆；抹掉它模型只会重读（36 次调用 / 23 个唯一目标的根因）。"""
        asm = self.make(tempfile.mkdtemp())
        msgs = self.two_turns(n_old=8, n_now=6)
        await asm.assemble(msgs)
        now = [m for m in msgs[-12:] if isinstance(m, ToolMessage)]
        self.assertEqual(len(now), 6)
        self.assertTrue(
            all(m.content != SNIP_PLACEHOLDER for m in now),
            "当前轮的 6 个结果必须原样保留，即使超过 keep_recent_tool_results=5",
        )

    async def test_L1_不动_usage_基线与计数(self):
        asm = self.make(tempfile.mkdtemp())
        msgs = self.two_turns()
        st = CompressionState()
        st.note_usage(1234, mark=len(msgs), revision=0)
        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(st.baseline_tokens, 1234)
        self.assertEqual(st.baseline_mark, len(msgs))
        self.assertEqual(len(asm.archiver.list_archives("session")), 0, "没触发结构压缩")

    async def test_L1_后判定值反映清理后的量(self):
        """口径一致：判定用的 token 数必须是**清理之后**的值，否则会误触发结构压缩。"""
        asm = self.make(tempfile.mkdtemp())
        msgs = self.two_turns(n_old=8, n_now=2, content_len=2000)
        before = asm._estimator.estimate_messages(list(msgs))
        st = CompressionState()
        await asm.assemble(msgs, state=st, revision=0)
        after = asm._estimator.estimate_messages(msgs)
        self.assertLess(after, before, "L1 必须先于判定生效，把历史真的变小")
        self.assertEqual(
            st.last_judge_tokens, after + st.last_injection_tokens,
            "判定值必须等于「清理后的历史 + 本轮注入」",
        )


# ── 记账正确性：空删 / 每轮一次 / pinned（W4b-T3）──────────────

class TestBookkeeping(unittest.IsolatedAsyncioTestCase):
    def make(self, tmp, **kw) -> ContextAssembler:
        base = dict(max_context_window=32000, compress_turns=999, compress_force_turns=999)
        base.update(kw)
        return ContextAssembler(
            config=cfg(**base), archiver=CompactArchiver(paths=tmp_paths(tmp))
        )

    def read_history(self, n_rounds: int = 10, *, name: str = "read_file") -> list[Message]:
        return read_history(n_rounds, name=name)

    async def test_空删不归档不记账(self):
        """超了阈值但没有任何可删内容 → 不归档、不重置计数、不失效基线（需求 §5.5）。"""
        asm = self.make(tempfile.mkdtemp())
        msgs = make_turns(2)          # 纯文本两轮：没有工具回合，也没有旧轮到该丢
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)

        out = await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(len(asm.archiver.list_archives("session")), 0)
        self.assertLess(st.last_compress_at, 0, "压缩计数没提交")
        self.assertTrue(st.is_baseline_valid(revision=0), "基线没被动过")
        self.assertEqual(out, msgs)

    async def test_同一用户轮只压一次(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        msgs = self.read_history(10)
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)

        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)
        self.assertTrue(st.turn_compress_done)

        # 同一轮里又读了几个文件（轮数没变）→ 不再压第二次
        msgs.extend(make_read_rounds(5, start=100))
        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(
            len(asm.archiver.list_archives("session")), 1, "同一用户轮只压一次"
        )

    async def test_新的用户轮会重开闸门(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        msgs = self.read_history(10)
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)
        await asm.assemble(msgs, state=st, revision=0)
        self.assertTrue(st.turn_compress_done)

        msgs.append(UserMessage(content="再来一轮"))
        msgs.extend(make_read_rounds(10, start=200))
        await asm.assemble(msgs, state=st, revision=0)
        self.assertFalse(st.turn_compress_done, "新用户轮 → 允许再压一次")

    async def test_pinned_工具回合不被删除(self):
        tmp = tempfile.mkdtemp()
        asm = ContextAssembler(
            config=cfg(max_context_window=32000, compress_turns=999, compress_force_turns=999),
            archiver=CompactArchiver(paths=tmp_paths(tmp)),
            pinned_tools={"todo_write"},
        )
        msgs = self.read_history(10, name="todo_write")
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)

        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(len(asm.archiver.list_archives("session")), 0, "没有可删的回合")
        kept_ids = [m.tool_call_id for m in msgs if isinstance(m, ToolMessage)]
        self.assertEqual(len(kept_ids), 10, "todo 回合全部保留")

    async def test_压缩后归档元信息带删除统计(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        msgs = self.read_history(10)
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)

        await asm.assemble(msgs, state=st, revision=0)
        meta = asm.archiver.list_archives("session")[0]
        self.assertEqual(meta["trigger"], "trigger")
        self.assertGreater(meta["dropped_tool_rounds"], 0)
        self.assertEqual(meta["dropped_turns"], 0)

    async def test_复现真机场景_force_不再空压缩(self):
        """2 轮 / 几十条 / 32k 窗口：旧实现在这里 `dropped=[]` 却照样写归档、
        重置计数，模型随后反复重读同一批文件（W4b 的起因场景）。"""
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp, max_context_window=32000, compress_force_turns=999,
                        keep_recent_force=3, keep_recent_tool_rounds=5)
        msgs: list[Message] = [SystemMessage(content="sys"), UserMessage(content="仓库里有哪些文件")]
        msgs.extend(make_read_rounds(3))
        msgs.append(UserMessage(content="读 src 下面的源码并总结"))
        msgs.extend(make_read_rounds(15, start=10))
        before = len(msgs)
        st = CompressionState()
        st.note_usage(31000, mark=len(msgs), revision=0)      # 31000/32000 > 0.95 → force

        await asm.assemble(msgs, state=st, revision=0)

        archives = asm.archiver.list_archives("session")
        self.assertEqual(len(archives), 1)
        self.assertEqual(archives[0]["trigger"], "force")
        self.assertGreater(archives[0]["dropped_tool_rounds"], 0, "这次真的删掉了东西")
        self.assertLess(len(msgs), before)
        # 删的是工具噪音：两条用户消息都还在，对话结构不塌
        self.assertEqual(
            [m.content for m in msgs if isinstance(m, UserMessage)],
            ["仓库里有哪些文件", "读 src 下面的源码并总结"],
        )


# ── 压缩边界标记（W4b-T4）────────────────────────────────────

class TestBoundaryMarker(unittest.IsolatedAsyncioTestCase):
    def make(self, tmp, **kw) -> ContextAssembler:
        base = dict(max_context_window=32000, compress_turns=999, compress_force_turns=999)
        base.update(kw)
        return ContextAssembler(
            config=cfg(**base), archiver=CompactArchiver(paths=tmp_paths(tmp))
        )

    @staticmethod
    def markers(msgs: list[Message]) -> list[int]:
        return [i for i, m in enumerate(msgs)
                if isinstance(m, SystemMessage) and "[compacted" in m.content]

    async def test_标记落在最靠前的删除位置(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp)
        msgs = read_history(10)          # [sys, user, r0..r9]
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)

        await asm.assemble(msgs, state=st, revision=0)

        idx = self.markers(msgs)
        self.assertEqual(idx, [2], "标记插在被删回合开始的位置，而不是历史开头")
        self.assertEqual(msgs[0].content, "sys", "原来的 system 前缀没被顶掉")
        marker = msgs[2].content
        self.assertIn("trigger=trigger", marker)
        self.assertIn("dropped 5 tool rounds / 0 turns", marker)
        self.assertIn("snapshot #1", marker)

    async def test_标记能在_序列化后保留(self):
        m = boundary_message(
            trigger="force", dropped_tool_rounds=3, dropped_turns=1, archive_seq=2
        )
        self.assertEqual(message_from_dict(message_to_dict(m)), m)

    async def test_标记随所在轮一起被删(self):
        tmp = tempfile.mkdtemp()
        asm = self.make(tmp, keep_recent_turns=1)
        msgs = read_history(10)
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)
        await asm.assemble(msgs, state=st, revision=0)
        self.assertEqual(self.markers(msgs), [2])

        # 新的用户轮进来 → 第 1 轮（连同里面的标记）被整轮丢掉
        msgs.append(UserMessage(content="再来一轮"))
        msgs.extend(make_read_rounds(3, start=300))
        st.note_usage(29000, mark=len(msgs), revision=0)
        await asm.assemble(msgs, state=st, revision=0)

        idx = self.markers(msgs)
        self.assertEqual(len(idx), 1, "旧标记随轮消失，新标记只有一条")
        self.assertEqual(idx, [1], "新标记在新的删除位置（system 前缀之后）")


class TestCancelDuringSummary(unittest.IsolatedAsyncioTestCase):
    """中断 × 压缩摘要（W6 §6 唯一没覆盖的组合）。

    ESC = 取消那一跳（`CancelledError`），而压缩里唯一会等几秒的正是摘要。
    `_do_compress` 的原子性口径是固定的三步：**先落盘 → 再 await 摘要 → 最后一步才改内存**。
    所以取消发生在摘要期间时，必须满足：

    - 历史**逐字不变**（没有半压缩状态）、压缩计数未提交；
    - `CancelledError` 照常向上传播 —— 不能被"摘要失败 → 只丢不摘"那条 except 吞掉；
    - 只多留一份**全量**归档快照（压缩前的完整备份，留着无害）。

    外加一条反面：取消不能留下死状态 —— 同一轮里再压一次要能正常压完。
    """

    def make(self, tmp, summarizer):
        return ContextAssembler(
            config=cfg(max_context_window=32000, compress_turns=999,
                       compress_force_turns=999),
            archiver=CompactArchiver(paths=tmp_paths(tmp)),
            summarizer=summarizer,
        )

    def history_ready_to_compress(self) -> tuple[list[Message], CompressionState]:
        """20 轮纯文本 + 过水位：L2(b) 要丢旧轮 → 必须走摘要。"""
        msgs = make_turns(20)
        st = CompressionState()
        st.note_usage(29000, mark=len(msgs), revision=0)
        return msgs, st

    async def test_摘要期间取消_历史与计数都不动(self):
        tmp = tempfile.mkdtemp()
        started = asyncio.Event()

        async def hanging_summarizer(chunks):
            started.set()
            await asyncio.sleep(3600)

        asm = self.make(tmp, hanging_summarizer)
        msgs, st = self.history_ready_to_compress()
        before = list(msgs)

        task = asyncio.ensure_future(asm.assemble(msgs, state=st, revision=0))
        await asyncio.wait_for(started.wait(), timeout=5)   # 已经进到摘要里
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(msgs, before, "历史逐字不变")
        self.assertFalse(st.turn_compress_done, "计数未提交 → 本轮还能再压")
        self.assertTrue(st.is_baseline_valid(revision=0), "基线没被动过")
        archives = asm.archiver.list_archives("session")
        self.assertEqual(len(archives), 1, "快照先落盘（这是唯一的副作用）")
        self.assertEqual(archives[0]["turns_count"], 20, "快照是全量的，不是半压缩状态")

    async def test_取消后同一轮还能重新压缩(self):
        """取消不留死状态：同一条历史再压一次要能正常压完。"""
        tmp = tempfile.mkdtemp()
        started = asyncio.Event()
        calls = {"n": 0}

        async def flaky_summarizer(chunks):
            calls["n"] += 1
            if calls["n"] == 1:
                started.set()
                await asyncio.sleep(3600)
            return "旧轮的摘要"

        asm = self.make(tmp, flaky_summarizer)
        msgs, st = self.history_ready_to_compress()
        n_before = len(msgs)

        task = asyncio.ensure_future(asm.assemble(msgs, state=st, revision=0))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        await asm.assemble(msgs, state=st, revision=0)      # 重试
        self.assertLess(len(msgs), n_before, "这次真的压下去了")
        self.assertTrue(st.turn_compress_done)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(asm.archiver.list_archives("session")), 2,
                         "两次各归档一次（第一次那份是全量备份）")


if __name__ == "__main__":
    unittest.main()
