"""W6-T8：压缩与上下文的可见性。

覆盖四件事（每件都对应需求 §5.5 / §5.6 的一条）：
1. 压缩**期间**有等待提示、**之后**有结果行（事件 → presenter → 屏幕）
2. 上报端口 → 事件 的翻译（`_CompressEventAdapter`）与"上报坏了不毁压缩"
3. 手动 `/compact` 的语义：不受自动路径的闸门影响、没东西可压时说清原因
4. `/status` 的占用行与 `/history` 的来源标注
"""
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from rich.console import Console

from mini_claude.config.run import RunConfig
from mini_claude.config.paths import StoragePaths
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.context.archiver import CompactArchiver
from mini_claude.context.assembler import ContextAssembler
from mini_claude.context.state import CompressionState
from mini_claude.core.events import ContextCompressed, ContextCompressStarted
from mini_claude.core.protocols import CompressReport
from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    UserMessage,
)
from mini_claude.core.run import Run
from mini_claude.entrypoints import commands as commands_mod
from mini_claude.entrypoints.commands import cmd_status, handle_repl_command
from mini_claude.entrypoints.repl import sync_archive_namespace
from mini_claude.models.mock import MockModel
from mini_claude.runtime.loop import _CompressEventAdapter
from mini_claude.session.manager import SessionManager
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter, RichPresenter, compress_line, fmt_tokens
from mini_claude.transport.screen import Screen
from tests.terminal import Terminal, TerminalFile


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
        compress_turns=3,
        compress_force_turns=999,   # 只走"触发"路径，避免混入 force 语义
        keep_recent_turns=2,
        keep_recent_manual=8,
        compress_cooldown=0,
        retry_attempts=0,
    )
    base.update(kw)
    return RunConfig(**base)


def tmp_paths(root) -> StoragePaths:
    return StoragePaths(root=Path(root))


# ── 1. 文案层 ────────────────────────────────────────────────

class TestText(unittest.TestCase):
    def test_fmt_tokens(self):
        self.assertEqual(fmt_tokens(0), "0")
        self.assertEqual(fmt_tokens(850), "850")
        self.assertEqual(fmt_tokens(1600), "1.6k")
        self.assertEqual(fmt_tokens(18200), "18.2k")
        self.assertEqual(fmt_tokens(1_000_000), "1.0m")

    def test_结果行_自动(self):
        line = compress_line(ContextCompressed(
            run_id="r1", kind="auto", removed_messages=12, removed_tool_rounds=3,
            freed_tokens=1600, summary_used=False,
        ))
        self.assertEqual(
            line.plain,
            "⧉ 压缩上下文：移除 3 个工具回合 / 12 条消息（约 -1.6k tokens）",
        )

    def test_结果行_手动_没有工具回合时只说消息(self):
        line = compress_line(ContextCompressed(
            run_id="r1", kind="manual", removed_messages=4, removed_tool_rounds=0,
            freed_tokens=0, summary_used=True,
        ))
        self.assertEqual(line.plain, "⧉ 手动压缩上下文：移除 4 条消息 + 摘要")

    def test_结果行是Text对象(self):
        """返回 `Text` 而不是 markup 串：内容将来带方括号也不会被 Rich 当标签吃掉。"""
        from rich.text import Text

        line = compress_line(ContextCompressed(
            run_id="r1", kind="auto", removed_messages=1, removed_tool_rounds=0,
            freed_tokens=0, summary_used=False,
        ))
        self.assertIsInstance(line, Text)


# ── 2. 屏幕：压缩期间 / 之后 ──────────────────────────────────

class TestPresenterCompress(unittest.TestCase):
    def _screen(self, height: int = 12):
        term = Terminal(width=70, height=height)
        screen = Screen(Console(
            file=TerminalFile(term), force_terminal=True, width=70, height=height, no_color=True,
        ))
        # busy 会起刷新线程、Live 会换掉 sys.stdout —— 用完必须收干净
        self.addCleanup(screen.set_busy, None)
        self.addCleanup(screen.end_stream)
        return screen, term

    def test_压缩期间有等待提示(self):
        """需求 §5.5 的硬要求：摘要要调模型（几秒），这期间屏幕不许静止。"""
        screen, term = self._screen()
        presenter = RichPresenter(screen=screen)
        presenter(ContextCompressStarted(run_id="r1", kind="auto", ratio=0.83))
        self.assertEqual(screen.busy, "正在压缩上下文…")
        self.assertIn("正在压缩上下文", term.text())

    def test_压缩结束后提示被结果行替换(self):
        screen, term = self._screen()
        presenter = RichPresenter(screen=screen)
        presenter(ContextCompressStarted(run_id="r1", kind="auto", ratio=0.83))
        presenter(ContextCompressed(
            run_id="r1", kind="auto", removed_messages=12, removed_tool_rounds=3,
            freed_tokens=1600, summary_used=True,
        ))
        self.assertIsNone(screen.busy, "结果行出现后等待提示必须收掉（不留残影）")
        self.assertIn("⧉ 压缩上下文：移除 3 个工具回合 / 12 条消息（约 -1.6k tokens） + 摘要", term.text())

    def test_纯裁剪只发完成事件也不会漏结果行(self):
        """L1/L2(a) 不调模型 → 没有 started，但结果行不能少。"""
        screen, term = self._screen()
        presenter = RichPresenter(screen=screen)
        presenter(ContextCompressed(
            run_id="r1", kind="manual", removed_messages=2, removed_tool_rounds=1,
            freed_tokens=900, summary_used=False,
        ))
        self.assertIn("⧉ 手动压缩上下文：移除 1 个工具回合 / 2 条消息（约 -900 tokens）", term.text())


# ── 3. 上报端口 → 事件 ───────────────────────────────────────

class TestReporterPort(unittest.IsolatedAsyncioTestCase):
    def _asm(self, tmp, reporter, summarizer=None) -> ContextAssembler:
        return ContextAssembler(
            config=cfg(),
            archiver=CompactArchiver(paths=tmp_paths(tmp)),
            summarizer=summarizer,
            reporter=reporter,
        )

    async def test_需要摘要时先报开始再报完成(self):
        async def fake_summary(dropped):
            return "SUMMARY"

        events: list = []
        asm = self._asm(tempfile.mkdtemp(), _CompressEventAdapter(events.append), fake_summary)
        msgs = make_turns(5)                 # 活跃 5 ≥ 3 → 触发
        await asm.assemble(msgs)

        self.assertEqual(
            [type(e).__name__ for e in events],
            ["ContextCompressStarted", "ContextCompressed"],
        )
        started, done = events
        self.assertEqual(started.kind, "auto")
        self.assertIsNotNone(started.ratio)
        self.assertLess(started.ratio, 0.05)
        self.assertEqual(done.kind, "auto")
        self.assertEqual(done.removed_messages, 6)               # 5 轮 → 保 2 轮，丢 3 轮×2 条
        self.assertGreater(done.freed_tokens, 0)
        self.assertTrue(done.summary_used)

    async def test_没有摘要器就不报开始(self):
        """`started` 的语义是"马上要等模型了"；不调模型时报它只会让 UI 白闪一下。"""
        events: list = []
        asm = self._asm(tempfile.mkdtemp(), _CompressEventAdapter(events.append))
        await asm.assemble(make_turns(5))
        self.assertEqual([type(e).__name__ for e in events], ["ContextCompressed"])
        self.assertFalse(events[0].summary_used)

    async def test_摘要失败仍报完成且标记未用摘要(self):
        async def boom(dropped):
            raise TimeoutError("summary timeout")

        events: list = []
        asm = self._asm(tempfile.mkdtemp(), _CompressEventAdapter(events.append), boom)
        await asm.assemble(make_turns(5))
        self.assertEqual(len(events), 2)
        self.assertTrue(events[1].removed_messages > 0, "摘要失败也要压下去（只丢不摘）")
        self.assertFalse(events[1].summary_used)

    async def test_上报抛错不毁掉压缩(self):
        """观测的 bug 不该毁掉压缩本身（与 CompressObserver 同款约定）。"""
        class Boom:
            def started(self, kind, ratio):
                raise RuntimeError("boom")

            def finished(self, report):
                raise RuntimeError("boom")

        tmp = tempfile.mkdtemp()
        asm = self._asm(tmp, Boom())
        msgs = make_turns(5)
        await asm.assemble(msgs)
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)
        self.assertEqual(len(msgs), 1 + 2 * 2 + 1)      # 真的压了

    async def test_手动压缩的事件标成手动(self):
        events: list = []
        asm = self._asm(tempfile.mkdtemp(), _CompressEventAdapter(events.append))
        await asm.force_compress(make_turns(12))
        self.assertEqual([e.kind for e in events], ["manual"])

    async def test_安全区一次事件都不发(self):
        events: list = []
        asm = self._asm(tempfile.mkdtemp(), _CompressEventAdapter(events.append))
        await asm.assemble(make_turns(2))
        self.assertEqual(events, [])


# ── 4. 真 loop 接线（压缩事件确实流到事件流里） ────────────────

class TestLoopWiring(unittest.IsolatedAsyncioTestCase):
    async def test_run期间压缩事件带run_id(self):
        """端到端：真 loop + 真 assembler + MockModel，压缩事件必须出现在事件流里。"""
        tmp = tempfile.mkdtemp()
        events: list = []
        session = SessionManager("sys", session_id="s1")
        session.history[:] = make_turns(6)

        run_config = cfg(
            max_context_window=2000, compress_threshold=0.5, compress_turns=3,
            keep_recent_turns=1, compress_force_turns=999,
        )
        with mock.patch("mini_claude.context.archiver.DEFAULT_PATHS", tmp_paths(tmp)):
            loop = create_agent(
                config=AgentConfig(
                    model=ModelConfig(name="mock"), system_prompt="s",
                    tools=["read_file"], permission_mode="default",
                ),
                run_config=run_config,
                approval=AutoApproveHandler(),
                presenter=NullPresenter(),
                # 摘要那次调用先消耗脚本第一项
                model=MockModel(["SUMMARY", "done"]),
                checkpoint_root=tmp,
            )
        loop._event_sink = events.append

        await loop.run(Run(run_id="r1", task="任务", cwd=Path(tmp)), "任务", "sys", session=session)

        names = [type(e).__name__ for e in events]
        self.assertIn("ContextCompressStarted", names)
        self.assertIn("ContextCompressed", names)
        # 顺序：Run 开着 → 压缩 → 模型调用（压缩发生在第一次模型调用之前）
        self.assertLess(names.index("ContextCompressed"), names.index("ModelCallStarted"))
        self.assertTrue(all(e.run_id == "r1" for e in events if isinstance(
            e, (ContextCompressStarted, ContextCompressed))))
        done = next(e for e in events if isinstance(e, ContextCompressed))
        self.assertEqual(done.kind, "auto")
        # 6 轮历史 + 本轮的 task（还没回答，算第 7 轮）→ 保最近 1 轮 → 丢 6 轮 = 12 条
        self.assertEqual(done.removed_messages, 12)
        self.assertEqual(names[-1], "RunCompleted")
        self.assertEqual(events[-1].status.value, "completed")

    async def test_还没有run时手动压缩用兜底id(self):
        """`/compact` 可能发生在本次进程的任何 Run 之前（`--resume` 后直接敲）：
        兜底 id 而不是空串 —— 空串会让轨迹落进一个叫 `.jsonl` 的怪文件。"""
        events: list = []
        adapter = _CompressEventAdapter(events.append)
        adapter.finished(CompressReport(
            kind="manual", removed_messages=1, removed_tool_rounds=0,
            freed_tokens=10, summary_used=False,
        ))
        self.assertEqual(events[0].run_id, "session")
        self.assertEqual(events[0].kind, "manual")

    async def test_run会改写适配器的run_id(self):
        """同一个适配器跟着 run 走：压缩事件属于它发生的那次运行。"""
        events: list = []
        adapter = _CompressEventAdapter(events.append)
        adapter.run_id = "r7"
        adapter.started("auto", 0.83)
        self.assertEqual(events[0].run_id, "r7")


# ── 5. 轨迹 ──────────────────────────────────────────────────

class TestTrajectory(unittest.TestCase):
    """压缩事件要能落盘并读回来 —— 否则"可复盘"只是事件类的存在感。"""

    def test_事件落盘后可渲染(self):
        import json

        from mini_claude.observability.recorder import JsonlRecorder, event_to_dict
        from mini_claude.observability.tracing import load_events_from_file, render_trajectory

        tmp = tempfile.mkdtemp()
        rec = JsonlRecorder(runs_dir=tmp)
        rec(ContextCompressStarted(run_id="r1", kind="auto", ratio=0.83))
        rec(ContextCompressed(
            run_id="r1", kind="auto", removed_messages=12, removed_tool_rounds=3,
            freed_tokens=1600, summary_used=True,
        ))
        path = Path(tmp) / time.strftime("%Y-%m-%d") / "r1.jsonl"
        # 读方入口会跳过首行的版本头（W6-T11）；原始首行是 header 而不是事件
        self.assertEqual(json.loads(path.read_text().splitlines()[0])["type"], "header")

        events = load_events_from_file(path)
        self.assertEqual([e["type"] for e in events],
                         ["ContextCompressStarted", "ContextCompressed"])
        out = render_trajectory(events)
        self.assertIn("compressing context (auto @83%)", out)
        self.assertIn("compacted (auto): -3 tool rounds / 12 msgs (~1600 tok) +summary", out)
        # 兜底字段：没有 ratio 也不能炸（手动路径算不出占比时就是 None）
        self.assertIn("(manual)", render_trajectory([event_to_dict(
            ContextCompressStarted(run_id="r1", kind="manual", ratio=None))]))


# ── 6. 命令层 ────────────────────────────────────────────────

class _CmdLoop:
    """命令层最小桩：真实 loop 有的两个东西（assembler + 会话状态兜底）。"""

    def __init__(self, asm) -> None:
        self._assembler = asm

    def ensure_session_state(self, session) -> None:
        if getattr(session, "state", None) is None:
            session.state = CompressionState()


class TestCompactCommand(unittest.IsolatedAsyncioTestCase):
    def _setup(self, turns: int, *, ensure: bool = True, **cfg_kw):
        tmp = tempfile.mkdtemp()
        asm = ContextAssembler(config=cfg(**cfg_kw), archiver=CompactArchiver(paths=tmp_paths(tmp)))
        loop = _CmdLoop(asm)
        session = SessionManager("sys", session_id="s1")
        session.history[:] = make_turns(turns)
        if ensure:
            loop.ensure_session_state(session)
        return loop, asm, session

    async def _run_cmd(self, loop, session, line: str) -> str:
        buf = io.StringIO()
        original = commands_mod._console
        commands_mod._console = Console(file=buf, force_terminal=False, width=100, no_color=True)
        try:
            self.assertTrue(await handle_repl_command(loop, session, line))
        finally:
            commands_mod._console = original
        return buf.getvalue()

    async def test_手动压缩不受自动闸门影响(self):
        """`turn_compress_done` 被自动压缩设成 True 时，`/compact` 仍必须有效。

        实现上手动路径压根不查那道闸门（只有 `_maybe_compress` 查），
        所以这条测试是**不变式**而不是回归：将来谁把闸门加到 `force_compress` 里，
        这里会立刻红 —— 手动是显式意图，不该被"本轮已压过"挡住。
        """
        loop, asm, session = self._setup(12)
        session.state.turn_compress_done = True     # 自动路径刚压过留下的门闸
        await self._run_cmd(loop, session, "/compact")
        self.assertEqual(len(asm.archiver.list_archives("session")), 1)
        self.assertEqual(len(session.history), 1 + 8 * 2 + 1)   # keep_recent_manual=8 + 边界标记

    async def test_没东西可压时给出原因与占用(self):
        loop, asm, session = self._setup(3)          # 3 轮 < keep_recent_manual=8
        out = await self._run_cmd(loop, session, "/compact")
        self.assertEqual(len(asm.archiver.list_archives("session")), 0)
        self.assertIn("无需压缩", out)
        self.assertIn("保留最近 8 轮 / 5 个工具回合", out)
        self.assertNotIn("nothing to compact", out)

    async def test_手动压缩用会话自己的状态(self):
        """状态必须来自 session（不是 assembler 的默认单例），否则计的是别人的账。

        `/compact` 可能发生在"这次进程还没跑过任何一轮"的时候（`--resume` 进来直接敲），
        那时 session 还没有状态 —— 命令要自己把它准备好。
        """
        loop, asm, session = self._setup(12, ensure=False)
        self.assertIsNone(session.state)
        await self._run_cmd(loop, session, "/compact")
        self.assertIsNotNone(session.state, "命令要自己把会话状态准备好")
        self.assertEqual(session.state.accumulated, 8)       # 保留轮数写进了会话状态
        # assembler 的默认状态（进程级单例）一个数都不该动：动了就是串了别的会话的账
        self.assertEqual(asm._default_state.accumulated, 0)
        self.assertFalse(asm._default_state.turn_compress_done)

    async def test_已被L1清空的工具回合可以手动丢掉(self):
        """需求 §5.6 的 b：窗口内只剩占位符的回合信息量为零，手动路径允许丢。"""
        from mini_claude.context.compressor import SNIP_PLACEHOLDER
        from mini_claude.core.messages import ToolCall, ToolMessage

        loop, asm, session = self._setup(2)
        session.history[:] = [
            SystemMessage(content="sys"),
            UserMessage(content="req"),
            AssistantMessage(content=None, tool_calls=[
                ToolCall(id="c1", name="read_file", arguments={"file_path": "a.py"}),
            ]),
            ToolMessage(tool_call_id="c1", content=SNIP_PLACEHOLDER),
            AssistantMessage(content="读完了"),
            UserMessage(content="req2"),
            AssistantMessage(content="answer2"),
        ]
        await self._run_cmd(loop, session, "/compact")
        self.assertEqual(len(asm.archiver.list_archives("session")), 1, "占位符回合该被丢掉")
        self.assertFalse(any("a.py" in (m.content or "") for m in session.history))


class TestCompactOnScreen(unittest.IsolatedAsyncioTestCase):
    """真 loop + 真 presenter + 模拟终端：`/compact` 的整条链（命令 → 状态 → 事件 → 屏幕）。

    前面两组是分开测的（端口 / 命令桩），这一条专门锁"接起来还对" —— 少了适配器接线、
    或者命令把自己的文案打两遍，都只有串起来才看得出来。
    """

    async def test_手动压缩的结果行出现在屏幕上(self):
        term = Terminal(width=80, height=12)
        screen = Screen(Console(
            file=TerminalFile(term), force_terminal=True, width=80, height=12, no_color=True,
        ))
        self.addCleanup(screen.set_busy, None)
        self.addCleanup(screen.end_stream)
        presenter = RichPresenter(screen=screen)

        tmp = tempfile.mkdtemp()
        with mock.patch("mini_claude.context.archiver.DEFAULT_PATHS", tmp_paths(tmp)):
            loop = create_agent(
                config=AgentConfig(
                    model=ModelConfig(name="mock"), system_prompt="s",
                    tools=["read_file"], permission_mode="default",
                ),
                run_config=cfg(),
                approval=AutoApproveHandler(),
                presenter=presenter,
                model=MockModel([]),
                checkpoint_root=tmp,
            )
        session = SessionManager("sys", session_id="s1")
        session.history[:] = make_turns(12)      # 12 轮 > keep_recent_manual=8 → 丢 4 轮
        # REPL 在换会话时做的事（`--resume` / `/resume`）：归档命名空间要跟会话走，
        # 否则这台机器上没跑过 Run 的会话会把快照写进默认命名空间
        self.assertEqual(loop._assembler.namespace, "session")
        sync_archive_namespace(loop, session)
        self.assertEqual(loop._assembler.namespace, "s1")

        self.assertTrue(await handle_repl_command(loop, session, "/compact"))

        self.assertIn("⧉ 手动压缩上下文：移除 8 条消息", term.text())
        self.assertNotIn("无需压缩", term.text())
        # 只播报一次（命令不再自己打印一份）
        self.assertEqual(term.text().count("⧉"), 1)
        self.assertEqual(len(loop._assembler.archiver.list_archives("s1")), 1)


class TestHistoryAndStatus(unittest.IsolatedAsyncioTestCase):
    async def _run_cmd(self, loop, session, line: str) -> str:
        buf = io.StringIO()
        original = commands_mod._console
        commands_mod._console = Console(file=buf, force_terminal=False, width=100, no_color=True)
        try:
            await handle_repl_command(loop, session, line)
        finally:
            commands_mod._console = original
        return buf.getvalue()

    async def test_history标注来源(self):
        tmp = tempfile.mkdtemp()
        asm = ContextAssembler(config=cfg(), archiver=CompactArchiver(paths=tmp_paths(tmp)))
        await asm.force_compress(make_turns(12))            # manual → 1 份归档
        loop = _CmdLoop(asm)
        session = SessionManager("sys", session_id="s1")
        out = await self._run_cmd(loop, session, "/history")
        self.assertIn("手动", out)
        self.assertNotIn("manual", out, "屏幕上不该出现内部 trigger 名")

    async def test_status有上下文占用行(self):
        tmp = tempfile.mkdtemp()
        asm = ContextAssembler(config=cfg(max_context_window=100000), archiver=CompactArchiver(paths=tmp_paths(tmp)))
        await asm.assemble(make_turns(2))                   # 判定跑一次，才有数
        buf = io.StringIO()
        original = commands_mod._console
        commands_mod._console = Console(file=buf, force_terminal=False, width=100, no_color=True)

        class _Plan:
            is_active = False
            path = None

        try:
            cmd_status(_CmdLoop(asm), None, _Plan(), "s1")
        finally:
            commands_mod._console = original
        out = buf.getvalue()
        self.assertIn("context", out)
        self.assertIn("/ 100.0k（", out)
        self.assertIn("安全档", out)
        self.assertIn("字符估算", out, "估算口径必须标明（需求 §5.5）")

    async def test_status在没判定过时说清楚(self):
        tmp = tempfile.mkdtemp()
        asm = ContextAssembler(config=cfg(), archiver=CompactArchiver(paths=tmp_paths(tmp)))
        buf = io.StringIO()
        original = commands_mod._console
        commands_mod._console = Console(file=buf, force_terminal=False, width=100, no_color=True)

        class _Plan:
            is_active = False
            path = None

        try:
            cmd_status(_CmdLoop(asm), None, _Plan(), "s1")
        finally:
            commands_mod._console = original
        self.assertIn("尚未判定", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
