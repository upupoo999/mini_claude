"""呈现层（`transport/`）：Screen + RichPresenter —— W6-T1 起。

三组关注点（后半部分是原 `test_ui.py` 的「呈现批」，按主题并进来的）：
1. **窗口**（Screen）：B13 回归 —— Live 的 renderable 必须永远不高于终端，且保留最新内容。
   为什么要有：`vertical_overflow="visible"` 时内容一旦高过终端，Rich 擦不掉已经滚出
   可视区的行，每帧把半成品推进回滚区（离线复现：12 行终端 / 40 行回答 → 同一行重复 30 次）。
2. **单一写入者**（Screen）：非交互时退化成纯文本（不建 Live）；`end_stream` 必须把状态
   清干净（否则下一个 T 的等待提示/待办会叠在残留状态上）。
3. **事件 → 显示**（RichPresenter）：工具行 / 耗时 / 失败原因 / 等待提示 / 收尾行。

渲染用例一律接在模拟终端或 `io.StringIO` 上 —— `RichPresenter()` 不传 screen 会自己
建 Console 写**真 stdout**，测试输出里会混进工具行（这也正是并这几条用例时顺手修的）。
"""
import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

from rich.console import Console
from rich.markdown import Markdown

from mini_claude.transport.screen import Screen
from tests.terminal import Terminal, TerminalFile


def _screen(rows: int = 12, *, interactive: bool = True) -> Screen:
    console = Console(
        file=io.StringIO(), force_terminal=interactive, width=60, height=rows,
        legacy_windows=False, no_color=True,
    )
    return Screen(console, interactive=interactive)


def _emu(rows: int = 8, width: int = 40, *, interactive: bool = True):
    """接在模拟终端上的 Screen —— 能"看见"屏幕上到底有什么。"""
    term = Terminal(width=width, height=rows)
    console = Console(
        file=TerminalFile(term), force_terminal=interactive, width=width, height=rows,
        no_color=True,
    )
    return term, Screen(console, interactive=interactive)


class TestScreenWindow(unittest.TestCase):
    def test_内容没超屏时原样返回(self):
        s = _screen(rows=12)
        s.push_stream("\n".join(f"line-{i:03d}" for i in range(5)))
        self.assertEqual(s.window(), s.stream_text)

    def test_内容超屏时只保留最后N行(self):
        s = _screen(rows=12)
        s.push_stream("\n".join(f"line-{i:03d}" for i in range(40)))
        win = s.window()
        self.assertLessEqual(len(win.splitlines()), 11, "窗口必须比终端矮 1 行")
        self.assertTrue(win.startswith("line-029"), "要保留最新的内容，不是开头")
        self.assertTrue(win.endswith("line-039"))

    def test_窗口高度口径(self):
        self.assertEqual(_screen(rows=12).stream_height(), 11)
        self.assertEqual(_screen(rows=2).stream_height(), 3, "再小的终端也留 3 行")


class TestScreenSingleWriter(unittest.TestCase):
    def test_交互模式建Live_且用crop兜底(self):
        s = _screen()
        self.assertIsNone(s.live, "未输出时不该有 Live")
        s.push_stream("hello")
        self.assertIsNotNone(s.live)
        self.assertEqual(s.live.vertical_overflow, "crop")
        s.end_stream()

    def test_非交互模式不建Live_直写stdout(self):
        s = _screen(interactive=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            s.push_stream("**raw** `text`")
        self.assertIn("**raw** `text`", buf.getvalue())
        self.assertIsNone(s.live, "非交互不该开 Live")
        self.assertFalse(s.interactive)

    def test_非交互的结束是空操作(self):
        s = _screen(interactive=False)
        with redirect_stdout(io.StringIO()):   # 非交互的流式是裸写 stdout
            s.push_stream("x")
        s.end_stream()          # 不抛异常
        self.assertIsNone(s.live)

    def test_结束后状态清空(self):
        s = _screen()
        s.push_stream("line-1\nline-2")
        s.end_stream()
        self.assertIsNone(s.live, "Live 必须被收起（否则会叠下一个提示行）")
        self.assertEqual(s.stream_text, "")

    def test_没有Live时结束不报错(self):
        """没开过 Live 就收尾（非交互 / 空回答 / 中断）是空操作，且不留状态。"""
        s = _screen()
        s.end_stream()              # 不能抛
        s.end_stream()              # 幂等
        self.assertIsNone(s.live)
        self.assertEqual(s.stream_text, "")
        self.assertIsNone(s.busy, "收尾不该顺手把等待提示也改了（那是 set_busy 的事）")

    def test_print_走同一个console(self):
        console = Console(file=io.StringIO(), force_terminal=False, width=60)
        s = Screen(console)
        s.print("hello")
        self.assertIn("hello", console.file.getvalue())


class TestScreenBusy(unittest.TestCase):
    """等待提示（W6-T2）：模型调用的静默期要有反馈，且**清除后不留痕**。"""

    def test_出现提示行(self):
        term, s = _emu()
        s.set_busy("等待模型…")
        rows = term.lines_with("等待模型…")
        self.assertEqual(len(rows), 1, "屏幕上应当正好有一行提示")
        self.assertIn("0.0s", rows[0])
        s.set_busy(None)

    def test_清除后不留残影(self):
        term, s = _emu()
        s.set_busy("等待模型…")
        s.set_busy(None)
        self.assertEqual([ln for ln in term.visible if ln], [], "提示行必须被擦干净")
        self.assertIsNone(s.live)

    def test_重复设置同一文案不重建(self):
        _, s = _emu()
        s.set_busy("等待模型…")
        s.set_busy("等待模型…")
        self.assertEqual(s.busy, "等待模型…")
        s.set_busy(None)

    def test_秒数随刷新前进(self):
        _, s = _emu()
        s.set_busy("等待模型…")
        s._busy_since -= 3.4          # 假时钟：假装已经等了 3.4s
        s._refresh()
        self.assertIn("3.4s", s.busy_text())
        s.set_busy(None)

    def test_转圈字符会变(self):
        _, s = _emu()
        s.set_busy("等待模型…")
        first = s.busy_text()[0]
        s._busy_since -= 1 / s.TICK_HZ          # 推进一帧
        self.assertNotEqual(s.busy_text()[0], first)
        s.set_busy(None)

    def test_无提示时文案为空(self):
        _, s = _emu()
        self.assertEqual(s.busy_text(), "")

    def test_非交互完全静默(self):
        term, s = _emu(interactive=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            s.set_busy("等待模型…")
            s.set_busy(None)
        self.assertEqual(buf.getvalue(), "", "管道/CI 下不能出现动画")
        self.assertEqual([ln for ln in term.visible if ln], [])
        self.assertFalse(s.ticker_running)

    def test_只有忙的时候才有刷新线程(self):
        _, s = _emu()
        self.assertFalse(s.ticker_running, "空闲不该有线程")
        s.set_busy("等待模型…")
        self.assertTrue(s.ticker_running)
        s.set_busy(None)
        self.assertFalse(s.ticker_running, "提示清除后线程要停")

    def test_刷新线程真的在刷(self):
        """spinner 要"看得出在动"：等一个 tick 后终端应当又被写过，且始终只有一行。"""
        import time as _time
        term, s = _emu()
        s.set_busy("等待模型…")
        written = term.bytes_written
        _time.sleep(1.0 / s.TICK_HZ * 1.5)
        self.assertGreater(term.bytes_written, written, "ticker 应该重绘过至少一次")
        self.assertEqual(len(term.lines_with("等待模型…")), 1, "屏幕上始终只有一行")
        s.set_busy(None)


class TestScreenBusyVsStream(unittest.TestCase):
    """等待提示与流式互斥（B13 同类问题：两个组件不能同时写终端）。"""

    def test_有流式内容时提示让位(self):
        term, s = _emu()
        s.set_busy("等待模型…")
        s.push_stream("hello")
        self.assertIsNone(s.busy, "有内容了，提示必须让位")
        visible = [ln for ln in term.visible if ln]
        self.assertEqual(visible, ["hello"], "屏幕上只剩流式内容，提示被擦掉")
        s.end_stream()

    def test_提示期间打印行_提示仍在(self):
        """重试行要能打在提示上方（Rich 的 render hook 负责插位）。"""
        term, s = _emu()
        s.set_busy("等待模型…")
        console = s.console
        console.print("  ⟳ 限流(429)，4.2s 后重试")
        s._refresh()
        visible = [ln for ln in term.visible if ln]
        self.assertIn("  ⟳ 限流(429)，4.2s 后重试", visible)
        self.assertEqual(len(term.lines_with("等待模型…")), 1)
        s.set_busy(None)

    def test_结束流式不动等待提示(self):
        """职责边界：end_stream 只管流式那一格；等待提示由 set_busy 自己收。"""
        term, s = _emu()
        s.push_stream("partial")
        s.set_busy("等待模型…")      # 异常顺序（先有流式、后起提示）也要能收干净
        s.end_stream()
        self.assertEqual(s.stream_text, "")
        self.assertEqual(s.busy, "等待模型…", "提示不归 end_stream 管")
        self.assertEqual(len(term.lines_with("等待模型…")), 1, "提示应当还在屏幕上")
        s.set_busy(None)
        self.assertIsNone(s.live)
        self.assertFalse(s.ticker_running)


class FakeClock:
    """假时钟：喂几千个 delta 而**零真实等待**（同 W5 的 RetryingModelProvider 做法）。

    没有它就只能 `time.sleep`，测试会慢 10 秒量级，而且数帧数还得依赖真实调度精度。
    """

    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _throttled(rows: int = 12, width: int = 60):
    """接在模拟终端上、带假时钟的 Screen —— 能数帧数也能读屏。"""
    term = Terminal(width=width, height=rows)
    clock = FakeClock()
    console = Console(
        file=TerminalFile(term), force_terminal=True, width=width, height=rows,
        no_color=True,
    )
    return term, clock, Screen(console, interactive=True, monotonic=clock)


class TestScreenStreamThrottle(unittest.TestCase):
    """流式降频（W6-T3/B15）：重绘次数应当由**时长**决定，而不是由 delta 密度决定。

    为什么要有：旧规则是「短回答每个 delta 都整屏重绘」，模型吐得越快终端被刷得越狠；
    32k 窗口那次实测的卡顿就是它。判定卡不卡不能靠手感，所以离线用终端模拟器量化三个
    指标：**重绘帧数**（`stream_frames`）、**写入字节**（`bytes_written`）、
    **回滚区污染**（`scrollback`，B13 的判据）。
    """

    @staticmethod
    def _feed(screen: Screen, clock: FakeClock, count: int, cadence: float) -> None:
        """按真实模型的到达节奏喂 delta（假时钟推进 = 距离上次重绘过去了多久）。"""
        for _ in range(count):
            screen.push_stream("word ")
            clock.advance(cadence)

    def test_重绘帧数有硬上限(self):
        """任何 cadence 下，帧数都不可能超过「时长 / 最小间隔」（这是节流的定义）。"""
        duration = 2.0
        for count, cadence in ((100, 0.020), (400, 0.005), (2000, 0.001)):
            with self.subTest(deltas=count):
                term, clock, s = _throttled()
                self._feed(s, clock, count, cadence)
                cap = duration / s.MIN_INTERVAL_S + 2
                self.assertLessEqual(s.stream_frames, cap, "重绘不能比帧率上限还密")
                self.assertGreaterEqual(
                    s.stream_frames, duration / (2 * s.MIN_INTERVAL_S),
                    "又不能节流到几乎不刷新（观感会变成卡死）",
                )
                s.end_stream()

    def test_帧数只随时长变化_不随delta密度变化(self):
        """同样 2 秒里 delta 多 4 倍，帧数落在同一个窄区间内 —— 降频的关键性质。

        区间怎么来的：每帧至少花掉 `最小间隔`（不能更密），至多 `最小间隔 + delta 间隔`
        （间隔到点后得等下一个 delta 才画）。两者之差就是"帧间隔量化"的误差上界。
        """
        duration = 2.0
        frames = {}
        for count, cadence in ((100, 0.020), (400, 0.005)):
            _, clock, s = _throttled()
            self._feed(s, clock, count, cadence)
            frames[cadence] = s.stream_frames
            lo = duration / (s.MIN_INTERVAL_S + cadence) - 1
            hi = duration / s.MIN_INTERVAL_S + 2
            self.assertTrue(lo <= s.stream_frames <= hi, f"{cadence}s: {s.stream_frames} 越界 [{lo:.1f}, {hi:.1f}]")
            s.end_stream()
        self.assertLessEqual(
            abs(frames[0.020] - frames[0.005]), 10,
            f"密度差 4 倍，帧数不该有明显差别：{frames}",
        )

    def test_帧数与写入量相对旧规则大幅下降(self):
        """旧规则 = 每个 delta 都重绘（假时钟每 delta 前进 1s 即复现，渲染路径完全相同）。"""
        count, cadence = 240, 0.005          # 240 delta / 1.2s：约 200 tok/s 的常见快模型
        old_term, old_clock, old = _throttled()
        self._feed(old, old_clock, count, 1.0)
        new_term, new_clock, new = _throttled()
        self._feed(new, new_clock, count, cadence)
        self.assertEqual(old.stream_frames, count, "旧规则就是每 delta 一帧")
        self.assertLessEqual(
            new.stream_frames, old.stream_frames / 5,
            f"目标 ≤ 1/5：实际 {new.stream_frames} vs {old.stream_frames}",
        )
        self.assertLessEqual(
            new_term.bytes_written, old_term.bytes_written / 3,
            f"写入字节也要跟着降：{new_term.bytes_written} vs {old_term.bytes_written}",
        )
        # B13 的判据：**流式过程中**任何一帧都不许把内容顶进回滚区（否则每帧重复一份）
        self.assertEqual(old_term.scrollback, [], "旧规则下会出现滚屏污染（对照）")
        self.assertEqual(new_term.scrollback, [], "降频后同样不许污染")
        old.end_stream()
        new.end_stream()

    def test_首帧立刻可见_被跳过的delta不丢(self):
        """节流只跳帧、不丢字：首个 delta 立刻上屏，密集成串的 delta 在下一帧一次性画全。"""
        term, clock, s = _throttled()
        s.push_stream("hello")
        self.assertEqual([ln for ln in term.visible if ln], ["hello"], "首帧不等间隔")
        for _ in range(10):                  # 10 个 delta 挤在 10ms 内 → 全部被跳帧
            s.push_stream("x")
            clock.advance(0.001)
        self.assertEqual(s.stream_frames, 1, "这段时间不够一帧")
        self.assertEqual(s.stream_text, "hello" + "x" * 10, "跳过的 delta 已在缓冲里")
        clock.advance(1.0)
        s.push_stream("!")                   # 距上一帧够久了 → 一次性画全
        self.assertIn("helloxxxxxxxxxx!", term.text())
        s.end_stream()

    def test_流末强制刷新_完整答案只出现一次(self):
        """流结束时最后那几个不足一帧的字符也必须上屏，而且不能重复一份。"""
        term, clock, s = _throttled()
        s.push_stream("# 标题\n正文")
        clock.advance(0.001)
        s.push_stream("尾巴内容")            # 不到间隔 → 被跳帧，只在收尾帧出现
        s.end_stream(Markdown("# 标题\n正文尾巴内容"))
        blob = term.text() + "\n" + term.scrollback_text()
        self.assertEqual(blob.count("尾巴内容"), 1, "收尾帧只提交一次（不重复、不丢）")
        self.assertEqual(s.stream_frames, 1, "整段流只画了一帧 + 收尾帧")
        self.assertEqual(s.stream_text, "")
        self.assertIsNone(s.live)


# ── RichPresenter：事件 → 显示 ─────────────────────────────────
# 原 `test_ui.py` 的「呈现批」按主题并进来：它们和上面的 Screen 用例测的是同一层
# （transport 呈现）。所有渲染一律接在模拟终端 / StringIO 上 —— `RichPresenter()`
# 不传 screen 会自己建 Console 写**真 stdout**，测试输出里会混进工具行。

class TestPresenterHelpers(unittest.TestCase):
    """工具名 / 参数 / 耗时的展示映射（纯函数，最容易改坏又没人发现）。"""

    def test_friendly_name(self):
        from mini_claude.transport.presenter import _friendly_name
        self.assertEqual(_friendly_name("run_shell"), "Bash")
        self.assertEqual(_friendly_name("read_file"), "Read")
        self.assertEqual(_friendly_name("mcp__codegraph__codegraph_explore"), "MCP:codegraph")
        self.assertEqual(_friendly_name("unknown_tool"), "unknown_tool")

    def test_brief(self):
        from mini_claude.transport.presenter import _brief
        self.assertEqual(_brief({"file_path": "a.py"}), " (a.py)")
        self.assertEqual(_brief({"command": "pytest -q"}), " (pytest -q)")
        self.assertEqual(_brief({"task": "explore auth"}), " (explore auth)")
        self.assertEqual(_brief({}), "")

    def test_fmt_elapsed(self):
        from mini_claude.transport.presenter import _fmt_elapsed
        self.assertEqual(_fmt_elapsed(1.23), "  (1.2s)")
        self.assertEqual(_fmt_elapsed(0.01), "")     # 太快的不显示（噪音）


class TestPresenterRendering(unittest.TestCase):
    """事件 → 屏幕内容的端到端渲染（用模拟终端断言"屏幕上现在有什么"）。"""

    def _presenter(self, *, streaming: bool = False, rows: int = 12, width: int = 60):
        from mini_claude.transport.presenter import RichPresenter

        term, screen = _emu(rows=rows, width=width)
        self.addCleanup(screen.end_stream)
        return term, RichPresenter(streaming=streaming, screen=screen)

    def test_事件流渲染到屏幕(self):
        from mini_claude.core.events import (
            RunCompleted, RunStarted, ToolCallCompleted, ToolCallStarted,
        )
        from mini_claude.core.run import RunStatus

        term, p = self._presenter()
        p(RunStarted(run_id="r1", task="task", cwd="/tmp"))
        p(ToolCallStarted(run_id="r1", call_id="c1", name="read_file",
                          args={"file_path": "a.py"}))
        p(ToolCallCompleted(run_id="r1", call_id="c1", name="read_file", ok=True,
                            result="content"))
        p(RunCompleted(run_id="r1", status=RunStatus.COMPLETED))

        self.assertTrue(term.lines_with("📖 Read (a.py)"), term.visible)
        self.assertTrue(term.lines_with("✓"), "完成行要带成功标记")
        self.assertTrue(term.lines_with("■ completed"), term.visible)

    def test_工具执行期间有等待提示(self):
        """工具跑起来也要有反馈：完成行之前那段（可能好几分钟）不能是静止的屏幕。"""
        from mini_claude.core.events import ToolCallCompleted, ToolCallStarted

        term, p = self._presenter()
        p(ToolCallStarted(run_id="r1", call_id="c1", name="run_shell",
                          args={"command": "pytest"}))
        rows = term.lines_with("执行中…")
        self.assertEqual(len(rows), 1, "屏幕上应当正好有一行提示")
        self.assertIn("Bash", rows[0])

        p(ToolCallCompleted(run_id="r1", call_id="c1", name="run_shell", ok=True,
                            result="ok"))
        self.assertEqual([ln for ln in term.visible if "执行中" in ln], [],
                         "工具跑完提示行必须被擦干净")
        self.assertIsNone(p._screen.busy)

    def test_并行工具要全部跑完才清提示(self):
        """loop 对 concurrency_safe 工具用 gather：先完成的那个不能把提示行一起带走。"""
        from mini_claude.core.events import ToolCallCompleted, ToolCallStarted

        _, p = self._presenter()
        p(ToolCallStarted(run_id="r1", call_id="c1", name="run_shell", args={"command": "x"}))
        p(ToolCallStarted(run_id="r1", call_id="c2", name="read_file", args={"file_path": "a.py"}))
        p(ToolCallCompleted(run_id="r1", call_id="c1", name="run_shell", ok=True, result="ok"))
        self.assertIsNotNone(p._screen.busy, "还有一个工具在跑，提示不该消失")
        self.assertIn("Read", p._screen.busy)

        p(ToolCallCompleted(run_id="r1", call_id="c2", name="read_file", ok=True, result="ok"))
        self.assertIsNone(p._screen.busy)

    def test_工具中途被中断不留提示(self):
        """ESC / 运行超时会在工具跑一半时收尾：没有完成事件来销账，也不能留残影。"""
        from mini_claude.core.events import RunCompleted, ToolCallStarted
        from mini_claude.core.run import RunStatus

        term, p = self._presenter()
        p(ToolCallStarted(run_id="r1", call_id="c1", name="run_shell",
                          args={"command": "sleep 99"}))
        p(RunCompleted(run_id="r1", status=RunStatus.ABORTED))

        self.assertIsNone(p._screen.busy)
        self.assertEqual(p._running, {}, "中断后不该留着跑了一半的账")
        self.assertEqual([ln for ln in term.visible if "执行中" in ln], [])

    def test_含方括号的结果原样渲染(self):
        """结果里的 `[ ]` 不能被 Rich 当 markup 吃掉，更不能抛 MarkupError。"""
        from mini_claude.core.events import ToolCallCompleted, ToolCallStarted
        from rich.text import Text

        term, p = self._presenter()
        p(ToolCallStarted(run_id="r1", call_id="c1", name="run_shell",
                          args={"command": "grep"}))
        p(ToolCallCompleted(run_id="r1", call_id="c1", name="run_shell", ok=False,
                            result="[ERROR] [x] [/* content */]"))

        text = term.text()
        self.assertIn("[ERROR]", text)
        self.assertIn("[/* content */]", text)

        # 根因锁在底层：结果面板走 Text（而不是会被解析 markup 的 str）
        from mini_claude.transport.presenter import _result_panel
        panel = _result_panel("[ERROR] line [x] and [/* c */]", "red")
        self.assertIsInstance(panel, Text)
        self.assertIn("[/* c */]", panel.plain)

    def test_非TTY流式保持原文(self):
        """非 TTY：流式保持原文（测试/管道安全，不触发 rich Live）。"""
        from mini_claude.core.protocols import Delta
        from mini_claude.transport.presenter import RichPresenter

        console = Console(file=io.StringIO(), force_terminal=False, width=60)
        p = RichPresenter(screen=Screen(console, interactive=False))
        buf = io.StringIO()
        with redirect_stdout(buf):
            p.render_delta(Delta(text="**bold** `code`"))
        self.assertEqual(buf.getvalue(), "**bold** `code`")

    def test_没开流时收尾也不留状态(self):
        """没开过 Live 就收尾（空回答 / 直接中断）不能炸，也不能留下残留状态。"""
        term, p = self._presenter()

        p._stop_stream()
        p._stop_stream()          # 幂等：再收一次也一样

        self.assertIsNone(p._screen.live)
        self.assertEqual(p._screen.stream_text, "")
        self.assertEqual([ln for ln in term.visible if ln], [])


class TestPresenterAbortLine(unittest.TestCase):
    """收尾行要带中止原因（不然用户只能靠 "Error:" 那行才知道为什么停）。"""

    def _presenter(self):
        from mini_claude.transport.presenter import RichPresenter

        return RichPresenter(streaming=False, screen=_screen(interactive=False))

    def test_aborted_line_shows_reason(self):
        from mini_claude.core.events import RunCompleted
        from mini_claude.core.run import RunStatus

        presenter = self._presenter()
        with mock.patch.object(presenter._console, "print") as printed:
            presenter(RunCompleted(run_id="r1", status=RunStatus.ABORTED,
                                   error="turn limit reached (2/2)"))
        out = " ".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("aborted", out)
        self.assertIn("turn limit reached (2/2)", out)

    def test_completed_line_has_no_reason(self):
        from mini_claude.core.events import RunCompleted
        from mini_claude.core.run import RunStatus

        presenter = self._presenter()
        with mock.patch.object(presenter._console, "print") as printed:
            presenter(RunCompleted(run_id="r1", status=RunStatus.COMPLETED))
        out = " ".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("completed", out)
        self.assertNotIn("—", out)


class TestApprovalPreview(unittest.TestCase):
    """审批提示里"这次要做什么"的一行摘要（`transport/approval.py`）。"""

    def test_action_preview(self):
        from mini_claude.transport.approval import _action_preview
        self.assertEqual(_action_preview("run_shell", {"command": "pytest -q"}), "pytest -q")
        self.assertEqual(_action_preview("write_file", {"file_path": "a.py"}), "file_path: a.py")
        self.assertEqual(_action_preview("run_shell", {}), "")


class TestWaitIndicator(unittest.TestCase):
    """等待提示（W6-T2）：模型调用的静默期必须有反馈，且任何收尾路径都不留残影。

    用最小终端模拟器断言"屏幕上现在有什么"——渲染问题在沙箱里没法用眼睛看，
    只能这样离线验证（与 B13 的复现方式一致）。
    """

    def setUp(self):
        self._presenters = []

    def tearDown(self):
        # Live 活动时 Rich 会劫持 sys.stdout；测试不能把它留给下一个用例
        for p in self._presenters:
            p._screen.end_stream()
            p._screen.set_busy(None)

    def _presenter(self, rows: int = 8, width: int = 40):
        from mini_claude.transport.presenter import RichPresenter

        term = Terminal(width=width, height=rows)
        console = Console(file=TerminalFile(term), force_terminal=True, width=width,
                          height=rows, no_color=True)
        p = RichPresenter(screen=Screen(console, interactive=True))
        self._presenters.append(p)
        return term, p

    def test_模型调用期间出现提示(self):
        from mini_claude.core.events import ModelCallCompleted, ModelCallStarted
        term, p = self._presenter()
        self.assertEqual([ln for ln in term.visible if ln], [], "开始时屏幕应当是空的")
        p(ModelCallStarted(run_id="r1"))
        self.assertEqual(len(term.lines_with("等待模型…")), 1)
        p(ModelCallCompleted(run_id="r1", content=None))
        self.assertEqual([ln for ln in term.visible if ln], [], "结束后不留残影")

    def test_首个delta让位给流式(self):
        from mini_claude.core.events import ModelCallStarted
        from mini_claude.core.protocols import Delta
        term, p = self._presenter()
        p(ModelCallStarted(run_id="r1"))
        p.render_delta(Delta(text="hello"))
        self.assertEqual([ln for ln in term.visible if ln], ["hello"])
        self.assertIsNone(p._screen.busy, "有内容了，提示必须让位")
        p._stop_stream()

    def test_重试期间提示留着(self):
        """退避也是"在等"：重试行打上方，提示继续转。"""
        from mini_claude.core.events import ModelCallCompleted, ModelCallRetried, ModelCallStarted
        term, p = self._presenter()
        p(ModelCallStarted(run_id="r1"))
        p(ModelCallRetried(run_id="r1", attempt=1, max_attempts=2, delay_s=4.2,
                           category="rate_limit", status_code=429))
        visible = [ln for ln in term.visible if ln]
        self.assertTrue(any("限流(429)" in ln for ln in visible))
        self.assertEqual(len(term.lines_with("等待模型…")), 1, "退避期间仍在等")
        p(ModelCallCompleted(run_id="r1", content=None))
        self.assertEqual(term.lines_with("等待模型…"), [])

    def test_失败收尾不留残影(self):
        from mini_claude.core.events import ModelCallStarted, RunCompleted
        from mini_claude.core.run import RunStatus
        term, p = self._presenter()
        p(ModelCallStarted(run_id="r1"))
        p(RunCompleted(run_id="r1", status=RunStatus.FAILED, error="boom"))
        self.assertEqual(term.lines_with("等待模型…"), [])

    def test_中止收尾不留残影(self):
        from mini_claude.core.events import ModelCallStarted, RunCompleted
        from mini_claude.core.run import RunStatus
        term, p = self._presenter()
        p(ModelCallStarted(run_id="r1"))
        p(RunCompleted(run_id="r1", status=RunStatus.ABORTED, error="interrupted"))
        self.assertEqual(term.lines_with("等待模型…"), [])

    def test_非TTY不发提示(self):
        from mini_claude.core.events import ModelCallStarted
        from mini_claude.transport.presenter import RichPresenter

        console = Console(file=io.StringIO(), force_terminal=False, width=40)
        p = RichPresenter(screen=Screen(console, interactive=False))
        buf = io.StringIO()
        with redirect_stdout(buf):
            p(ModelCallStarted(run_id="r1"))
        self.assertEqual(buf.getvalue(), "", "管道/CI 下不该有动画")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


class TestScreenPause(unittest.TestCase):
    """`pause()` / `resume()`：`input()` / 审批那几秒必须由交互独占终端（B18）。

    用例都接在模拟终端上：断言"屏幕上还有什么"，而不是只看内部状态。

    待办块 2026-09-21 起不再进 Live（只走底部状态栏），所以这里用**等待提示**
    把 Live 支起来 —— 它是 Live 现在唯一"平时不在、需要才出现"的内容。
    """

    def _emu(self, rows: int = 12, width: int = 40):
        term, screen = _emu(rows=rows, width=width)
        self.addCleanup(lambda: (screen.end_stream(), screen.set_busy(None)))
        return term, screen

    def _live_up(self, s) -> None:
        s.set_busy("等待模型…")
        self.assertIsNotNone(s.live)

    def test_pause收掉Live不留残影(self):
        term, s = self._emu()
        self._live_up(s)
        s.pause()
        self.assertIsNone(s.live)
        self.assertEqual([ln for ln in term.visible if ln], [], "画面必须被擦掉，不能留在回滚区")

    def test_resume按当前状态重画一份(self):
        term, s = self._emu()
        self._live_up(s)
        s.pause()
        s.resume()
        self.assertIsNotNone(s.live)
        self.assertEqual(len(term.lines_with("等待模型…")), 1, "只许有一份")

    def test_pause_resume幂等(self):
        """审批可能连续发生（多个工具、`?` 追问）：多调几次不能炸、不能叠加。"""
        term, s = self._emu()
        s.pause()                       # 还没有 Live
        s.pause()
        s.resume()                      # 没有内容 → 不该凭空起 Live
        self.assertIsNone(s.live)
        self._live_up(s)
        s.resume()
        self.assertEqual(len(term.lines_with("等待模型…")), 1)

    def test_pause期间普通打印照常(self):
        """审批框是在 pause 之后打的：它必须成为回滚区里的一行，不跟 Live 抢位置。"""
        term, s = self._emu()
        self._live_up(s)
        s.pause()
        s.print("  Allow? (y/n): y")
        s.resume()
        text = term.text()
        self.assertIn("Allow?", text)
        self.assertEqual(len(term.lines_with("等待模型…")), 1, "提示行只有一份（在审批行下方）")


class TestScreenHeightBudget(unittest.TestCase):
    """Live 不许高过屏幕（B13 的判据）：预算里要扣掉等待提示那一行。"""

    def _emu(self, rows: int = 12, width: int = 40):
        term, screen = _emu(rows=rows, width=width)
        self.addCleanup(lambda: (screen.end_stream(), screen.set_busy(None)))
        return term, screen

    def test_等待提示占用写进窗口预算(self):
        _, s = self._emu(rows=12)
        self.assertEqual(s.stream_height(), 11, "没提示：只留 1 行安全边距")
        s.set_busy("等待模型…")
        self.assertEqual(s.stream_height(), 10, "提示也要占一行")
        s.set_busy(None)
        self.assertEqual(s.stream_height(), 11)

    def test_流式与提示同屏不溢出(self):
        """回归判据与 B13 同款：回滚区不许出现半成品（= Live 高过屏幕）。"""
        term, s = self._emu(rows=12, width=40)
        s.set_busy("等待模型…")
        s.push_stream("\n".join(f"line-{i:02d}" for i in range(30)))
        s.end_stream()

        visible = [ln for ln in term.visible if ln]
        self.assertTrue(any("line-29" in ln for ln in visible), "最新内容要在屏幕上")
        for line in term.scrollback:
            self.assertNotIn("line-", line, "流式窗口不许把半成品推进回滚区")

    def test_提示活动时普通打印仍插在区域上方(self):
        """Live 与普通打印共存靠的是 Rich 的 render hook —— 工具行插在提示行上方。"""
        term, s = self._emu()
        s.set_busy("等待模型…")
        s.print("  📖 Read (a.py)")
        s.print("  📖 Read (a.py) ✓")
        lines = [ln for ln in term.visible if ln]
        self.assertIn("  📖 Read (a.py) ✓", lines)
        busy_line = term.lines_with("等待模型…")
        self.assertEqual(len(busy_line), 1, "提示行要在屏幕上")
        self.assertLess(lines.index("  📖 Read (a.py) ✓"), lines.index(busy_line[0]),
                        "工具行要在提示行上方（提示贴底，位置稳定）")


class TestTodosGoToToolbarOnly(unittest.TestCase):
    """待办只走底部状态栏（2026-09-21 用户决定）：Running 期间**不进终端**。

    为什么值得单独钉：面板曾是 W6-T7 的核心行为，撤掉它是"需求变更"而不是 bug 修复 ——
    没有用例的话，下一次有人"顺手"把 `TodosUpdated` 接回 Screen 也不会有人发现。
    状态栏那一侧由 `tests/test_repl_split.py` 的 `toolbar_text` 用例锁着。
    """

    def setUp(self):
        from mini_claude.transport.presenter import RichPresenter

        term, screen = _emu()
        self.addCleanup(lambda: (screen.end_stream(), screen.set_busy(None)))
        self.term, self.screen = term, screen
        self.presenter = RichPresenter(streaming=True, screen=screen)

    @staticmethod
    def _event_todos():
        from mini_claude.core.todos import parse_todos
        from mini_claude.core.events import TodosUpdated

        return TodosUpdated(
            run_id="r1",
            todos=parse_todos([{"content": "读源码", "activeForm": "读源码中", "status": "in_progress"}]),
        )

    def test_待办事件不往终端写(self):
        self.presenter(self._event_todos())
        self.assertIsNone(self.screen.live, "待办不该把 Live 支起来")
        self.assertEqual([ln for ln in self.term.visible if ln], [])
        self.assertNotIn("读源码", self.term.text())

    def test_待办事件不影响流式与提示(self):
        from mini_claude.core.events import ModelCallStarted

        self.presenter(ModelCallStarted(run_id="r1"))
        self.presenter(self._event_todos())
        self.assertEqual(len(self.term.lines_with("等待模型…")), 1, "提示不受影响")

    def test_收尾后不留stdout代理(self):
        """空闲期的终端必须**干净地**交回 prompt_toolkit（不可逆的环境破坏）。

        为什么值得单独钉：Live 活动期间 Rich 会把 `sys.stdout` 换成 `FileProxy`
        （`rich/live.py:195` 的 `_enable_redirect_io`），只往 console 里写。
        prompt_toolkit 的输入循环从这里拿 stdout —— 如果 Run 结束后代理还在，
        它的每次重绘都会被当成 Rich 的输出（还会触发 Live 重绘），两边各自记的
        "屏幕上有什么"从此不一致。这个错误**只在真机上可见**，离线跑不出来，
        所以只能用"stdout 是不是原对象"这种最朴素的判据在这里锁住。
        """
        import sys

        from mini_claude.core.events import ModelCallStarted, RunCompleted
        from mini_claude.core.run import RunStatus

        before = sys.stdout
        self.presenter(ModelCallStarted(run_id="r1"))     # 起 Live（等待提示）
        self.presenter(RunCompleted(run_id="r1", status=RunStatus.COMPLETED))
        self.assertIs(sys.stdout, before, "Live 停下时 Rich 会还原 sys.stdout")
        self.assertIsNone(self.screen.live)
        self.assertIsNone(self.screen.busy)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
