"""Screen（终端唯一写入者）—— W6-T1。

两组关注点：
1. **窗口**：B13 回归 —— Live 的 renderable 必须永远不高于终端，且保留最新内容。
   为什么要有：`vertical_overflow="visible"` 时内容一旦高过终端，Rich 擦不掉已经滚出
   可视区的行，每帧把半成品推进回滚区（离线复现：12 行终端 / 40 行回答 → 同一行重复 30 次）。
2. **单一写入者**：非交互时退化成纯文本（不建 Live）；`end_stream` 必须把状态清干净
   （否则下一个 T 的等待提示/面板会叠在残留状态上）。
"""
import io
import unittest
from contextlib import redirect_stdout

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
        _screen().end_stream()   # 没开过 Live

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


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
