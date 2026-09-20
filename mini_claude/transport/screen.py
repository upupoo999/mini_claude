"""Screen —— 终端唯一写入者（W6-T1）。

为什么要有它
------------
B13 的根因是"多个组件同时往终端写"：RichPresenter 里有两条写路径（`console.print`
与流式 `Live`），每个事件分支都要先 `_stop_stream()` 互相防御。W6 还要再加
等待提示与常驻面板 —— 与其把防御点从 4 个变成 8 个，不如把"谁在写终端"
收敛成一个对象：**这块屏幕只有 Screen 能碰**。

关键事实（Rich 15）
-------------------
`Live` 活动期间会注册 render hook（`rich/live.py` 的 `process_renderables`）：
活动期间 `console.print()` 是**安全**的 —— Rich 会把光标移回 Live 区域起点、
打印内容、再重绘 Live 区域。所以"一个常驻 Live + 普通打印"是 Rich 原生支持的用法，
不需要我们自己玩光标控制。

分工
----
- `Screen`：只管**显示状态**（流式窗口 + 后续的等待提示 / 待办面板）与那一个 `Live`
- `RichPresenter`：只管**事件 → 显示**的翻译与语义状态（谁开始了、耗时多久、折没折叠）
"""
from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.text import Text

from mini_claude.core.todos import panel_rows


class Screen:
    """终端输出的唯一入口（可注入 console；非交互时退化为纯文本）。"""

    #: 流式刷新的最小间隔秒数（≈30fps）——W6-T3/B15。
    #: 旧规则是"短回答每个 delta 都整屏重绘"，重绘次数跟着 **token 密度**线性涨：
    #: 模型吐得越快，终端被重绘得越频繁（实测 32k 窗口那次总结就是被这个拖卡的）。
    #: 统一按时间节流后，重绘次数只与 **时长** 有关，与 delta 密度解耦；
    #: 30fps 已经高于人眼对"跟手"的判据，再密只是白刷终端。
    MIN_INTERVAL_S = 1.0 / 30.0
    #: 等待提示的刷新频率（Hz）：只求"看得出在动"，不必更密（WSL 终端重绘不便宜）
    TICK_HZ = 4.0
    #: 等待提示的转圈字符（Braille 图案，与 Claude Code / Codex 同款观感）
    SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    #: 常驻面板最多显示几行待办（+1 行摘要）。多出来的收成 `... (+N more)`：
    #: Live 区域越高，能显示的回答就越少 —— 待办是参考信息，不该抢正文的地方。
    PANEL_MAX_LINES = 6

    def __init__(
        self,
        console: Console | None = None,
        *,
        interactive: bool | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._console = console or Console(highlight=False)
        self._interactive = (
            self._console.is_terminal if interactive is None else interactive
        )
        # 时钟注入（对齐 W5 的 RetryingModelProvider）：测试用假时钟喂几千个 delta，
        # 零真实等待地数帧数 —— "降频有没有生效"要可测量，不能靠手感
        self._monotonic = monotonic
        self._live: Live | None = None
        self._stream = ""
        self._last_render: float | None = None
        #: 本会话累计的流式重绘帧数（性能指标：渲染降频回归测试读它）
        self.stream_frames = 0
        self._busy: str | None = None
        self._busy_since = 0.0
        #: 常驻待办面板（空元组 = 不显示）。它是**投影**，真相在会话历史里（W6-T5）。
        self._todos: tuple = ()
        self._ticker: threading.Thread | None = None
        self._ticker_stop: threading.Event | None = None

    # ── 基本属性 ─────────────────────────────────────────────

    @property
    def console(self) -> Console:
        return self._console

    @property
    def interactive(self) -> bool:
        return self._interactive

    @property
    def live(self) -> Live | None:
        """当前活动中的 Live（None = 没有）。测试与调试用。"""
        return self._live

    @property
    def stream_text(self) -> str:
        """本轮已累积的流式文本（流结束后清空）。"""
        return self._stream

    @property
    def busy(self) -> str | None:
        """当前等待提示的文案（None = 没有等待提示）。"""
        return self._busy

    @property
    def todos(self) -> tuple:
        """当前面板上的待办（空元组 = 没有面板）。"""
        return self._todos

    @property
    def ticker_running(self) -> bool:
        """等待提示的刷新线程是否在跑（测试用；空闲时不该有线程）。"""
        return self._ticker is not None

    # ── 输出 ─────────────────────────────────────────────────

    def print(self, renderable: RenderableType = "") -> None:
        """永久输出（不传参 = 空行）。Live 活动时由 Rich 的 render hook 插到 Live 区域上方。"""
        self._console.print(renderable)

    def write(self, text: str) -> None:
        """裸写 stdout（非交互的流式路径：测试 / 管道 / CI 下保持纯文本）。"""
        sys.stdout.write(text)
        sys.stdout.flush()

    # ── 等待提示（"没有输出但在做事"的时段）──────────────────

    def set_busy(self, label: str | None) -> None:
        """显示 / 清除等待提示（模型调用、压缩摘要等）。

        - 交互模式：原地刷新的 spinner 行（含已等待秒数），清除后**不留痕**
          （`update(Text(""))` 会把上一帧擦掉——离线用终端模拟器实测过）
        - 非交互模式：完全静默（管道 / CI 里不该出现动画）
        - 与流式互斥：一旦有流式文本进来，提示自动让位（见 `push_stream`）
        - 只有忙的时候才起刷新线程（空闲不刷终端）
        """
        if label == self._busy:
            return
        self._busy = label
        self._busy_since = self._monotonic() if label else 0.0
        if not self._interactive:
            return
        self._refresh()
        self._sync_ticker()

    # ── 常驻待办面板 ────────────────────────────────────────

    def set_todos(self, todos) -> None:
        """更新常驻待办面板（空 → 不显示，收起这一格）。

        **只在 Run 进行中显示**：Run 结束由 Presenter 清空（见 `presenter.py` 的
        `RunCompleted` 分支）。空闲时终端归 prompt_toolkit 管 —— Rich 的 Live 与它的
        输入行会互相抢屏（Live 活动期间 Rich 会把 `sys.stdout` 换成自己的代理，
        prompt_toolkit 的重绘会被当成 Rich 的输出），那个交互没法离线验证，
        所以空闲期的"常驻"由底部状态栏负责（`entrypoints/ui.py:toolbar_text`）。

        不用 `=` 直接赋值就能做到幂等：状态相同就不重绘（面板每次工具结果后都会被推一次）。
        """
        todos = tuple(todos or ())
        if todos == self._todos:
            return
        self._todos = todos
        if not self._interactive:
            return
        self._refresh()

    def panel_text(self) -> str:
        """面板当前文案（多行；没有面板时为空串）。测试与调试用。"""
        return "\n".join(text for text, _ in self._todo_rows())

    def _todo_rows(self) -> list[tuple[str, str]]:
        return panel_rows(self._todos, max_lines=self.PANEL_MAX_LINES) if self._todos else []

    def _todo_renderable(self) -> Text | None:
        """面板 → 富文本。逐行上样式：`[x]` 这类方括号必须走 Text（Rich 会当 markup 吃掉）。"""
        rows = self._todo_rows()
        if not rows:
            return None
        block = Text()
        for i, (line, style) in enumerate(rows):
            if i:
                block.append("\n")
            block.append(line, style=style)
        return block

    def busy_text(self) -> str:
        """当前该显示的提示行：`⠹ 等待模型… 3.4s`（无提示时返回空串）。"""
        if not self._busy:
            return ""
        elapsed = max(0.0, self._monotonic() - self._busy_since)
        frame = self.SPINNER[int(elapsed * self.TICK_HZ) % len(self.SPINNER)]
        return f"{frame} {self._busy} {elapsed:.1f}s"

    # ── 流式 ─────────────────────────────────────────────────

    def push_stream(self, text: str) -> None:
        """累积一段流式文本并（在交互模式下）刷新显示。

        节流口径：**距上一次重绘不足 `MIN_INTERVAL_S` 就只累积、不重绘**。
        首帧永远立刻画出来（`_last_render is None`），所以"模型刚开始吐字"不会延迟；
        期间被跳过的 delta 不会丢 —— 它们已经进了 `_stream`，下一帧（或流末的收尾帧）
        会一次性画全，观感上是"跳帧"而不是"少字"。
        """
        if not text:
            return
        if not self._interactive:
            self.write(text)
            return
        if self._busy:
            self.set_busy(None)      # 有内容了：等待提示让位（互斥）
        self._stream += text
        now = self._monotonic()
        if self._last_render is None or now - self._last_render >= self.MIN_INTERVAL_S:
            self.stream_frames += 1
            self._last_render = now
            self._refresh()

    def end_stream(self, renderable: RenderableType | None = None) -> None:
        """流式显示结束：把最终 renderable（Markdown）提交进回滚区，然后收起 Live。

        **职责边界**：只管"流式"这一格，不动等待提示（那是 set_busy 的事）。
        两者都能显示内容，但生命周期不同——重试行就是"流式收尾了、还在等"的场景。

        非交互模式下没有 Live（内容已经逐字写出去了），这里是空操作。
        """
        text = self._stream
        if text and self._live is not None:
            # 提交的必须是"只有流式内容"的 renderable —— 不能把等待提示一起写死到屏幕上
            # （离线实测：不带 renderable 直接 stop()，会把当时的复合内容整体提交，
            #  于是屏幕上多出一行提示、而且之后擦不掉）
            final = renderable if renderable is not None else Text(self._window_of(text))
            # 最终内容允许全量渲染（Live.stop() 会把 overflow 放开成 visible）：
            # 这正是我们要的——完整答案提交进回滚区，只出现一次
            self._live.update(final, refresh=True)
            self._live.stop()
            self._live = None
        self._stream = ""
        self._last_render = None
        self._refresh()      # 若等待提示还在（重试场景），把 Live 重新支起来

    # ── 窗口 ─────────────────────────────────────────────────

    def stream_height(self) -> int:
        """流式窗口可用行数 = 终端高 − 待办面板 − 等待提示 − 1（安全边距）。

        必须扣掉面板与提示占的行：Live 的 renderable 一旦高过屏幕，Rich 就擦不掉
        滚出可视区的行（B13）—— 面板正好是"平时不在、需要时才出现"的那部分，
        不扣的话"面板出现"就成了新的触发条件。
        """
        used = 1
        if self._todos:
            used += len(self._todo_rows())
        if self._busy:
            used += 1
        return max(3, self._console.size.height - used)

    def window(self) -> str:
        """只把流式文本的**最后 N 行**交给 Live（B13 修复）。

        `vertical_overflow="visible"` 时，一旦内容高过终端，Rich 就无法擦除已经滚出
        可视区的行 → 每一帧都把半成品推进回滚区。离线复现（12 行终端 / 40 行回答）：
        同一行在回滚区出现 **30 次**，共 465 行垃圾。

        改 `crop` 能止住污染，但画面会**冻在开头**，看不到新文字（实测流式第 16 帧时
        屏上仍是第 0–11 行）。所以只喂最后 N 行：renderable 永远 ≤ 屏幕高度，
        既不污染，又能看到最新内容。
        """
        return self._window_of(self._stream)

    def _window_of(self, text: str) -> str:
        height = self.stream_height()
        lines = text.splitlines()
        if len(lines) <= height:
            return text
        return "\n".join(lines[-height:])

    # ── 渲染（内部细节）─────────────────────────────────────

    def _has_content(self) -> bool:
        return bool(self._stream or self._busy or self._todos)

    def _renderable(self) -> RenderableType:
        """当前该显示的东西（从上到下：流式窗口、待办面板、等待提示）。

        顺序的理由：正文在上、状态在下 —— 状态行贴着输入提示，位置稳定，
        不会因为回答变长而上下跳；面板夹在中间，离提示比正文近。

        三者同时存在只是过渡瞬间（有流式内容时等待提示自动让位），不需要分区布局，
        但**必须**在 `stream_height` 里把面板与提示的行数算进去，否则 Live 会高过屏幕。
        """
        parts: list[RenderableType] = []
        if self._stream:
            parts.append(Text(self.window()))
        panel = self._todo_renderable()
        if panel is not None:
            parts.append(panel)
        if self._busy:
            parts.append(Text(self.busy_text(), style="yellow"))
        if not parts:
            return Text("")
        return parts[0] if len(parts) == 1 else Group(*parts)

    def _ensure_live(self) -> Live:
        if self._live is None:
            self._live = Live(
                Text(""),
                console=self._console,
                auto_refresh=False,
                # crop 是安全网：正常情况下 window() 已经把内容裁到屏幕内，
                # 万一某一行被 Rich 折行撑高，crop 保证它不会溢出到回滚区（B13）
                vertical_overflow="crop",
            )
            self._live.start()
        return self._live

    def _refresh(self) -> None:
        """把当前状态刷到屏幕；没有内容就把 Live 收掉（不留痕）。"""
        if not self._interactive:
            return
        if not self._has_content():
            if self._live is not None:
                self._live.update(Text(""), refresh=True)   # 先擦掉上一帧
                self._live.stop()
                self._live = None
            return
        self._ensure_live().update(self._renderable(), refresh=True)

    # ── 刷新线程 ─────────────────────────────────────────────

    def _sync_ticker(self) -> None:
        """按需起停刷新线程：只有"有等待提示"时才需要定时刷新。"""
        if not self._interactive:
            return
        if self._busy and self._ticker is None:
            stop = threading.Event()
            self._ticker_stop = stop
            self._ticker = threading.Thread(
                target=self._tick, args=(stop,), daemon=True,
                name="mini-claude-screen-ticker",
            )
            self._ticker.start()
        elif not self._busy and self._ticker is not None:
            if self._ticker_stop is not None:
                self._ticker_stop.set()
            self._ticker = None
            self._ticker_stop = None

    def _tick(self, stop: threading.Event) -> None:
        while not stop.wait(1.0 / self.TICK_HZ):
            try:
                self._refresh()
            except Exception:
                # 渲染线程不该把 REPL 拖崩：出错就停止刷新，主流程继续
                return
