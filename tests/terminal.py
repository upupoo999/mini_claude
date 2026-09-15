"""最小 ANSI 终端模拟器 —— 离线验证渲染（W6-T2 起）。

为什么需要它：**渲染问题在沙箱里没法"看"**（不能开真终端、没有外网）。
但渲染又最容易出观感问题（B13 的回滚区污染就是这么发现的）。所以把 Rich 的输出
喂进一个只会处理控制序列的"假终端"，就能在测试里断言：
- 屏幕上现在是什么（可视区内容）
- 回滚区攒了多少行、有没有重复（B13 的污染判据）
- 一共写了多少字节（T3 的"卡不卡"判据之一）

只实现 Rich 会用到的那些控制序列；不追求完整的 VT100。
"""
from __future__ import annotations

import re
import threading

#: CSI 序列：`\x1b[` + 参数字节 + 终止字母
_CSI = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])")
#: 其余转义（如 `\x1b]0;title\x07`、`\x1b(B`）——直接忽略
_ESC = re.compile(r"\x1b[^\[\x1b]")


class Terminal:
    """固定尺寸的字符网格 + 回滚区。"""

    def __init__(self, width: int = 60, height: int = 12) -> None:
        self.width = width
        self.height = height
        # 刷新线程与主线程会同时碰它（等待提示的 ticker）→ 加锁，测试读屏不受竞态影响
        self._lock = threading.Lock()
        self._screen: list[str] = [""] * height      # 每行已写入的文本（可变长）
        self._row = 0
        self._col = 0
        self.scrollback: list[str] = []              # 滚出屏幕的行
        self.bytes_written = 0
        self._pending: list[str] = []                # 收到一半的转义序列

    # ── 查询 ────────────────────────────────────────────────

    @property
    def visible(self) -> list[str]:
        """可视区非空行（右去空白）。"""
        with self._lock:
            return [ln.rstrip() for ln in self._screen]

    def text(self) -> str:
        """可视区全文（保留空行）。"""
        with self._lock:
            return "\n".join(ln.rstrip() for ln in self._screen)

    def scrollback_text(self) -> str:
        with self._lock:
            return "\n".join(self.scrollback)

    def lines_with(self, needle: str) -> list[str]:
        """可视区里包含 needle 的行。"""
        return [ln for ln in self.visible if needle in ln]

    # ── 写入 ────────────────────────────────────────────────

    def feed(self, data: str) -> None:
        with self._lock:
            self.bytes_written += len(data)
            for ch in data:
                if self._pending:
                    self._pending.append(ch)
                    self._flush_pending()
                    continue
                if ch == "\x1b":
                    self._pending = [ch]
                elif ch == "\n":
                    self._linefeed()
                elif ch == "\r":
                    self._col = 0
                elif ch == "\b":
                    self._col = max(0, self._col - 1)
                elif ch == "\t":
                    self._put(" " * (8 - self._col % 8))
                elif ch >= " ":
                    self._put(ch)

    def _flush_pending(self) -> None:
        seq = "".join(self._pending)
        m = _CSI.match(seq)
        if m:
            self._csi(m.group(1), m.group(2))
            self._pending = []
            return
        if _ESC.match(seq):
            # 非 CSI 的转义（两字符）——直接丢弃
            if len(seq) >= 2:
                self._pending = []
            return
        # 还没收全（参数还在后面）
        if len(seq) > 16:      # 防御：垃圾序列不要卡死
            self._pending = []

    def _csi(self, params: str, final: str) -> None:
        nums = [int(p) for p in params.split(";") if p.isdigit()]
        n = nums[0] if nums else 1
        if final == "A":
            self._row = max(0, self._row - n)
        elif final == "B":
            self._row = min(self.height - 1, self._row + n)
        elif final == "C":
            self._col = min(self.width - 1, self._col + n)
        elif final == "D":
            self._col = max(0, self._col - n)
        elif final == "G":
            self._col = max(0, n - 1)
        elif final == "H":
            self._row = max(0, (nums[0] if nums else 1) - 1)
            self._col = max(0, (nums[1] if len(nums) > 1 else 1) - 1)
        elif final == "K":
            mode = nums[0] if nums else 0
            line = self._screen[self._row]
            if mode == 0:
                self._screen[self._row] = line[: self._col]
            elif mode == 1:
                self._screen[self._row] = " " * self._col + line[self._col:]
            else:
                self._screen[self._row] = ""
        elif final == "J":
            if (nums[0] if nums else 0) == 2:
                self._screen = [""] * self.height
                self._row = self._col = 0
        # 其余（SGR 的 m、光标显隐的 ?25h/l、回车类）忽略

    def _put(self, text: str) -> None:
        for ch in text:
            line = self._screen[self._row]
            if self._col >= self.width:          # 自动折行
                self._linefeed()
            line = self._screen[self._row]
            if len(line) < self._col:
                line += " " * (self._col - len(line))
            self._screen[self._row] = line[: self._col] + ch + line[self._col + 1:]
            self._col += 1

    def _linefeed(self) -> None:
        if self._row >= self.height - 1:
            self.scrollback.append(self._screen[0].rstrip())
            self._screen = self._screen[1:] + [""]
        else:
            self._row += 1
        self._col = 0


class TerminalFile:
    """把 Rich 的输出喂给 `Terminal` 的文件对象（`Console(file=...)` 用）。"""

    def __init__(self, terminal: Terminal) -> None:
        self.terminal = terminal

    def write(self, data: str) -> int:
        self.terminal.feed(data)
        return len(data)

    def flush(self) -> None:      # Console 会调
        pass

    def isatty(self) -> bool:
        return True

    @property
    def encoding(self) -> str:
        return "utf-8"
