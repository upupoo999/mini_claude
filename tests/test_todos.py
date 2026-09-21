"""待办机制（W6-T5）：数据 / 校验 / 工具 / 事件 / `/todos`。

三层各自独立可测，所以分三组：
1. `core.todos` —— 纯数据：校验矩阵、渲染、从历史读回、投影板
2. `todo_write` 工具 —— 契约：校验不过就整条拒绝、成功才出结构化结果
3. 接线 —— 工具 → 板子 → loop 广播 `TodosUpdated`（含"同轮多次各发一次"）

为什么"同轮多次"要单独钉：契约写死了每次调用都广播（消费方以最后一次为准），
图省事只发第一次的话显示会停在中间态，而且从历史重建的结果和它对不上。
"""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.context.archiver import CompactArchiver
from mini_claude.context.assembler import ContextAssembler
from mini_claude.context.state import CompressionState
from mini_claude.context.todo_inject import TodoSnapshotInjector
from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from mini_claude.core.protocols import CompressEvent, ToolContext
from mini_claude.core.run import Run
from mini_claude.core.todos import (
    MAX_TODOS,
    REMINDER_MARK,
    TODO_TOOL_NAME,
    TodoBoard,
    TodoFormatError,
    TodoItem,
    is_todo_reminder,
    last_todos_in,
    parse_todos,
    render_panel,
    render_reminder,
    render_snapshot,
    stale_rounds,
    summarize,
    user_turns,
)
from mini_claude.core.events import TodosUpdated
from mini_claude.models.mock import MockModel
from mini_claude.tools.builtin.todo import make_todo_write_tool
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter


def _event() -> CompressEvent:
    return CompressEvent(trigger="trigger", dropped_turns=3, kept_turns=2)


def _items(*specs) -> list[dict]:
    """便捷构造：`_items(("读源码", "pending"), ...)`。"""
    return [
        {"content": c, "activeForm": c + "中", "status": s} for c, s in specs
    ]


class TestParseTodos(unittest.TestCase):
    def test_合法输入(self):
        todos = parse_todos(_items(("a", "pending"), ("b", "in_progress")))
        self.assertEqual([t.content for t in todos], ["a", "b"])
        self.assertEqual(todos[1].status, "in_progress")

    def test_空列表是合法的清空(self):
        self.assertEqual(parse_todos([]), ())

    def test_超过上限(self):
        with self.assertRaises(TodoFormatError) as ctx:
            parse_todos(_items(*[(f"t{i}", "pending") for i in range(MAX_TODOS + 1)]))
        self.assertIn("too many todos", str(ctx.exception))

    def test_最多一个_in_progress(self):
        with self.assertRaises(TodoFormatError) as ctx:
            parse_todos(_items(("a", "in_progress"), ("b", "in_progress")))
        self.assertIn("at most one", str(ctx.exception))

    def test_状态枚举非法(self):
        with self.assertRaises(TodoFormatError) as ctx:
            parse_todos([{"content": "a", "activeForm": "A", "status": "doing"}])
        self.assertIn("status must be one of", str(ctx.exception))

    def test_缺字段与空内容(self):
        for bad in (
            [{"activeForm": "A", "status": "pending"}],
            [{"content": "  ", "activeForm": "A", "status": "pending"}],
            [{"content": "a", "status": "pending"}],
        ):
            with self.assertRaises(TodoFormatError):
                parse_todos(bad)

    def test_content_去重(self):
        with self.assertRaises(TodoFormatError) as ctx:
            parse_todos(_items(("a", "pending"), ("a", "completed")))
        self.assertIn("duplicate", str(ctx.exception))

    def test_非列表直接拒绝(self):
        for bad in (None, "a", {"todos": []}, [1, 2]):
            with self.assertRaises(TodoFormatError):
                parse_todos(bad)


class TestRender(unittest.TestCase):
    def test_摘要(self):
        self.assertEqual(summarize(()), "cleared")
        self.assertEqual(summarize(parse_todos(_items(("a", "completed"), ("b", "pending")))), "1/2 completed")
        # 进行中的那一项要露出来（用户想知道"现在在干嘛"）
        self.assertIn("b", summarize(parse_todos(_items(("a", "completed"), ("b", "in_progress")))))

    def test_状态栏行与截断(self):
        todos = parse_todos(_items(*[(f"t{i}", "pending") for i in range(9)]))
        full = render_panel(todos, max_lines=None)
        self.assertEqual(len(full), 9, "用户显式要看 → 不截断")
        self.assertEqual(full[0], "[ ] t0")
        panel = render_panel(todos)
        self.assertEqual(len(panel), 6, "状态栏这块不超过 max_lines 行")
        self.assertIn("(+4 more)", panel[-1])

    def test_状态标记(self):
        todos = parse_todos(_items(("a", "completed"), ("b", "in_progress"), ("c", "pending")))
        self.assertEqual([t.line() for t in todos], ["[x] a", "[>] b", "[ ] c"])


class _FakeHistory:
    """构造一段"模型调 todo_write → 工具回结果"的历史。"""

    @staticmethod
    def build(*payloads: object, name: str = TODO_TOOL_NAME) -> list:
        history: list = [UserMessage(content="任务")]
        for i, payload in enumerate(payloads):
            call = ToolCall(id=f"c{i}", name=name, arguments={})
            history.append(AssistantMessage(content=None, tool_calls=[call]))
            content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
            history.append(ToolMessage(tool_call_id=call.id, content=content))
        return history


class TestLastTodosIn(unittest.TestCase):
    def test_读回最后一次(self):
        first = {"todos": _items(("a", "pending"))}
        second = {"todos": _items(("a", "completed"), ("b", "in_progress"))}
        history = _FakeHistory.build(first, second)
        todos = last_todos_in(history)
        self.assertEqual([t.content for t in todos], ["a", "b"], "以最后一次为准")

    def test_没写过返回_None(self):
        self.assertIsNone(last_todos_in([]))
        self.assertIsNone(last_todos_in([UserMessage(content="hi")]))
        self.assertIsNone(last_todos_in(_FakeHistory.build(name="read_file")))

    def test_不是结构化结果就跳过(self):
        """旧格式 / 被截断的结果不能让待办块误判成空（宁可保持上一次）。"""
        good = {"todos": _items(("a", "completed"))}
        history = _FakeHistory.build(good, "Todos updated (1/1)")
        self.assertEqual([t.content for t in last_todos_in(history)], ["a"])

    def test_清空也是一次状态(self):
        history = _FakeHistory.build({"todos": _items(("a", "pending"))}, {"todos": []})
        self.assertEqual(last_todos_in(history), ())


class TestTodoBoard(unittest.TestCase):
    def test_写入推进版本号(self):
        board = TodoBoard()
        self.assertTrue(board.is_empty())
        board.update(parse_todos(_items(("a", "pending"))))
        self.assertEqual(board.revision, 1)
        self.assertFalse(board.is_empty())
        board.update(parse_todos(_items(("a", "completed"))))
        self.assertEqual(board.revision, 2)

    def test_清空只在有内容时算变化(self):
        board = TodoBoard()
        self.assertFalse(board.clear(), "空板子清空 = 什么都没发生")
        board.update(parse_todos(_items(("a", "pending"))))
        self.assertTrue(board.clear())
        self.assertTrue(board.is_empty())

    def test_从历史重建(self):
        board = TodoBoard()
        board.rebuild(last_todos_in(_FakeHistory.build({"todos": _items(("a", "in_progress"))})))
        self.assertEqual([t.content for t in board.todos], ["a"])
        board.rebuild(None)   # 会话里没有待办 → 板子空
        self.assertTrue(board.is_empty())


class TestTodoWriteTool(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.board = TodoBoard()
        self.tool = make_todo_write_tool(self.board)

    async def _run(self, args):
        return await self.tool.run(args, ToolContext(cwd="."))

    async def test_成功写入并返回结构化结果(self):
        result = await self._run({"todos": _items(("读源码", "in_progress"))})
        self.assertTrue(result.ok)
        payload = json.loads(result.output)          # 出参必须是可解析的 JSON
        self.assertEqual(payload["summary"], "0/1 completed · 读源码")
        self.assertEqual(payload["todos"][0]["activeForm"], "读源码中")
        self.assertEqual(self.board.revision, 1)

    async def test_校验失败整条拒绝且状态不变(self):
        result = await self._run({"todos": [{"content": "a"}]})
        self.assertFalse(result.ok)
        self.assertTrue(result.is_error)
        self.assertIn("todo_write rejected", result.output)
        self.assertEqual(self.board.revision, 0, "失败不能改状态（部分生效最难查）")

    async def test_空列表等于收起这一块(self):
        self.board.update(parse_todos(_items(("a", "pending"))))
        result = await self._run({"todos": []})
        self.assertTrue(result.ok)
        self.assertTrue(self.board.is_empty())
        self.assertEqual(json.loads(result.output)["summary"], "cleared")

    def test_能力元数据(self):
        caps = self.tool.capabilities
        self.assertTrue(caps.read_only, "只改会话状态 → 不该触发审批")
        self.assertTrue(caps.plan_safe)
        self.assertTrue(caps.pinned, "常驻状态 → 所在工具回合免疫压缩")
        self.assertFalse(caps.concurrency_safe, "写状态必须串行，事件顺序才有保证")


class _RecordingModel:
    """记录每次模型调用看到的完整消息（断言"模型真的看到了提醒"要用它）。"""

    def __init__(self, inner):
        self._inner = inner
        self.seen: list[list[Message]] = []

    async def complete(self, messages, tools=None):
        self.seen.append(list(messages))
        return await self._inner.complete(messages, tools)

    async def stream(self, messages, tools=None, on_delta=None):
        self.seen.append(list(messages))
        return await self._inner.stream(messages, tools, on_delta=on_delta)

    @property
    def remaining(self) -> int:
        return self._inner.remaining


class _E2E(unittest.IsolatedAsyncioTestCase):
    """跑真 loop（MockModel 脚本化）—— 工具 → 板子 → 事件 → 历史 整条链。"""

    def _agent(self, script, *, tools=(TODO_TOOL_NAME, "read_file"), model=None):
        self.events: list = []
        self.tmp = tempfile.mkdtemp()
        loop = create_agent(
            config=AgentConfig(
                model=ModelConfig(name="mock"), system_prompt="s",
                tools=list(tools), permission_mode="default",
            ),
            run_config=RunConfig(),
            approval=AutoApproveHandler(),
            presenter=NullPresenter(),
            model=model or MockModel(script),
            checkpoint_root=self.tmp,
        )
        loop._event_sink = self.events.append      # 直接收事件（不经过 presenter）
        return loop

    async def _run(self, loop):
        run = Run(run_id="r-todo", task="多步任务", cwd=Path(self.tmp))
        await loop.run(run, "多步任务", "sys")
        return run


class TestTodoWiring(_E2E):
    async def test_工具写入被广播且历史可重建(self):
        first = _items(("读源码", "in_progress"))
        second = _items(("读源码", "completed"), ("写测试", "in_progress"))
        loop = self._agent([[("todo_write", {"todos": first})],
                            [("todo_write", {"todos": second})], "done"])
        await self._run(loop)

        todos_events = [e for e in self.events if isinstance(e, TodosUpdated)]
        self.assertEqual(len(todos_events), 2)
        self.assertEqual(todos_events[0].todos[0].content, "读源码")
        self.assertEqual([t.content for t in todos_events[1].todos], ["读源码", "写测试"])
        # 事件发生在对应工具的结果之后（显示不会先于工具结果更新）
        order = [type(e).__name__ for e in self.events]
        completed = [i for i, n in enumerate(order) if n == "ToolCallCompleted"]
        emitted = [i for i, n in enumerate(order) if n == "TodosUpdated"]
        self.assertEqual([i > j for i, j in zip(emitted, completed)], [True, True])

        self.assertEqual([t.content for t in loop.todo_board.todos], ["读源码", "写测试"])
        self.assertEqual(last_todos_in(loop.session.history), loop.todo_board.todos)

    async def test_同轮多次调用各发一次_以最后一次为准(self):
        """契约：按 tool_calls 顺序执行、每次调用都广播，消费方以最后一次为准。"""
        loop = self._agent([
            [("todo_write", {"todos": _items(("a", "in_progress"))}),
             ("todo_write", {"todos": _items(("a", "completed"), ("b", "pending"))})],
            "done",
        ])
        await self._run(loop)

        todos_events = [e for e in self.events if isinstance(e, TodosUpdated)]
        self.assertEqual(len(todos_events), 2, "每次调用各发一次，不许合并")
        self.assertEqual([t.content for t in todos_events[0].todos], ["a"])
        self.assertEqual([t.content for t in todos_events[1].todos], ["a", "b"])
        self.assertEqual([t.content for t in loop.todo_board.todos], ["a", "b"])

    async def test_校验失败不广播也不改状态(self):
        loop = self._agent([[("todo_write", {"todos": [{"content": "a"}]})], "done"])
        await self._run(loop)

        self.assertEqual([e for e in self.events if isinstance(e, TodosUpdated)], [])
        self.assertTrue(loop.todo_board.is_empty())
        # 模型看得到错误（能自己改），但错误不进状态
        tool_msgs = [m for m in loop.session.history if isinstance(m, ToolMessage)]
        self.assertIn("todo_write rejected", tool_msgs[0].content)

    async def test_不在启用清单时被拦下(self):
        """启用清单是硬的：清单外不许执行，也就不会广播。"""
        loop = self._agent([[("todo_write", {"todos": _items(("a", "pending"))})], "done"],
                           tools=("read_file",))
        await self._run(loop)

        self.assertEqual([e for e in self.events if isinstance(e, TodosUpdated)], [])
        self.assertTrue(loop.todo_board.is_empty())
        tool_msgs = [m for m in loop.session.history if isinstance(m, ToolMessage)]
        self.assertIn("not enabled", tool_msgs[0].content)


class TestTodosCommand(unittest.TestCase):
    """`/todos` 命令：只读展示 + `clear` 只清显示。"""

    def setUp(self):
        from mini_claude.entrypoints import commands

        self.commands = commands
        self.loop = type("Loop", (), {})()
        self.loop.todo_board = TodoBoard()

    def _run(self, line):
        import io

        from rich.console import Console

        buf = io.StringIO()
        original = self.commands._console
        self.commands._console = Console(file=buf, force_terminal=False, width=100, no_color=True)
        try:
            self.assertTrue(self.commands.cmd_todos(self.loop, line))
        finally:
            self.commands._console = original
        return buf.getvalue()

    def test_板子为空给出提示(self):
        out = self._run("/todos")
        self.assertIn("no todos yet", out)

    def test_列出全部待办(self):
        self.loop.todo_board.update(parse_todos(_items(("a", "completed"), ("b", "in_progress"))))
        out = self._run("/todos")
        self.assertIn("1/2 completed", out)
        self.assertIn("[x] a", out)
        self.assertIn("[>] b", out)

    def test_clear_只清显示(self):
        self.loop.todo_board.update(parse_todos(_items(("a", "pending"))))
        out = self._run("/todos clear")
        self.assertIn("已清空", out)
        self.assertTrue(self.loop.todo_board.is_empty())
        self.assertIn("no todos yet", self._run("/todos"))

    def test_没有板子时说清楚(self):
        self.loop.todo_board = None
        self.assertIn("not available", self._run("/todos"))

    def test_clear_后状态栏里这块跟着消失(self):
        """待办只在底部状态栏显示（2026-09-21 起）。

        状态栏是**每帧现读** `loop.todo_board` 的（`ui.toolbar_text`），所以不存在
        "推给屏幕"这回事 —— 这条用例锁的是用户看到的结果：清完，状态栏里没这一块了。
        """
        from mini_claude.entrypoints.ui import toolbar_text
        from mini_claude.entrypoints.plan import PlanState

        plan = PlanState("sys")
        self.loop.todo_board.update(parse_todos(_items(("读源码", "pending"))))
        before = toolbar_text(self.loop, plan, default_mode="default", default_model="mock")
        self.assertIn("读源码", before, "清空之前状态栏里有它")

        self._run("/todos clear")
        after = toolbar_text(self.loop, plan, default_mode="default", default_model="mock")
        self.assertNotIn("读源码", after, "清空之后状态栏里不该还有它")
        self.assertIn("<b>default</b>", after, "状态行本身照旧")


class TestTodoBoardSyncOnResume(unittest.TestCase):
    """换会话 / 回滚归档后，待办必须跟着历史走（否则显示的是别的会话的状态）。"""

    def test_按历史重建(self):
        from mini_claude.entrypoints.repl import sync_todo_board

        board = TodoBoard()
        board.update(parse_todos(_items(("旧会话的待办", "pending"))))

        session = type("S", (), {})()
        session.history = _FakeHistory.build({"todos": _items(("新会话的待办", "in_progress"))})
        sync_todo_board(type("L", (), {"todo_board": board})(), session)
        self.assertEqual([t.content for t in board.todos], ["新会话的待办"])

        session.history = _FakeHistory.build()      # 这个会话没有待办
        sync_todo_board(type("L", (), {"todo_board": board})(), session)
        self.assertTrue(board.is_empty())


if __name__ == "__main__":
    unittest.main()


# ── T6：快照 / 提醒 / nag 判定 ────────────────────────────────

class TestSnapshotAndReminder(unittest.TestCase):
    """快照与提醒文案：给模型看的东西不许截断，且必须可识别为"内部消息"。"""

    def test_快照全量不截断(self):
        todos = parse_todos(_items(*[(f"t{i}", "pending") for i in range(10)]))
        snapshot = render_snapshot(todos)
        self.assertEqual(len(snapshot.splitlines()), 10)
        # 与状态栏的差别：状态栏会省行，快照不会（省行会让模型以为待办变少了）
        self.assertNotIn("more)", snapshot)
        self.assertEqual(len(render_panel(todos)), 6)

    def test_快照标记与状态栏一致(self):
        todos = parse_todos(_items(("a", "completed"), ("b", "in_progress"), ("c", "pending")))
        self.assertEqual(render_snapshot(todos).splitlines(), render_panel(todos, max_lines=None))

    def test_提醒带内部标记且含快照(self):
        todos = parse_todos(_items(("读源码", "in_progress")))
        text = render_reminder(todos, stale_rounds=3)
        self.assertTrue(text.startswith(REMINDER_MARK))
        self.assertIn(render_snapshot(todos), text)
        self.assertIn("3 turns", text)
        self.assertIn("empty list", text, "必须给出「全部完成就传空列表」这个出口")

    def test_只有带标记的_user_消息算提醒(self):
        self.assertTrue(is_todo_reminder(UserMessage(content=REMINDER_MARK + "\nx")))
        self.assertFalse(is_todo_reminder(UserMessage(content="先说话\n" + REMINDER_MARK)))
        self.assertFalse(is_todo_reminder(UserMessage(content="普通用户消息")))
        self.assertFalse(is_todo_reminder(AssistantMessage(content=REMINDER_MARK)))

    def test_轮数统计不含提醒(self):
        msgs = [
            UserMessage(content="第一句"),
            AssistantMessage(content="ok"),
            UserMessage(content=render_reminder(parse_todos(_items(("a", "pending"))), stale_rounds=3)),
            UserMessage(content="第二句"),
        ]
        self.assertEqual(user_turns(msgs), 2)


class TestStaleRounds(unittest.TestCase):
    """nag 判定的唯一输入：距最近锚点过了几轮用户消息。"""

    def _history(self, *bodies, todo_at=None):
        """构造历史：每个 body 一轮（user + assistant），todo_at 指定哪轮带 todo_write 结果。"""
        msgs: list[Message] = [SystemMessage(content="s")]
        for i, body in enumerate(bodies):
            msgs.append(UserMessage(content=body))
            if i == todo_at:
                call = ToolCall(id=f"c{i}", name=TODO_TOOL_NAME, arguments={})
                msgs.append(AssistantMessage(content=None, tool_calls=[call]))
                msgs.append(ToolMessage(tool_call_id=f"c{i}", content=json.dumps(
                    {"todos": _items(("a", "in_progress")), "summary": "0/1 completed"},
                    ensure_ascii=False,
                )))
            else:
                msgs.append(AssistantMessage(content="ok"))
        return msgs

    def test_没有锚点时按最久算(self):
        self.assertEqual(stale_rounds(self._history("一", "二", "三", "四")), 3)

    def test_锚点之后的轮数(self):
        # 第 2 轮写了待办 → 之后还有 2 轮用户消息
        self.assertEqual(stale_rounds(self._history("一", "二", "三", "四", todo_at=1)), 2)

    def test_刚好写过待办时归零(self):
        self.assertEqual(stale_rounds(self._history("一", "二", todo_at=1)), 0)

    def test_提醒本身是锚点_不会重复计数(self):
        """不认提醒的话，下一轮又数到阈值 → 每轮刷一条。"""
        msgs = self._history("一", "二", "三", todo_at=0)
        msgs.append(UserMessage(content=render_reminder(
            parse_todos(_items(("a", "pending"))), stale_rounds=3)))
        msgs.append(UserMessage(content="四"))
        self.assertEqual(stale_rounds(msgs), 1)

    def test_新的_todo_write_覆盖旧的锚点(self):
        msgs = self._history("一", "二", "三", todo_at=0)
        msgs.append(UserMessage(content=render_reminder(
            parse_todos(_items(("a", "pending"))), stale_rounds=3)))
        msgs.extend(self._history("四", todo_at=0)[1:])   # 用户又写了一次待办
        self.assertEqual(stale_rounds(msgs), 0)

    def test_limit_到达即停(self):
        msgs = self._history(*[str(i) for i in range(9)], todo_at=0)
        self.assertEqual(stale_rounds(msgs, limit=3), 3)
        self.assertEqual(stale_rounds(msgs, limit=99), 8)


class TestTodoSnapshotInjector(unittest.IsolatedAsyncioTestCase):
    """压缩后重注入：把板子上的待办补回上下文（板子空则什么都不补）。"""

    def test_实现_CompressObserver_契约(self):
        """装配层按鸭子类型调用：必须是 async after_compress（同步函数在 await 时才炸）。"""
        self.assertTrue(
            asyncio.iscoroutinefunction(TodoSnapshotInjector(TodoBoard()).after_compress)
        )

    async def test_空板子不注入(self):
        items = await TodoSnapshotInjector(TodoBoard()).after_compress(_event())
        self.assertEqual(items, [])

    async def test_非空板子注入一条快照(self):
        board = TodoBoard()
        board.update(parse_todos(_items(("读源码", "completed"), ("写测试", "in_progress"))))
        items = await TodoSnapshotInjector(board).after_compress(_event())

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].kind, "todo")
        self.assertIn(render_snapshot(board.todos), items[0].text)

    async def test_压缩后下一轮真的注入了快照(self):
        """接线验证：真 assembler + 真板子 + 真归档 → 快照出现在下一轮消息里。"""
        from tests.test_compression import cfg, make_turns, tmp_paths

        tmp = tempfile.mkdtemp()
        asm = ContextAssembler(config=cfg(), archiver=CompactArchiver(paths=tmp_paths(tmp)))
        board = TodoBoard()
        board.update(parse_todos(_items(("读源码", "in_progress"))))
        asm.add_compress_observer(TodoSnapshotInjector(board))
        msgs = make_turns(5)
        st = CompressionState()

        await asm.assemble(msgs, state=st, revision=0)      # 触发压缩 → 攒下 pending
        out = await asm.assemble(msgs, state=st, revision=0)
        self.assertTrue(any("[>] 读源码" in (m.content or "") for m in out))
        self.assertEqual(st.pending_injections, [], "注入一次后清空")


class TestNagWiring(_E2E):
    """跑真 loop：多轮不碰待办 → 提醒恰好一条、进历史、模型看得见。"""

    def _agent(self, script, **kw):
        self.rec = _RecordingModel(MockModel(script))
        return super()._agent(script, model=self.rec, **kw)

    async def _say(self, loop, task, *, first=False):
        run = Run(run_id=f"r-{task}", task=task, cwd=Path(self.tmp))
        await loop.run(run, task, "sys", session=None if first else loop.session)
        return run

    async def test_三轮不更新只提醒一次(self):
        loop = self._agent([
            [("todo_write", {"todos": _items(("读源码", "in_progress"))})],
            "ok", "ok", "ok", "ok", "ok", "ok",
        ])
        for i in range(6):
            await self._say(loop, f"第{i}轮", first=(i == 0))

        reminders = [m for m in loop.session.history if is_todo_reminder(m)]
        self.assertEqual(len(reminders), 1, "第 4 轮触发一次；之后锚点是提醒本身，不许每轮刷")
        self.assertIn("[>] 读源码", reminders[0].content)

        # 位置：提醒排在"第 4 轮"的用户消息之后（前 3 轮都不到阈值）
        users = [m for m in loop.session.history if isinstance(m, UserMessage)]
        self.assertEqual(users.index(reminders[0]), 4)

    async def test_模型确实收到提醒且只收到一条(self):
        """只进历史不发给模型 = 提醒形同虚设，所以两边都要断言。"""
        loop = self._agent([
            [("todo_write", {"todos": _items(("读源码", "in_progress"))})],
            "ok", "ok", "ok", "ok",
        ])
        for i in range(4):
            await self._say(loop, f"第{i}轮", first=(i == 0))

        # 前 4 次调用（第 1 轮的 2 次 + 第 2/3 轮）都没有；第 5 次（第 4 轮）才有
        sent = [[m.content or "" for m in call] for call in self.rec.seen]
        self.assertEqual([any(REMINDER_MARK in c for c in call) for call in sent],
                         [False, False, False, False, True])
        # 同一次调用里只出现一条（assemble 可能把历史原样返回，重复 append 会出两条）
        self.assertEqual(sum(1 for c in sent[-1] if REMINDER_MARK in c), 1)

    async def test_历史原样返回时不重复追加(self):
        """`assemble` 无注入时把历史原样返回 —— 那时发送列表就是历史，不许 append 两次。

        这类"两个引用指向同一个 list"的写法最容易在重构后悄悄变成重复注入，
        所以直接对判定函数钉一个单测，不依赖某条 e2e 路径恰好走到哪一支。
        """
        from mini_claude.session.manager import SessionManager

        loop = self._agent([])
        loop.todo_board.update(parse_todos(_items(("a", "pending"))))

        session = SessionManager("sys")
        for i in range(3):
            session.add_user(f"第{i}轮")

        sent = session.history                      # 同一份对象（无注入的那条路径）
        loop._maybe_remind_todos(session, sent)
        self.assertEqual(len([m for m in sent if isinstance(m, UserMessage)]), 4)

        session.add_user("再一轮")
        copied = list(session.history)              # 复制品（有注入的那条路径）
        loop._maybe_remind_todos(session, copied)
        self.assertEqual(len([m for m in copied if is_todo_reminder(m)]), 1)

    async def test_板子为空时永不提醒(self):
        loop = self._agent(["ok", "ok", "ok", "ok"])
        for i in range(4):
            await self._say(loop, f"第{i}轮", first=(i == 0))

        self.assertEqual([m for m in loop.session.history if is_todo_reminder(m)], [])


class TestTodoPanelE2E(unittest.IsolatedAsyncioTestCase):
    """真 loop + 真 Presenter + 模拟终端：待办**不进终端**，其余照常（2026-09-21）。"""

    async def test_run_期终端里不出现待办(self):
        from rich.console import Console

        from mini_claude.core.events import RunCompleted
        from mini_claude.transport.presenter import RichPresenter
        from mini_claude.transport.screen import Screen
        from tests.terminal import Terminal, TerminalFile

        term = Terminal(width=60, height=20)
        screen = Screen(Console(
            file=TerminalFile(term), force_terminal=True, width=60, height=20, no_color=True,
        ))
        # Live 活动时 Rich 会替换 sys.stdout —— 用完必须收干净（否则测试输出会被写进模拟终端）
        self.addCleanup(lambda: (screen.end_stream(), screen.set_busy(None)))

        tmp = tempfile.mkdtemp()
        loop = create_agent(
            config=AgentConfig(
                model=ModelConfig(name="mock"), system_prompt="s",
                tools=[TODO_TOOL_NAME, "read_file"], permission_mode="default",
            ),
            run_config=RunConfig(),
            approval=AutoApproveHandler(),
            presenter=NullPresenter(),
            model=MockModel([
                [("todo_write", {"todos": _items(("读源码", "in_progress"))})],
                "done",
            ]),
            checkpoint_root=tmp,
        )

        presenter = RichPresenter(streaming=False, screen=screen)
        screens: list[list[str]] = []
        events: list = []

        def sink(event):
            presenter(event)
            events.append(event)
            screens.append([ln for ln in term.visible if ln])

        loop._event_sink = sink
        await loop.run(Run(run_id="r1", task="多步任务", cwd=Path(tmp)), "多步任务", "sys")

        from mini_claude.core.events import TodosUpdated

        def has_panel(snap: list[str]) -> bool:
            return any(ln.startswith("☑ ") and "completed" in ln for ln in snap)

        # 事件照发（观测/状态栏都靠它），但**屏幕上任何时候都不该有面板**
        self.assertTrue(any(isinstance(e, TodosUpdated) for e in events),
                        "待办事件本身要发（面板撤了，事件不能跟着没）")
        self.assertFalse([i for i, snap in enumerate(screens) if has_panel(snap)],
                         "待办只走底部状态栏：Run 期间终端里不该出现面板")
        self.assertTrue(any(any("  ☑ Todo (0/1)" in ln for ln in snap) for snap in screens),
                        "工具行照常（面板撤了不影响普通打印）")
        self.assertTrue(any("done" in ln for ln in screens[-1]))
        self.assertIsInstance(loop.session.history[-1], AssistantMessage)
