"""待办机制（W6-T5）：数据 / 校验 / 工具 / 事件 / `/todos`。

三层各自独立可测，所以分三组：
1. `core.todos` —— 纯数据：校验矩阵、渲染、从历史读回、投影板
2. `todo_write` 工具 —— 契约：校验不过就整条拒绝、成功才出结构化结果
3. 接线 —— 工具 → 板子 → loop 广播 `TodosUpdated`（含"同轮多次各发一次"）

为什么"同轮多次"要单独钉：契约写死了每次调用都广播（消费方以最后一次为准），
图省事只发第一次的话面板会停在中间态，而且从历史重建的结果和面板不一致。
"""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.core.messages import AssistantMessage, ToolCall, ToolMessage, UserMessage
from mini_claude.core.protocols import ToolContext
from mini_claude.core.run import Run
from mini_claude.core.todos import (
    MAX_TODOS,
    TODO_TOOL_NAME,
    TodoBoard,
    TodoFormatError,
    TodoItem,
    last_todos_in,
    parse_todos,
    render_panel,
    summarize,
)
from mini_claude.core.events import TodosUpdated
from mini_claude.models.mock import MockModel
from mini_claude.tools.builtin.todo import make_todo_write_tool
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter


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

    def test_面板行与截断(self):
        todos = parse_todos(_items(*[(f"t{i}", "pending") for i in range(9)]))
        full = render_panel(todos, max_lines=None)
        self.assertEqual(len(full), 9, "用户显式要看 → 不截断")
        self.assertEqual(full[0], "[ ] t0")
        panel = render_panel(todos)
        self.assertEqual(len(panel), 6, "常驻面板不超过 max_lines 行")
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
        """旧格式 / 被截断的结果不能让面板误判成空（宁可保持上一次）。"""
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
        board.rebuild(None)   # 会话里没有待办 → 面板空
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

    async def test_空列表等于收起面板(self):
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


class _E2E(unittest.IsolatedAsyncioTestCase):
    """跑真 loop（MockModel 脚本化）—— 工具 → 板子 → 事件 → 历史 整条链。"""

    def _agent(self, script, *, tools=(TODO_TOOL_NAME, "read_file")):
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
            model=MockModel(script),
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
        # 事件发生在对应工具的结果之后（面板不会先于工具结果更新）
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

    def test_空面板给出提示(self):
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


class TestTodoBoardSyncOnResume(unittest.TestCase):
    """换会话 / 回滚归档后，面板必须跟着历史走（否则显示的是别的会话的状态）。"""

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
