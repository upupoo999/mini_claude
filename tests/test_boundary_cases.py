"""W6-T12：W4 遗留的三个边界用例（错误呈现，全离线）。

三条都问同一个问题：**出错时用户看得懂吗、进程还活着吗**。

1. 摘要超时 → 只丢不摘（降级明确）+ 一行理由，Run 不中断
2. 归档目录写不出去 → **历史保持原样**（归档是被丢轮次的唯一副本）+ 一行理由，进程不崩
3. 配置文件不可读 → 启动一行明确提示 + 指向 `mini-claude config` + 说清"已退出"

`make_turns` / `cfg` 复用 `tests.test_compress_visibility` 里的同名工具（同一套压缩夹具，
避免两个文件各写一份阈值常数）。
"""
import io
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

from mini_claude.config.loader import ConfigError, load_app_config
from mini_claude.config.paths import StoragePaths
from mini_claude.config.run import RunConfig
from mini_claude.context.archiver import CompactArchiver
from mini_claude.context.assembler import ContextAssembler
from mini_claude.core.errors import NetworkModelError
from mini_claude.core.events import ContextCompressed
from mini_claude.transport.presenter import compress_line
from tests.test_compress_visibility import cfg, make_turns, tmp_paths


def asm_for(tmp: str, reporter=None, summarizer=None) -> ContextAssembler:
    return ContextAssembler(
        config=cfg(),
        archiver=CompactArchiver(paths=tmp_paths(tmp)),
        summarizer=summarizer,
        reporter=reporter,
    )


class _Reporter:
    """收集 CompressReport（比事件适配器更贴近"装配层告诉 UI 什么"）。"""

    def __init__(self):
        # 注意别叫 `self.started`：那个名字归方法（端口按名字取），属性会把它遮住
        self.starts: list = []
        self.reports: list = []

    def started(self, kind, ratio):
        self.starts.append((kind, ratio))

    def finished(self, report):
        self.reports.append(report)


# ── 1. 摘要超时 ──────────────────────────────────────────────

class TestSummaryFailure(unittest.IsolatedAsyncioTestCase):
    async def test_摘要超时_降级为只丢不摘_并给一行理由(self):
        async def slow(dropped):
            raise TimeoutError("summary timeout")

        rep = _Reporter()
        msgs = make_turns(5)                       # 5 轮 ≥ compress_turns(3) → 触发
        asm = asm_for(tempfile.mkdtemp(), rep, slow)
        out = await asm.assemble(msgs)

        self.assertEqual([k for k, _ in rep.starts], ["auto"])    # 等过模型了
        self.assertEqual(len(rep.reports), 1)
        report = rep.reports[0]
        self.assertFalse(report.summary_used)
        self.assertGreater(report.removed_messages, 0)            # 只丢不摘 ≠ 不压
        self.assertIn("摘要超时", report.warning or "")
        self.assertLess(len(out), len(make_turns(5)))             # 历史真的短了

    async def test_模型层超时分类也能读(self):
        async def slow(dropped):
            raise NetworkModelError("读超时", detail="raw provider body")

        rep = _Reporter()
        await asm_for(tempfile.mkdtemp(), rep, slow).assemble(make_turns(5))

        warning = rep.reports[0].warning or ""
        self.assertIn("摘要没写成功", warning)
        self.assertIn("网络错误", warning)
        self.assertNotIn("raw provider body", warning)             # detail 只进日志

    async def test_摘要成功时没有警告(self):
        async def ok(dropped):
            return "SUMMARY"

        rep = _Reporter()
        await asm_for(tempfile.mkdtemp(), rep, ok).assemble(make_turns(5))

        self.assertIsNone(rep.reports[0].warning)
        self.assertTrue(rep.reports[0].summary_used)

    def test_警告进结果行(self):
        line = compress_line(ContextCompressed(
            run_id="r1", kind="auto", removed_messages=6, removed_tool_rounds=2,
            freed_tokens=900, summary_used=False, warning="摘要超时 —— 本次只丢轮、没写摘要",
        ))
        self.assertIn("⚠ 摘要超时", line.plain)


# ── 2. 归档目录写不出去 ──────────────────────────────────────

class TestArchiveUnwritable(unittest.IsolatedAsyncioTestCase):
    def block_archives(self, tmp: str, paths: StoragePaths, cwd: Path) -> Path:
        """在 `archives/` 的位置放一个**普通文件** → mkdir 必失败（不依赖 uid/chmod）。"""
        archives = paths.archives_dir(cwd, "session")
        archives.parent.mkdir(parents=True, exist_ok=True)
        archives.write_text("我是文件，不是目录", encoding="utf-8")
        return archives

    async def test_不崩_不丢历史_给一行理由(self):
        tmp = tempfile.mkdtemp()
        cwd = Path.cwd()
        paths = tmp_paths(tmp)
        self.block_archives(tmp, paths, cwd)

        rep = _Reporter()
        asm = ContextAssembler(
            config=cfg(),
            archiver=CompactArchiver(paths=paths, cwd=cwd),
            reporter=rep,
        )
        msgs = make_turns(5)
        before = list(msgs)
        out = await asm.assemble(msgs)             # 不该抛

        self.assertEqual(out, before)              # 什么都没删
        self.assertEqual(msgs, before)
        self.assertEqual(rep.starts, [])           # 没走到摘要那步（省一次模型调用）
        self.assertEqual(len(rep.reports), 1)
        self.assertEqual(rep.reports[0].removed_messages, 0)
        self.assertIn("归档目录写不进去", rep.reports[0].warning or "")

    async def test_同一轮不重复刷同一行(self):
        tmp = tempfile.mkdtemp()
        paths = tmp_paths(tmp)
        self.block_archives(tmp, paths, Path.cwd())
        rep = _Reporter()
        asm = ContextAssembler(
            config=cfg(), archiver=CompactArchiver(paths=paths, cwd=Path.cwd()), reporter=rep,
        )
        await asm.assemble(make_turns(5))
        await asm.assemble(make_turns(5))          # 同一轮再 assemble（loop 每轮都会调）

        self.assertEqual(len(rep.reports), 1, "归档坏了不该每轮刷同一行")

    def test_跳过时结果行说跳过(self):
        line = compress_line(ContextCompressed(
            run_id="r1", kind="auto", removed_messages=0, removed_tool_rounds=0,
            freed_tokens=0, summary_used=False,
            warning="归档目录写不进去（[Errno 20] Not a directory）—— 历史保持原样",
        ))
        self.assertTrue(line.plain.startswith("⧉ 压缩跳过："), line.plain)
        self.assertIn("Not a directory", line.plain)


class TestArchiveFailureEndToEnd(unittest.IsolatedAsyncioTestCase):
    """端到端：归档写不出去时 **Run 照常跑完**（不是"没抛异常"就算过）。"""

    async def test_run_照常完成且历史没丢(self):
        from mini_claude.bootstrap.agent_factory import create_agent
        from mini_claude.config.agent import AgentConfig, ModelConfig
        from mini_claude.models.mock import MockModel
        from mini_claude.core.run import Run, RunStatus
        from mini_claude.session.manager import SessionManager
        from mini_claude.transport.approval import AutoApproveHandler
        from mini_claude.transport.presenter import NullPresenter

        tmp = tempfile.mkdtemp()
        paths = tmp_paths(tmp)
        archives = paths.archives_dir(Path.cwd(), "s1")
        archives.parent.mkdir(parents=True, exist_ok=True)
        archives.write_text("我是文件，不是目录", encoding="utf-8")

        events: list = []
        session = SessionManager("sys", session_id="s1")
        session.history[:] = make_turns(6)
        with mock.patch("mini_claude.context.archiver.DEFAULT_PATHS", paths):
            loop = create_agent(
                config=AgentConfig(
                    model=ModelConfig(name="mock"), system_prompt="s",
                    tools=["read_file"], permission_mode="default",
                ),
                run_config=cfg(max_context_window=2000, compress_threshold=0.5,
                               compress_turns=3, keep_recent_turns=1, compress_force_turns=999),
                approval=AutoApproveHandler(),
                presenter=NullPresenter(),
                model=MockModel(["done"]),
                checkpoint_root=tmp,
            )
        loop._event_sink = events.append

        await loop.run(Run(run_id="r1", task="任务", cwd=Path(tmp)), "任务", "sys", session=session)

        self.assertEqual(events[-1].status, RunStatus.COMPLETED)     # Run 没被拖下水
        before = make_turns(6)
        # 压缩没发生 → 原有历史一字未动（后面只追加了本轮 task 与回答）
        self.assertEqual(session.history[:len(before)], before)
        self.assertEqual(len(session.history), len(before) + 2)
        done = [e for e in events if isinstance(e, ContextCompressed)]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0].removed_messages, 0)
        self.assertIn("归档目录写不进去", done[0].warning or "")


# ── 3. 配置文件不可读 ────────────────────────────────────────

class TestBrokenConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.paths = StoragePaths(root=Path(self.tmp) / "home")

    def _assert_readable(self, msg: str, path: Path) -> None:
        self.assertIn(str(path), msg)                 # 路径
        self.assertIn("mini-claude config", msg)      # 修复入口
        self.assertIn("已退出", msg)                   # 用了默认值还是已退出

    def test_路径被目录占着(self):
        """说"文件不存在"会把用户引到错方向（他会去创建文件，而那里是目录）。"""
        self.paths.config_file().mkdir(parents=True)
        with self.assertRaises(ConfigError) as ctx:
            load_app_config(paths=self.paths)
        self.assertIn("不是文件", str(ctx.exception))
        self._assert_readable(str(ctx.exception), self.paths.config_file())

    def test_读取失败带原始原因(self):
        self.paths.config_file().parent.mkdir(parents=True, exist_ok=True)
        self.paths.config_file().write_text('model = "m"\n', encoding="utf-8")
        with mock.patch.object(Path, "read_text", side_effect=PermissionError(13, "Permission denied")):
            with self.assertRaises(ConfigError) as ctx:
                load_app_config(paths=self.paths)
        msg = str(ctx.exception)
        self.assertIn("读取失败", msg)
        self.assertIn("Permission denied", msg)
        self._assert_readable(msg, self.paths.config_file())

    def test_语法错误带行号(self):
        self.paths.config_file().parent.mkdir(parents=True, exist_ok=True)
        self.paths.config_file().write_text("model = \n", encoding="utf-8")
        with self.assertRaises(ConfigError) as ctx:
            load_app_config(paths=self.paths)
        self._assert_readable(str(ctx.exception), self.paths.config_file())

    def test_文件缺失(self):
        with self.assertRaises(ConfigError) as ctx:
            load_app_config(paths=self.paths)
        self._assert_readable(str(ctx.exception), self.paths.config_file())

    def test_summary_是一行(self):
        with self.assertRaises(ConfigError) as ctx:
            load_app_config(paths=self.paths)
        e = ctx.exception
        self.assertEqual(e.summary, str(e).splitlines()[0])
        self.assertNotIn("\n", e.summary)

    def test_启动只打印一行加指引(self):
        """启动不该甩几十行模板刷屏：一行说清 + 指向 `mini-claude config`（模板去那儿看）。"""
        from mini_claude.entrypoints import cli
        import sys

        with mock.patch.object(sys, "argv", ["mini-claude", "hi"]), \
             mock.patch.object(cli, "migrate_legacy_root", return_value=[]), \
             mock.patch.object(cli, "migration_hint", return_value=None), \
             mock.patch.object(cli, "load_app_config", side_effect=ConfigError("配置不可用（文件不存在）：X\n模板...")), \
             mock.patch.object(cli, "create_agent") as create_agent, \
             mock.patch.object(cli.Console, "print") as printed:
            with self.assertRaises(SystemExit) as ctx:
                cli.run_cli()

        self.assertEqual(ctx.exception.code, 1)
        create_agent.assert_not_called()
        out = "\n".join(str(c.args[0]) for c in printed.call_args_list)
        self.assertIn("配置不可用（文件不存在）", out)
        self.assertIn("已退出", out)
        self.assertIn("mini-claude config", out)
        self.assertNotIn("模板...", out)              # 模板正文没被甩到启动屏上


if __name__ == "__main__":
    unittest.main()
