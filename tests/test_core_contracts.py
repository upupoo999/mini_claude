"""core 契约测试：协议与实现一致、core 保持零外部依赖。

这里的断言是「结构性」的——防止实现悄悄漂移而不报错。
"""
from __future__ import annotations

import inspect
import ast
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from mini_claude.config.agent import ModelConfig
from mini_claude.config.loader import ConfigError
from mini_claude.config.paths import StoragePaths
from mini_claude.core import protocols
from mini_claude.core.events import EVENT_SCHEMA_VERSION
from mini_claude.runtime.state import MAX_DENIALS, RunState


class TestModelConfigIsEnvFree(unittest.TestCase):
    """ModelConfig 是纯数据：不再从环境变量取默认值（配置只来自配置文件）。"""

    ENV = {
        "MINI_CLAUDE_MODEL": "env-model",
        "OPENAI_API_KEY": "env-key",
        "OPENAI_BASE_URL": "https://env.example/v1",
    }

    def test_no_env_defaults(self):
        with mock.patch.dict(os.environ, self.ENV):
            cfg = ModelConfig(name="mock")
        self.assertIsNone(cfg.api_key)
        self.assertIsNone(cfg.base_url)
        self.assertEqual(cfg.extra, {})
        self.assertEqual(cfg.name, "mock")


class TestCoreZeroDependency(unittest.TestCase):
    """架构规则：core 与 config 只依赖标准库（以及自身包内）。"""

    PACKAGES = ("core", "config")

    def test_no_third_party_imports(self):
        import mini_claude

        root = Path(mini_claude.__file__).parent
        allowed = set(sys.stdlib_module_names) | {"mini_claude"}
        offenders: list[str] = []
        for pkg in self.PACKAGES:
            for py in sorted((root / pkg).rglob("*.py")):
                tree = ast.parse(py.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    names: list[str] = []
                    if isinstance(node, ast.Import):
                        names = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and not node.level:
                        names = [node.module or ""]
                    for name in names:
                        if name.split(".")[0] not in allowed:
                            offenders.append(f"{py.relative_to(root)}: {name}")
        self.assertEqual(offenders, [], f"core/config 出现第三方依赖：{offenders}")


class TestCliConfigWiring(unittest.TestCase):
    """入口接线：build_config 从配置文件（而非环境变量）拿模型。"""

    def test_build_config_reads_injected_config(self):
        from mini_claude.config.loader import load_app_config
        from mini_claude.entrypoints.cli import build_config

        tmp = Path(tempfile.mkdtemp(prefix="mini-claude-cli-"))
        paths = StoragePaths(root=tmp / ".mini_claude")
        cfg_file = paths.config_file()
        cfg_file.parent.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(
            'model = "wired-model"\n'
            'model_provider = "p"\n'
            "[model_providers.p]\n"
            'api_key = "k"\n',
            encoding="utf-8",
        )
        args = types.SimpleNamespace(plan=False, yolo=False, accept_edits=False, dont_ask=False)
        with mock.patch.dict(os.environ, {"MINI_CLAUDE_MODEL": "env-model"}):
            config, plan_path = build_config(args, load_app_config(paths=paths))
        self.assertEqual(config.model.name, "wired-model")   # 环境变量不参与
        self.assertIsNone(plan_path)
        self.assertEqual(config.permission_mode, "default")

    def test_load_app_config_missing_file_raises(self):
        from mini_claude.config.loader import load_app_config

        tmp = Path(tempfile.mkdtemp(prefix="mini-claude-cli-"))
        paths = StoragePaths(root=tmp / ".mini_claude")
        with self.assertRaises(ConfigError):
            load_app_config(paths=paths)

    def test_run_cli_reports_config_error_without_traceback(self):
        """配置缺失时给一句人话 + 退出码 1，而不是甩 Python 堆栈。"""
        from mini_claude.entrypoints import cli

        with mock.patch.object(cli, "migrate_legacy_root", return_value=[]), \
             mock.patch.object(cli, "load_app_config", side_effect=ConfigError("配置缺失啦")), \
             mock.patch.object(sys, "argv", ["mini-claude", "hi"]), \
             mock.patch.object(cli.Console, "print") as printed:
            with self.assertRaises(SystemExit) as ctx:
                cli.run_cli()
        self.assertEqual(ctx.exception.code, 1)
        # 两行：一行说清哪里不对 + 一行说清"已退出、去哪看模板"（W6-T12）
        out = "\n".join(str(c.args[0]) for c in printed.call_args_list)
        self.assertIn("配置缺失啦", out)


class TestCliConfigSubcommand(unittest.TestCase):
    """`mini-claude config [--edit]`（W4-T9 / 结清 B12）。

    之前 HELP 与报错都宣传这个命令，但它会把 "config" 当成一次性 prompt 发给模型。
    """

    def _cli(self, argv, **patches):
        from mini_claude.entrypoints import cli

        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(cli.Console, "print"), \
             mock.patch.object(cli, "create_agent") as create_agent:
            for name, value in patches.items():
                patcher = mock.patch.object(cli, name, **value)
                patcher.start()
                self.addCleanup(patcher.stop)
            with self.assertRaises(SystemExit) as ctx:
                cli.run_cli()
        return ctx.exception.code, create_agent

    def test_config_不走一次性任务(self):
        code, create_agent = self._cli(
            ["mini-claude", "config"], run_config_command={"return_value": 0}
        )
        self.assertEqual(code, 0)
        create_agent.assert_not_called()      # 没有启动 agent

    def test_config_多余参数报用法(self):
        code, _ = self._cli(["mini-claude", "config", "extra"])
        self.assertEqual(code, 2)

    def test_edit_不带_config_报用法(self):
        code, _ = self._cli(["mini-claude", "--edit", "hi"])
        self.assertEqual(code, 2)

    def test_trace_仍然优先于_config_判断(self):
        """`--trace` 是只读渲染，不该被 config 分支抢走。"""
        from mini_claude.entrypoints import cli

        with mock.patch.object(sys, "argv", ["mini-claude", "--trace", "abc"]), \
             mock.patch.object(cli.Console, "print"), \
             mock.patch.object(cli, "JsonlRecorder") as recorder:
            recorder.return_value.path_for.return_value = Path("/nonexistent-run.jsonl")
            with self.assertRaises(SystemExit) as ctx:
                cli.run_cli()
        self.assertEqual(ctx.exception.code, 1)


class TestConfigCommandBehavior(unittest.TestCase):
    """`run_config_command` 的三种分支（路径 / 创建 / 编辑器）。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mini-claude-confcmd-"))
        self.paths = StoragePaths(root=self.tmp / "home")
        self.out = mock.Mock()

    def _run(self, **kw):
        from mini_claude.entrypoints.cli import run_config_command
        return run_config_command(paths=self.paths, console=self.out, **kw)

    def _printed(self) -> str:
        return "\n".join(str(c[0][0]) for c in self.out.print.call_args_list)

    def test_打印路径(self):
        self.assertEqual(self._run(), 0)
        self.assertIn(str(self.paths.config_file()), self._printed())

    def test_文件缺失时连模板一起打印(self):
        self.assertEqual(self._run(), 0)
        printed = self._printed()
        self.assertIn("[model_providers.", printed)
        self.assertFalse(self.paths.config_file().is_file(), "不带 --edit 不创建文件")

    def test_已存在则不打模板(self):
        p = self.paths.config_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('model = "m"\n', encoding="utf-8")
        self.assertEqual(self._run(), 0)
        self.assertNotIn("[model_providers.", self._printed())

    def test_edit_创建模板并打开编辑器(self):
        with mock.patch("subprocess.call", return_value=0) as call:
            self.assertEqual(self._run(edit=True, editor="nano"), 0)
        path = self.paths.config_file()
        self.assertTrue(path.is_file())
        import stat
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(call.call_args[0][0], ["nano", str(path)])

    def test_edit_不覆盖已有配置(self):
        p = self.paths.config_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('model = "keepme"\n', encoding="utf-8")
        with mock.patch("subprocess.call", return_value=0):
            self.assertEqual(self._run(edit=True, editor="nano"), 0)
        self.assertEqual(p.read_text(encoding="utf-8"), 'model = "keepme"\n')

    def test_无_EDITOR_时打印路径且退出码为0(self):
        with mock.patch("subprocess.call") as call:
            code = self._run(edit=True, editor="")
        self.assertEqual(code, 0)               # 不是错误
        self.assertIn("$EDITOR", self._printed())
        self.assertIn(str(self.paths.config_file()), self._printed())
        call.assert_not_called()

    def test_编辑器启动失败也不报错退出(self):
        with mock.patch("subprocess.call", side_effect=OSError("not found")):
            code = self._run(edit=True, editor="nope")
        self.assertEqual(code, 0)
        self.assertIn("无法启动编辑器", self._printed())

    def test_编辑器命令带参数(self):
        with mock.patch("subprocess.call", return_value=0) as call:
            self.assertEqual(self._run(edit=True, editor="code --wait"), 0)
        self.assertEqual(
            call.call_args[0][0],
            ["code", "--wait", str(self.paths.config_file())],
        )


class TestCliRunAborted(unittest.TestCase):
    """一次性模式下保护性中止（预算/超时）不是崩溃：不要甩 "Error:"，退出码 1。"""

    def test_run_aborted_exits_quietly(self):
        from mini_claude.config.agent import AgentConfig, ModelConfig
        from mini_claude.entrypoints import cli
        from mini_claude.runtime.loop import RunAborted

        class FakeLoop:
            mcp_manager = None

            async def run(self, *a, **k):
                raise RunAborted("turn limit reached (2/2)")

        config = AgentConfig(model=ModelConfig(name="mock", api_key="k"),
                             system_prompt="s", tools=[])
        with mock.patch.object(cli, "migrate_legacy_root", return_value=[]), \
             mock.patch.object(cli, "build_config", return_value=(config, None)), \
             mock.patch.object(cli, "create_agent", return_value=FakeLoop()), \
             mock.patch.object(sys, "argv", ["mini-claude", "hi"]), \
             mock.patch.object(cli.Console, "print") as printed:
            with self.assertRaises(SystemExit) as ctx:
                cli.run_cli()

        self.assertEqual(ctx.exception.code, 1)
        text = " ".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertNotIn("Error:", text)


class TestCliTraceArg(unittest.TestCase):
    """`--trace` 必须能单独使用（不带 id = 列出最近轨迹），别被 argparse 拦下。"""

    def _parse(self, argv):
        from mini_claude.entrypoints import cli

        with mock.patch.object(sys, "argv", ["mini-claude", *argv]):
            return cli.parse_args()

    def test_absent_trace_is_none(self):
        """没给 --trace → 普通运行。"""
        self.assertIsNone(self._parse([]).trace)

    def test_bare_trace_is_empty_string(self):
        """`--trace` 单独出现 → ""，即 cli.run_cli 里「列出最近轨迹」的分支。"""
        self.assertEqual(self._parse(["--trace"]).trace, "")

    def test_trace_with_run_id(self):
        self.assertEqual(self._parse(["--trace", "abc123"]).trace, "abc123")

    def test_bare_trace_before_flag(self):
        """`--trace --record`：--record 是选项，不该被当成 trace 的值。"""
        args = self._parse(["--trace", "--record"])
        self.assertEqual(args.trace, "")
        self.assertTrue(args.record)


class TestEventSchemaVersion(unittest.TestCase):
    """轨迹格式版本：存在、是正整数、语义上可比较（读方据此判断能否解析）。"""

    def test_version_is_positive_int(self):
        self.assertIsInstance(EVENT_SCHEMA_VERSION, int)
        self.assertGreaterEqual(EVENT_SCHEMA_VERSION, 1)

    def test_current_version(self):
        # 改动事件字段格式时，这个断言会先失败 → 提醒同步递增版本号并更新文档
        # 2 = 新增 TodosUpdated（W6-T5）；版本头落盘与兼容读在 W6-T11
        self.assertEqual(EVENT_SCHEMA_VERSION, 2)


class TestDenialTrackerProtocol(unittest.TestCase):
    """DenialTracker 协议必须与 RunState 的实际方法一一对应。"""

    def _protocol_methods(self) -> set[str]:
        return {
            name
            for name, _ in inspect.getmembers(protocols.DenialTracker, inspect.isfunction)
            if not name.startswith("_")
        }

    def test_protocol_method_names(self):
        self.assertEqual(
            self._protocol_methods(),
            {"record_denial", "denial_reached_limit"},
        )

    def test_run_state_implements_protocol(self):
        missing = [m for m in self._protocol_methods() if not callable(getattr(RunState, m, None))]
        self.assertEqual(missing, [], f"RunState 未实现协议方法：{missing}")

    def test_signatures_match(self):
        for name in self._protocol_methods():
            proto = inspect.signature(getattr(protocols.DenialTracker, name))
            impl = inspect.signature(getattr(RunState, name))
            self.assertEqual(
                list(proto.parameters), list(impl.parameters),
                f"{name} 参数名不一致（协议 vs 实现）",
            )


class TestDenialSemantics(unittest.TestCase):
    """语义：同一调用累计计数，参数不同互不影响，达到上限才判死循环。"""

    def setUp(self):
        from mini_claude.core.run import Run

        self.state = RunState(Run(run_id="r1", task="t", cwd="/tmp"))

    def test_counts_per_call_key(self):
        args = {"file_path": "a.py"}
        self.assertEqual(self.state.record_denial("read_file", args), 1)
        self.assertEqual(self.state.record_denial("read_file", args), 2)
        self.assertEqual(self.state.record_denial("read_file", {"file_path": "b.py"}), 1)

    def test_limit_boundary(self):
        args = {"cmd": "rm -rf /"}
        for _ in range(MAX_DENIALS - 1):
            self.state.record_denial("run_shell", args)
        self.assertFalse(self.state.denial_reached_limit("run_shell", args))
        self.state.record_denial("run_shell", args)
        self.assertTrue(self.state.denial_reached_limit("run_shell", args))

    def test_unknown_call_not_limited(self):
        self.assertFalse(self.state.denial_reached_limit("read_file", {"file_path": "x"}))


if __name__ == "__main__":
    unittest.main()
