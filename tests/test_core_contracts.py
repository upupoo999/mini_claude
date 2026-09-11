"""core 契约测试：协议与实现一致、core 保持零外部依赖。

这里的断言是「结构性」的——防止实现悄悄漂移而不报错。
"""
from __future__ import annotations

import inspect
import ast
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from mini_claude.config.agent import ModelConfig
from mini_claude.config.loader import (
    ConfigError,
    load_model_config,
    model_name_or_default,
    parse_model_config,
)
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


class TestParseModelConfig(unittest.TestCase):
    def test_minimal(self):
        cfg = parse_model_config({"model": {"name": " gpt-4o ", "api_key": "sk-1"}})
        self.assertEqual(cfg.name, "gpt-4o")     # 两端空白会被去掉
        self.assertEqual(cfg.api_key, "sk-1")
        self.assertIsNone(cfg.base_url)
        self.assertEqual(cfg.extra, {})

    def test_extra_from_flat_and_nested(self):
        cfg = parse_model_config({"model": {
            "name": "m", "api_key": "k", "base_url": "https://x/v1",
            "temperature": 0.2,                       # 扁平写法
            "extra": {"top_p": 0.9, "reasoning_effort": "low"},   # 集中写法
        }})
        self.assertEqual(cfg.base_url, "https://x/v1")
        self.assertEqual(cfg.extra, {"top_p": 0.9, "reasoning_effort": "low", "temperature": 0.2})

    def test_file_wins_over_env(self):
        env = {"MINI_CLAUDE_MODEL": "env-model", "OPENAI_API_KEY": "env-key"}
        with mock.patch.dict(os.environ, env):
            cfg = parse_model_config({"model": {"name": "file-model", "api_key": "file-key"}})
        self.assertEqual((cfg.name, cfg.api_key), ("file-model", "file-key"))


class TestConfigErrors(unittest.TestCase):
    def assertError(self, data, fragment):
        with self.assertRaises(ConfigError) as ctx:
            parse_model_config(data)
        self.assertIn(fragment, str(ctx.exception))

    def test_top_level_not_object(self):
        self.assertError([], "顶层")

    def test_missing_model_section(self):
        self.assertError({}, '"model"')

    def test_name_required(self):
        self.assertError({"model": {"api_key": "k"}}, '"name"')
        self.assertError({"model": {"name": "  ", "api_key": "k"}}, '"name"')

    def test_api_key_required(self):
        self.assertError({"model": {"name": "m"}}, '"api_key"')
        self.assertError({"model": {"name": "m", "api_key": ""}}, '"api_key"')

    def test_base_url_type(self):
        self.assertError({"model": {"name": "m", "api_key": "k", "base_url": 123}}, "base_url")

    def test_extra_must_be_object(self):
        self.assertError({"model": {"name": "m", "api_key": "k", "extra": [1]}}, '"extra"')

    def test_reserved_key_rejected(self):
        self.assertError({"model": {"name": "m", "api_key": "k", "stream": False}}, "保留字段")
        self.assertError({"model": {"name": "m", "api_key": "k", "extra": {"model": "x"}}}, "保留字段")

    def test_conflicting_key_rejected(self):
        self.assertError(
            {"model": {"name": "m", "api_key": "k", "temperature": 1, "extra": {"temperature": 2}}},
            "同时写在",
        )

    def test_api_key_not_leaked_in_error(self):
        """报错信息里不能出现 key 的内容。"""
        with self.assertRaises(ConfigError) as ctx:
            parse_model_config({"model": {"name": "m", "api_key": "sk-supersecret",
                                          "extra": {"stream": True}}})
        self.assertNotIn("sk-supersecret", str(ctx.exception))


class TestLoadModelConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mini-claude-config-"))
        self.paths = StoragePaths(root=self.tmp / "home")

    def _write(self, payload) -> Path:
        p = self.paths.config_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_loads_from_injected_root(self):
        self._write({"model": {"name": "m", "api_key": "k", "temperature": 0.1}})
        cfg = load_model_config(paths=self.paths)
        self.assertEqual(cfg.name, "m")
        self.assertEqual(cfg.extra, {"temperature": 0.1})

    def test_missing_file_points_to_config_command(self):
        with self.assertRaises(ConfigError) as ctx:
            load_model_config(paths=self.paths)
        msg = str(ctx.exception)
        self.assertIn("mini-claude config", msg)
        self.assertIn(str(self.paths.config_file()), msg)

    def test_broken_json(self):
        p = self.paths.config_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{ not json", encoding="utf-8")
        with self.assertRaises(ConfigError) as ctx:
            load_model_config(paths=self.paths)
        self.assertIn("JSON", str(ctx.exception))

    def test_model_name_or_default_falls_back(self):
        self.assertEqual(model_name_or_default(paths=self.paths), "mini-claude")
        self._write({"model": {"name": "m", "api_key": "k"}})
        self.assertEqual(model_name_or_default(paths=self.paths), "m")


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
        from mini_claude.entrypoints.cli import build_config

        tmp = Path(tempfile.mkdtemp(prefix="mini-claude-cli-"))
        paths = StoragePaths(root=tmp / ".mini_claude")
        cfg_file = paths.config_file()
        cfg_file.parent.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(
            json.dumps({"model": {"name": "wired-model", "api_key": "k"}}),
            encoding="utf-8",
        )
        args = types.SimpleNamespace(plan=False, yolo=False, accept_edits=False, dont_ask=False)
        with mock.patch.dict(os.environ, {"MINI_CLAUDE_MODEL": "env-model"}):
            config, plan_path = build_config(args, paths=paths)
        self.assertEqual(config.model.name, "wired-model")   # 环境变量不参与
        self.assertIsNone(plan_path)
        self.assertEqual(config.permission_mode, "default")

    def test_build_config_missing_file_raises(self):
        from mini_claude.entrypoints.cli import build_config

        tmp = Path(tempfile.mkdtemp(prefix="mini-claude-cli-"))
        args = types.SimpleNamespace(plan=False, yolo=False, accept_edits=False, dont_ask=False)
        with self.assertRaises(ConfigError):
            build_config(args, paths=StoragePaths(root=tmp / ".mini_claude"))

    def test_run_cli_reports_config_error_without_traceback(self):
        """配置缺失时给一句人话 + 退出码 1，而不是甩 Python 堆栈。"""
        from mini_claude.entrypoints import cli

        with mock.patch.object(cli, "migrate_legacy_root", return_value=[]), \
             mock.patch.object(cli, "load_model_config", side_effect=ConfigError("配置缺失啦")), \
             mock.patch.object(sys, "argv", ["mini-claude", "hi"]), \
             mock.patch.object(cli.Console, "print") as printed:
            with self.assertRaises(SystemExit) as ctx:
                cli.run_cli()
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("配置缺失啦", str(printed.call_args))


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
        self.assertEqual(EVENT_SCHEMA_VERSION, 1)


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
