"""W4-T7：config.toml 读取与校验。

三类行为要分开锁住：
1. 结构性问题（缺 model / provider 段 / api_key）→ 报错且不静默降级；
2. 可选项的毛病（未知键、越界、类型错）→ 一行告警 + 默认值，不崩在启动路径；
3. provider 段的请求参数 → **原样透传**（不同 provider 参数不同，程序不解释）。
"""
import tempfile
import tomllib
import unittest
from pathlib import Path

from mini_claude.config.agent import DEFAULT_MODEL_TIMEOUT_S
from mini_claude.config.loader import (
    ConfigError,
    load_app_config,
    migration_hint,
    render_config_template,
)
from mini_claude.config.paths import StoragePaths
from mini_claude.config.run import RunConfig
from mini_claude.config.specs import (
    AgentSpec,
    ContextSpec,
    RetrySpec,
    parse_app_config,
)

WARN_LOGGER = "mini_claude.config.specs"


def toml(**sections) -> dict:
    """用 tomllib 解析一段拼出来的 TOML，避免测试里手写 dict 与真实路径脱节。"""
    lines: list[str] = []
    for key, value in sections.items():
        if isinstance(value, dict):
            continue
        lines.append(f"{key} = {value!r}")
    for name, body in sections.items():
        if not isinstance(body, dict):
            continue
        lines.append(f"[{name}]")
        for k, v in body.items():
            if isinstance(v, dict):
                continue
            lines.append(f"{k} = {v!r}")
        for k, v in body.items():
            if not isinstance(v, dict):
                continue
            lines.append(f"[{name}.{k}]")
            for kk, vv in v.items():
                lines.append(f"{kk} = {vv!r}")
    return tomllib.loads("\n".join(lines))


def minimal(**overrides) -> dict:
    """最小合法配置（provider 段可整体替换）。"""
    provider = {"api_key": "sk-test"}
    provider.update(overrides.pop("provider", {}))
    data = {"model": "m", "model_provider": "p", "model_providers": {"p": provider}}
    data.update(overrides)
    return data


class TestParseAppConfig(unittest.TestCase):
    def test_最小配置(self):
        app = parse_app_config(minimal())
        self.assertEqual(app.model.name, "m")
        self.assertEqual(app.model.api_key, "sk-test")
        self.assertIsNone(app.model.base_url)
        self.assertEqual(app.model.extra, {})
        self.assertEqual(app.agent, AgentSpec())
        self.assertEqual(app.context, ContextSpec())

    def test_未识别参数原样透传(self):
        app = parse_app_config(minimal(provider={
            "api_key": "sk-1", "base_url": "https://x/v1",
            "temperature": 0.2, "max_tokens": 8192, "reasoning_effort": "low",
        }))
        self.assertEqual(app.model.base_url, "https://x/v1")
        self.assertEqual(
            app.model.extra,
            {"temperature": 0.2, "max_tokens": 8192, "reasoning_effort": "low"},
        )

    def test_provider_name_不进请求参数(self):
        """provider 段的 name 是显示名，不能当请求参数发出去。"""
        app = parse_app_config(minimal(provider={"api_key": "sk-1", "name": "MicuAPI"}))
        self.assertNotIn("name", app.model.extra)

    def test_多余空白被去除(self):
        app = parse_app_config(minimal(model="  gpt-4o  ", provider={"api_key": " sk-1 "}))
        self.assertEqual(app.model.name, "gpt-4o")
        self.assertEqual(app.model.api_key, "sk-1")

    def test_agent_段(self):
        app = parse_app_config(minimal(agent={
            "permission_mode": "plan", "max_turns": 7, "timeout_s": 60,
            "tools": ["read_file"], "system_prompt": "你是一个学术助手",
        }))
        self.assertEqual(app.agent.permission_mode, "plan")
        self.assertEqual(app.agent.max_turns, 7)
        self.assertEqual(app.agent.timeout_s, 60.0)
        self.assertEqual(app.agent.tools, ["read_file"])
        self.assertEqual(app.agent.system_prompt, "你是一个学术助手")

    def test_timeout_zero_表示不限(self):
        app = parse_app_config(minimal(agent={"timeout_s": 0}))
        self.assertIsNone(app.agent.timeout_s)

    def test_provider_timeout_s(self):
        """provider 的 HTTP 超时可配；`0` = 不接管（回落到 SDK 默认）。"""
        self.assertEqual(parse_app_config(minimal()).model.timeout_s,
                         DEFAULT_MODEL_TIMEOUT_S)
        self.assertEqual(parse_app_config(minimal(provider={"timeout_s": 30})).model.timeout_s,
                         30.0)
        self.assertIsNone(parse_app_config(minimal(provider={"timeout_s": 0})).model.timeout_s)

    def test_provider_timeout_s_不进请求参数(self):
        """它是适配器的客户端参数，不能被当成 chat completions 的透传参数发出去。"""
        app = parse_app_config(minimal(provider={"timeout_s": 30}))
        self.assertNotIn("timeout_s", app.model.extra)

    def test_context_段(self):
        app = parse_app_config(minimal(context={"window": 32768, "threshold": 0.5,
                                                "cooldown": 0}))
        self.assertEqual(app.context.window, 32768)
        self.assertEqual(app.context.threshold, 0.5)
        self.assertEqual(app.context.cooldown, 0)
        self.assertEqual(app.context.keep_recent, ContextSpec().keep_recent)

    def test_context_默认值与_RunConfig_一致(self):
        """防漂移：两处默认值必须一致，否则"配置文件缺省"会与程序默认不同。"""
        spec, run = ContextSpec(), RunConfig()
        mapping = {
            "window": "max_context_window",
            "threshold": "compress_threshold",
            "force_threshold": "compress_force_threshold",
            "warn_ratio": "compress_warn_ratio",
            "turns": "compress_turns",
            "force_turns": "compress_force_turns",
            "keep_recent": "keep_recent_turns",
            "keep_recent_manual": "keep_recent_manual",
            "keep_recent_force": "keep_recent_force",
            "keep_recent_tool_results": "keep_recent_tool_results",
            "keep_recent_tool_rounds": "keep_recent_tool_rounds",
            "cooldown": "compress_cooldown",
        }
        for spec_field, run_field in mapping.items():
            self.assertEqual(
                getattr(spec, spec_field), getattr(run, run_field), spec_field
            )

    def test_agent_默认值与_RunConfig_一致(self):
        self.assertEqual(AgentSpec().max_turns, RunConfig().max_turns)
        self.assertEqual(AgentSpec().timeout_s, RunConfig().timeout_s)

    def test_retry_段(self):
        app = parse_app_config(minimal(retry={"attempts": 5, "max_elapsed_s": 12.5}))
        self.assertEqual(app.retry.attempts, 5)
        self.assertEqual(app.retry.max_elapsed_s, 12.5)

    def test_没有_retry_段用默认(self):
        """现有配置文件（没有 [retry]）必须原样可用。"""
        self.assertEqual(parse_app_config(minimal()).retry, RetrySpec())

    def test_retry_默认值与_RunConfig_一致(self):
        """防漂移：配置默认值与 RunConfig 默认值必须一致。"""
        spec, run = RetrySpec(), RunConfig()
        self.assertEqual(spec.attempts, run.retry_attempts)
        self.assertEqual(spec.max_elapsed_s, run.retry_max_elapsed_s)


class TestModelNameOrDefault(unittest.TestCase):
    """展示场景（eval 报告标签）不该因配置缺失而中断。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mini-claude-name-"))
        self.paths = StoragePaths(root=self.tmp / "home")

    def test_配置缺失时回退(self):
        from mini_claude.config.loader import model_name_or_default

        self.assertEqual(model_name_or_default(paths=self.paths), "mini-claude")

    def test_读到模型名(self):
        from mini_claude.config.loader import model_name_or_default

        p = self.paths.config_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('model = "m1"\nmodel_provider = "p"\n'
                     '[model_providers.p]\napi_key = "k"\n', encoding="utf-8")
        self.assertEqual(model_name_or_default(paths=self.paths), "m1")


class TestStructuralErrors(unittest.TestCase):
    def assertError(self, data, fragment):
        with self.assertRaises(ConfigError) as ctx:
            parse_app_config(data, source="/tmp/config.toml")
        self.assertIn(fragment, str(ctx.exception))

    def test_顶层不是表(self):
        self.assertError(["x"], "顶层")

    def test_缺_model(self):
        self.assertError({"model_provider": "p", "model_providers": {"p": {"api_key": "k"}}},
                         '"model"')

    def test_缺_model_provider(self):
        self.assertError({"model": "m"}, '"model_provider"')

    def test_缺_model_providers_段(self):
        self.assertError({"model": "m", "model_provider": "p"}, "model_providers")

    def test_provider_不存在(self):
        self.assertError(minimal(model_provider="nope"), "[model_providers.nope]")
        # 报错要给出已定义的 provider，方便对照
        with self.assertRaises(ConfigError) as ctx:
            parse_app_config(minimal(model_provider="nope"))
        self.assertIn("p", str(ctx.exception))

    def test_api_key_必填(self):
        self.assertError(minimal(provider={"api_key": ""}), "api_key")
        self.assertError({"model": "m", "model_provider": "p",
                          "model_providers": {"p": {}}}, "api_key")

    def test_base_url_类型错(self):
        self.assertError(minimal(provider={"api_key": "k", "base_url": 123}), "base_url")

    def test_保留键被拒(self):
        for key, value in (("messages", "[]"), ("tools", "[]"), ("stream", "true"),
                           ("model", "'x'"), ("extra", "{}")):
            self.assertError(minimal(provider={"api_key": "k", key: value}), "保留字段")

    def test_api_key_不进报错文本(self):
        with self.assertRaises(ConfigError) as ctx:
            parse_app_config(minimal(provider={"api_key": "sk-supersecret", "stream": True}))
        self.assertNotIn("sk-supersecret", str(ctx.exception))


class TestLenientValues(unittest.TestCase):
    """可选项写错：一行告警 + 默认值，不报错。"""

    def test_未知顶层键告警(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING") as logs:
            parse_app_config(minimal(nope=1))
        self.assertIn("nope", "\n".join(logs.output))

    def test_agent_未知键告警并忽略(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING") as logs:
            app = parse_app_config(minimal(agent={"nope": 1}))
        self.assertIn("nope", "\n".join(logs.output))
        self.assertEqual(app.agent, AgentSpec())

    def test_窗口非法用默认(self):
        from mini_claude.config.loader import ConfigError  # noqa: F401  (确保不抛)
        with self.assertLogs(WARN_LOGGER, level="WARNING"):
            app = parse_app_config(minimal(context={"window": -1}))
        self.assertEqual(app.context.window, ContextSpec().window)

    def test_阈值越界用默认(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING"):
            app = parse_app_config(minimal(context={"threshold": 1.5, "warn_ratio": 0}))
        self.assertEqual(app.context.threshold, ContextSpec().threshold)
        self.assertEqual(app.context.warn_ratio, ContextSpec().warn_ratio)

    def test_保留轮数为零用默认(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING"):
            app = parse_app_config(minimal(context={"keep_recent": 0}))
        self.assertEqual(app.context.keep_recent, ContextSpec().keep_recent)

    def test_非法权限模式用默认(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING"):
            app = parse_app_config(minimal(agent={"permission_mode": "wat"}))
        self.assertEqual(app.agent.permission_mode, "default")

    def test_tools_类型错用默认(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING"):
            app = parse_app_config(minimal(agent={"tools": "read_file"}))
        self.assertEqual(app.agent.tools, [])

    def test_段类型错用默认(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING"):
            app = parse_app_config(minimal(agent="nope"))
        self.assertEqual(app.agent, AgentSpec())

    def test_retry_段类型错用默认(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING"):
            app = parse_app_config(minimal(retry="nope"))
        self.assertEqual(app.retry, RetrySpec())

    def test_retry_未知键告警并忽略(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING") as logs:
            app = parse_app_config(minimal(retry={"nope": 1}))
        self.assertIn("nope", "\n".join(logs.output))
        self.assertEqual(app.retry, RetrySpec())

    def test_retry_非法值用默认(self):
        with self.assertLogs(WARN_LOGGER, level="WARNING"):
            app = parse_app_config(minimal(retry={"attempts": -1, "max_elapsed_s": "x"}))
        self.assertEqual(app.retry, RetrySpec())

    def test_retry_零是合法值(self):
        """0 = 关掉重试 / 不等待 —— 这是回滚开关，不是配置错误。"""
        app = parse_app_config(minimal(retry={"attempts": 0, "max_elapsed_s": 0}))
        self.assertEqual((app.retry.attempts, app.retry.max_elapsed_s), (0, 0.0))


class TestLoadFromDisk(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mini-claude-toml-"))
        self.paths = StoragePaths(root=self.tmp / "home")

    def _write(self, text: str) -> Path:
        p = self.paths.config_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def test_从注入的根目录读取(self):
        self._write(
            'model = "glm-5.3-flash"\n'
            'model_provider = "micuapi"\n'
            "\n"
            "[model_providers.micuapi]\n"
            'base_url = "https://www.micuapi.ai/v1"\n'
            'api_key = "sk-1"\n'
            "temperature = 0.2\n"
            "\n"
            "[context]\n"
            "window = 131072\n"
        )
        app = load_app_config(paths=self.paths)
        self.assertEqual(app.model.name, "glm-5.3-flash")
        self.assertEqual(app.model.base_url, "https://www.micuapi.ai/v1")
        self.assertEqual(app.model.extra, {"temperature": 0.2})
        self.assertEqual(app.context.window, 131072)

    def test_文件缺失给出路径与模板(self):
        with self.assertRaises(ConfigError) as ctx:
            load_app_config(paths=self.paths)
        msg = str(ctx.exception)
        self.assertIn(str(self.paths.config_file()), msg)
        self.assertIn("mini-claude config", msg)
        self.assertIn("[model_providers.", msg)     # 模板内容

    def test_只有旧_config_json_时给迁移指引(self):
        legacy = self.paths.legacy_config_file()
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_text('{"model": {"name": "old"}}', encoding="utf-8")

        with self.assertRaises(ConfigError) as ctx:
            load_app_config(paths=self.paths)
        msg = str(ctx.exception)
        self.assertIn("config.json", msg)
        self.assertIn("TOML", msg)
        self.assertIn(str(legacy), msg)

        hint = migration_hint(self.paths)
        self.assertIsNotNone(hint)
        self.assertIn(str(self.paths.config_file()), hint)

    def test_没有旧文件则无迁移提示(self):
        self.assertIsNone(migration_hint(self.paths))

    def test_语法错误报出行号(self):
        self._write('model = "m"\nmodel_provider = \n')
        with self.assertRaises(ConfigError) as ctx:
            load_app_config(paths=self.paths)
        msg = str(ctx.exception)
        self.assertIn("TOML", msg)
        self.assertIn("line", msg.lower())

    def test_模板是合法_TOML(self):
        data = tomllib.loads(render_config_template())
        self.assertEqual(data["model"], "gpt-4o")
        self.assertIn("openai", data["model_providers"])
        self.assertIn("agent", data)
        self.assertIn("context", data)
        self.assertIn("retry", data)

    def test_模板经解析得到默认值(self):
        """模板里写出来的值应与默认值一致（防止模板和代码各说各话）。"""
        app = parse_app_config(tomllib.loads(render_config_template()))
        # 模板的 api_key 是占位符，只为解析通过
        self.assertEqual(app.model.name, "gpt-4o")
        self.assertEqual((app.context.window, app.context.threshold),
                         (ContextSpec().window, ContextSpec().threshold))
        self.assertEqual(app.agent.max_turns, RunConfig().max_turns)
        self.assertEqual(app.retry, RetrySpec())


class TestCliWiring(unittest.IsolatedAsyncioTestCase):
    """W4-T8：[agent] / [context] 真正生效，且 CLI 参数优先于配置文件。"""

    def _app(self, **overrides):
        return parse_app_config(minimal(**overrides))

    def _args(self, **kw):
        from argparse import Namespace
        base = dict(plan=False, yolo=False, accept_edits=False, dont_ask=False,
                    max_turns=None, timeout=None)
        base.update(kw)
        return Namespace(**base)

    def test_context_段进入_RunConfig(self):
        from mini_claude.entrypoints.cli import run_config_from_specs

        cfg = run_config_from_specs(self._app(context={"window": 32768, "threshold": 0.5,
                                                       "keep_recent": 4, "cooldown": 1}))
        self.assertEqual(cfg.max_context_window, 32768)
        self.assertEqual(cfg.compress_threshold, 0.5)
        self.assertEqual(cfg.keep_recent_turns, 4)
        self.assertEqual(cfg.compress_cooldown, 1)

    def test_agent_段进入_RunConfig(self):
        from mini_claude.entrypoints.cli import run_config_from_specs

        cfg = run_config_from_specs(self._app(agent={"max_turns": 7, "timeout_s": 42}))
        self.assertEqual((cfg.max_turns, cfg.timeout_s), (7, 42.0))

    def test_retry_段进入_RunConfig(self):
        from mini_claude.entrypoints.cli import run_config_from_specs

        cfg = run_config_from_specs(self._app(retry={"attempts": 3, "max_elapsed_s": 9}))
        self.assertEqual((cfg.retry_attempts, cfg.retry_max_elapsed_s), (3, 9.0))

    def test_cli_覆盖配置(self):
        from mini_claude.entrypoints.cli import resolve_run_config

        cfg = resolve_run_config(self._args(max_turns=9, timeout=5),
                                 self._app(agent={"max_turns": 7, "timeout_s": 42}))
        self.assertEqual((cfg.max_turns, cfg.timeout_s), (9, 5.0))

    def test_配置_用于_REPL_时不含_CLI_开关(self):
        """启动 REPL 时顺手带的 --max-turns 不该约束整个会话。"""
        from mini_claude.entrypoints.cli import run_config_from_specs

        cfg = run_config_from_specs(self._app(agent={"max_turns": 7}))
        self.assertEqual(cfg.max_turns, 7)

    def test_agent_段进入_AgentConfig(self):
        from mini_claude.entrypoints.cli import build_config

        config, _ = build_config(
            self._args(),
            self._app(agent={"tools": ["read_file"], "system_prompt": "学术助手",
                             "permission_mode": "plan"}),
        )
        self.assertEqual(config.tools, ["read_file"])
        self.assertEqual(config.system_prompt, "学术助手")
        self.assertEqual(config.permission_mode, "plan")

    def test_规划引导跟着启用清单走(self):
        """提示词里提 todo_write 而清单里没有它 → 模型会去调一个不存在的工具。"""
        from mini_claude.entrypoints.cli import build_config

        off, _ = build_config(self._args(), self._app(agent={"tools": ["read_file"]}))
        self.assertNotIn("todo_write", off.system_prompt)

        on, _ = build_config(self._args(), self._app())
        self.assertIn("# Planning with Todos", on.system_prompt)
        self.assertIn("todo_write", on.system_prompt)

    def test_自定义提示词不被拼接(self):
        """用户接管 system_prompt 时我们不加料 —— 他们自己说的算。"""
        from mini_claude.entrypoints.cli import build_config

        config, _ = build_config(self._args(), self._app(agent={"system_prompt": "学术助手"}))
        self.assertEqual(config.system_prompt, "学术助手")

    def test_cli_开关覆盖配置的权限模式(self):
        from mini_claude.entrypoints.cli import build_config

        config, _ = build_config(self._args(yolo=True),
                                 self._app(agent={"permission_mode": "plan"}))
        self.assertEqual(config.permission_mode, "bypassPermissions")

    def test_tools_缺省用全量内置工具(self):
        from mini_claude.entrypoints.cli import DEFAULT_TOOLS, build_config

        config, _ = build_config(self._args(), self._app())
        self.assertEqual(config.tools, list(DEFAULT_TOOLS))

    async def test_repl_每轮用配置里的_RunConfig(self):
        """REPL 每轮必须用启动时解析的 [agent]/[context]，而不是 RunConfig() 默认。"""
        from unittest import mock

        from mini_claude.config.run import RunConfig
        from mini_claude.entrypoints import repl
        from mini_claude.session.manager import SessionManager

        seen: list = []

        class FakeLoop:
            model_name = "mock"
            permission_mode = "default"
            _policy = None
            stats_ledger = None
            session = SessionManager("")

            async def run(self, run, task, prompt, session=None, run_config=None):
                seen.append(run_config)

        cfg = RunConfig(max_context_window=32768, compress_threshold=0.5)
        answers = iter(["做点事", "exit"])

        def fake_input(*_a, **_k):
            value = next(answers)
            if value == "exit":
                raise EOFError
            return value

        # 必须 pin `_stdin_is_tty`：真终端里 EOF（Ctrl+D）不是「退出」而是「不退出、继续提示」
        # （见 repl.run_repl 的 EOFError 分支），于是本用例会多要一次输入 →
        # next(answers) 抛 StopIteration → 在协程里变成 RuntimeError。
        # 不 pin 的话，测试结果取决于跑测试时 stdin 是不是 TTY（管道/CI 绿、真终端红）。
        with mock.patch.object(repl, "_HAS_PT", False), \
             mock.patch.object(repl, "_stdin_is_tty", return_value=False), \
             mock.patch("mini_claude.entrypoints.ui.render_logo"), \
             mock.patch.object(repl, "save_session"), \
             mock.patch.object(repl, "load_session_data", return_value=None), \
             mock.patch.object(repl._console, "print"), \
             mock.patch("builtins.input", side_effect=fake_input):
            await repl.run_repl(FakeLoop(), "sys", run_config=cfg)

        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], cfg)
        self.assertEqual(seen[0].max_context_window, 32768)

    def test_plan_模式仍拼系统提示(self):
        from mini_claude.entrypoints.cli import build_config

        config, plan_path = build_config(self._args(plan=True), self._app())
        self.assertIsNotNone(plan_path)
        self.assertNotEqual(config.system_prompt, "")


if __name__ == "__main__":
    unittest.main()
