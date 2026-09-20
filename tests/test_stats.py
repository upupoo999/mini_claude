"""/stats —— 会话级 token 记账（StatsLedger + StatsHook + REPL 命令）。"""
import tempfile
import unittest
from pathlib import Path

from mini_claude.bootstrap.agent_factory import create_agent
from mini_claude.config.agent import AgentConfig, ModelConfig
from mini_claude.config.run import RunConfig
from mini_claude.core.protocols import ModelResponse, Usage
from mini_claude.entrypoints.commands import handle_repl_command
from mini_claude.models.mock import MockModel
from mini_claude.observability.stats import StatsHook, StatsLedger
from mini_claude.transport.approval import AutoApproveHandler
from mini_claude.transport.presenter import NullPresenter


class TestStatsLedger(unittest.TestCase):
    def test_append_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = StatsLedger(path=Path(tmp) / "s.jsonl", launch_id="s-test")
            ledger.append({"model": "m", "prompt_tokens": 10, "completion_tokens": 5,
                           "total_tokens": 15, "reasoning_tokens": 3, "cached_tokens": 2})
            ledger.append({"model": "m", "prompt_tokens": 20, "completion_tokens": 6,
                           "total_tokens": 26, "reasoning_tokens": 4, "cached_tokens": 0})
            s = ledger.summary()
            self.assertEqual(s["calls"], 2)
            self.assertEqual(s["prompt_tokens"], 30)
            self.assertEqual(s["completion_tokens"], 11)
            self.assertEqual(s["total_tokens"], 41)
            self.assertEqual(s["reasoning_tokens"], 7)
            self.assertEqual(s["cached_tokens"], 2)
            self.assertEqual(s["models"], {"m": 2})

    def test_empty_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = StatsLedger(path=Path(tmp) / "s.jsonl", launch_id="s-empty")
            s = ledger.summary()
            self.assertEqual(s["calls"], 0)
            self.assertEqual(s["total_tokens"], 0)


class TestStatsHook(unittest.IsolatedAsyncioTestCase):
    async def test_hook_records_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = StatsLedger(path=Path(tmp) / "s.jsonl", launch_id="s-hook")
            hook = StatsHook(ledger, model="deepseek-v4-flash")
            resp = ModelResponse(
                content="hi",
                usage=Usage(88, 33, 121, reasoning_tokens=31, cached_tokens=0),
            )
            await hook.after_model_call([], resp)
            s = ledger.summary()
            self.assertEqual(s["calls"], 1)
            self.assertEqual(s["completion_tokens"], 33)
            self.assertEqual(s["reasoning_tokens"], 31)
            self.assertEqual(s["models"], {"deepseek-v4-flash": 1})

    async def test_stats_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = StatsLedger(path=Path(tmp) / "s.jsonl", launch_id="s-cmd")
            ledger.append({"model": "m", "prompt_tokens": 10, "completion_tokens": 5,
                           "total_tokens": 15, "reasoning_tokens": 0, "cached_tokens": 0})
            config = AgentConfig(
                model=ModelConfig(name="mock"), system_prompt="s",
                tools=["run_shell"], permission_mode="default",
            )
            loop = create_agent(
                config=config, run_config=RunConfig(),
                approval=AutoApproveHandler(), presenter=NullPresenter(),
                model=MockModel(["done"]),
            )
            loop.stats_ledger = ledger
            self.assertTrue(await handle_repl_command(loop, None, "/stats"))


if __name__ == "__main__":
    unittest.main()
