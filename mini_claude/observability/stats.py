"""stats —— 会话级 token 记账（重启刷新：每次启动一个新 ledger 文件）。

实现走 hooks 扩展点（after_model_call），loop 一行不改：
    StatsHook.after_model_call() → ledger.append(usage)

字段（对齐 API 返回，权威不估算）：
    prompt_tokens / completion_tokens / total_tokens —— 必记
    reasoning_tokens —— completion 里思维链部分（有则记，展示用）
    cached_tokens —— prompt 缓存命中（展示用，不计入实际消耗）
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from mini_claude.config.paths import DEFAULT as DEFAULT_PATHS, StoragePaths
from mini_claude.core.messages import Message
from mini_claude.core.protocols import ModelResponse


class StatsLedger:
    """一个启动的记账文件（append-only JSONL）。"""

    def __init__(
        self,
        path: str | Path | None = None,
        launch_id: str | None = None,
        paths: StoragePaths | None = None,
    ):
        self._launch_id = launch_id or f"s-{int(time.time())}"
        base = (paths or DEFAULT_PATHS).stats_dir()
        self._path = Path(path or (base / f"{self._launch_id}.jsonl"))

    @property
    def path(self) -> Path:
        return self._path

    @property
    def launch_id(self) -> str:
        return self._launch_id

    def append(self, entry: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def load(self) -> list[dict]:
        if not self._path.is_file():
            return []
        return [json.loads(l) for l in self._path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def summary(self) -> dict:
        rows = self.load()
        s = {
            "calls": len(rows),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
        }
        for r in rows:
            s["prompt_tokens"] += r.get("prompt_tokens", 0)
            s["completion_tokens"] += r.get("completion_tokens", 0)
            s["total_tokens"] += r.get("total_tokens", 0)
            s["reasoning_tokens"] += r.get("reasoning_tokens", 0)
            s["cached_tokens"] += r.get("cached_tokens", 0)
        s["models"] = {}
        for r in rows:
            m = r.get("model", "?")
            s["models"][m] = s["models"].get(m, 0) + 1
        return s


class StatsHook:
    """after_model_call → 记账（可观测性通过 hooks 接入的示例）。

    只实现 Hook 协议里的一个控制点：符合结构化协议（不继承任何基类），
    因此 observability 不依赖 runtime。
    """

    def __init__(self, ledger: StatsLedger, model: str = "?") -> None:
        self._ledger = ledger
        self._model = model

    async def after_model_call(
        self, messages: list[Message], response: ModelResponse
    ) -> None:
        u = response.usage
        if u is None:
            return
        self._ledger.append({
            "ts": int(time.time()),
            "model": self._model,
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "total_tokens": u.total_tokens,
            "reasoning_tokens": u.reasoning_tokens,
            "cached_tokens": u.cached_tokens,
        })
