"""metrics —— 汇总评估结果（对齐 aider 报告的 pass_rate_1 口径）。"""
from __future__ import annotations

from .runner import TaskResult


def summarize(results: list[TaskResult]) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    return {
        "total": total,
        "passed": passed,
        "pass_rate_1": round(passed / total * 100, 1) if total else 0.0,
        "avg_seconds": round(sum(r.seconds for r in results) / total, 2) if total else 0.0,
        "total_tokens": sum(r.tokens for r in results),
        "failed": [r.task for r in results if not r.passed],
    }
