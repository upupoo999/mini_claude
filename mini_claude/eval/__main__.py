"""python -m mini_claude.eval —— 跑 Aider Polyglot 基准。

用法：
    python -m mini_claude.eval --exercises-dir <polyglot-benchmark> \
        --lang python --sample 20 --out /results

模型：读 ~/.mini_claude/config.toml（见 `mini-claude config`）
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from mini_claude.eval.runner import run_task
from mini_claude.eval.scenarios import discover_tasks, select_tasks
from mini_claude.eval.metrics import summarize
from mini_claude.config.loader import model_name_or_default


def main() -> None:
    parser = argparse.ArgumentParser(prog="mini-claude-eval", description="Aider Polyglot benchmark")
    parser.add_argument("--exercises-dir", required=True, help="polyglot-benchmark 根目录")
    parser.add_argument("--lang", default="python", help="语言（默认 python）")
    parser.add_argument("--sample", type=int, default=0, help="采样任务数（0=全部）")
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="只跑这些任务名（重跑失败题用；默认全部）")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--out", default="bench-results", help="结果输出目录")
    args = parser.parse_args()

    tasks = discover_tasks(args.exercises_dir, languages=(args.lang,))
    if args.tasks:
        known = {t.name for t in tasks}
        missing = sorted(set(args.tasks) - known)
        if missing:
            print(f"[eval] 警告：这些任务名不存在，已忽略 {missing}")
    tasks = select_tasks(tasks, names=args.tasks, sample=args.sample)
    if not tasks:
        print("[eval] 没有匹配的任务，退出")
        return
    print(f"[eval] {args.lang}: {len(tasks)} 个任务，开始跑（模型={model_name_or_default()}）")

    results = asyncio.run(_run_all(tasks, args.max_turns))
    summary = summarize(results)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (out / "results.jsonl").write_text(
        "\n".join(json.dumps(r.__dict__, ensure_ascii=False) for r in results)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[eval] 结果已写入 {out}/")


async def _run_all(tasks, max_turns: int):
    results = []
    for i, t in enumerate(tasks, 1):
        print(f"[eval] {i}/{len(tasks)} {t.name} ...", flush=True)
        r = await run_task(t, max_turns=max_turns)
        print(f"  {'✅' if r.passed else '❌'} {r.task}  {r.seconds}s  {r.tokens}tok")
        if not r.passed and r.error:
            print(f"    {r.error[:200]}")
        results.append(r)
    return results


if __name__ == "__main__":
    main()
    sys.exit(0)
