"""python -m mini_claude.eval.swe —— 跑 SWE-bench Lite 子集。

流程：下载数据 → checkout repo → agent 修复 → git diff → 保存预测 → 官方评估。

用法：
    python -m mini_claude.eval.swe --num 10 --out bench-results/swe
模型：读 ~/.mini_claude/config.toml（见 `mini-claude config`）
依赖：pip install datasets swebench
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from mini_claude.config.loader import model_name_or_default
from mini_claude.eval.swe.data import load_instances
from mini_claude.eval.swe.runner import run_swe_instance


async def _run_all(instances, cache_dir: Path, max_turns: int):
    results = []
    for i, inst in enumerate(instances, 1):
        print(f"[swe] {i}/{len(instances)} {inst['instance_id']} ...", flush=True)
        r = await run_swe_instance(inst, cache_dir, max_turns=max_turns)
        patch = r.get("model_patch", "")
        print(f"  patch {len(patch)} 字符  {r.get('seconds',0)}s  {r.get('tokens',0)}tok"
              + (f"  ⚠ {r.get('error','')[:100]}" if r.get("error") else ""))
        results.append(r)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(prog="mini-claude-swe", description="SWE-bench Lite 子集评估")
    parser.add_argument("--num", type=int, default=10, help="实例数")
    parser.add_argument("--repos", nargs="*", default=None, help="限定仓库（默认轻依赖仓库）")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--out", default="bench-results/swe", help="输出目录")
    parser.add_argument("--repo-cache", default="bench-results/swe-repos", help="仓库克隆缓存")
    parser.add_argument("--data", default=None, help="本地数据集 parquet（绕开 HF 下载）")
    parser.add_argument("--eval", action="store_true", help="跑完后调用官方 harness 评估")
    parser.add_argument("--eval-only", action="store_true",
                        help="只评估已有 predictions.json，不重跑 agent")
    parser.add_argument("--predictions", default=None, help="predictions.json 路径（默认 <out>/predictions.json）")
    parser.add_argument("--eval-local", action="store_true",
                        help="轻量评估（不用 swebench，直接跑 FAIL_TO_PASS）")
    parser.add_argument("--venv", default="bench-results/swe-venv", help="评估 venv 目录")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --eval-local：轻量 FAIL_TO_PASS 评估（不用 swebench）
    if args.eval_local:
        from mini_claude.eval.swe.evaluate_local import run_local_eval
        run_local_eval(
            out, data_path=args.data,
            repo_cache=Path(args.repo_cache), venv_dir=Path(args.venv),
            repos=args.repos,
        )
        return

    # --eval-only：官方 harness 评估已有 predictions，不跑 agent
    if args.eval_only:
        preds = Path(args.predictions) if args.predictions else out / "predictions.json"
        if not preds.is_file():
            print(f"[swe] 找不到 {preds}（先用不带 --eval-only 的命令生成预测）")
            sys.exit(1)
        from mini_claude.eval.swe.evaluate import run_official_eval
        run_official_eval(preds, out=out)
        print(f"[swe] 评估结果在 {out}/")
        return

    cache = Path(args.repo_cache)
    cache.mkdir(parents=True, exist_ok=True)

    instances = load_instances(num=args.num, repos=args.repos, data_path=args.data)
    print(f"[swe] 加载 {len(instances)} 个实例")

    results = asyncio.run(_run_all(instances, cache, args.max_turns))

    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    preds = Path(out / "predictions.json")
    label = model_name_or_default()
    preds.write_text(json.dumps(
        [{"instance_id": r["instance_id"], "model_patch": r.get("model_patch", ""),
          "model_name_or_path": label} for r in results],
        indent=2,
    ))
    print(f"[swe] 预测已写入 {preds}")

    if args.eval:
        from mini_claude.eval.swe.evaluate import run_official_eval
        run_official_eval(preds, out=out)
        print(f"[swe] 官方评估结果在 {out}/")


if __name__ == "__main__":
    main()
    sys.exit(0)
