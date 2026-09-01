"""data —— 加载 SWE-bench Lite 子集（HuggingFace）。

字段（princeton-nlp/SWE-bench_Lite）：
    instance_id / repo / base_commit / problem_statement / patch / test_patch
    / FAIL_TO_PASS / PASS_TO_PASS ...
"""
from __future__ import annotations

import os

# 轻依赖仓库优先（requests/flask/pytest 最快；django/sympy/astropy 太重，跑得慢）
LIGHT_REPOS = [
    "psf__requests", "pallets__flask", "pytest-dev__pytest",
    "pylint-dev__pylint", "sphinx-doc__sphinx",
]


def load_instances(num: int = 10, repos: list[str] | None = None, split: str = "test",
                    data_path: str | None = None):
    """加载 SWE-bench_Lite 子集。repos 可限定仓库；None 用 LIGHT_REPOS。

    data_path：本地 parquet（绕开 HF 网络/代理）；None 则从 HuggingFace 下载。
    """
    from datasets import load_dataset

    if data_path:
        ds = load_dataset("parquet", data_files=data_path)["train"]
    else:
        ds = load_dataset("princeton-nlp/SWE-bench_Lite", split=split)
    instances = list(ds)
    if repos is None:
        repos = LIGHT_REPOS
    # repo 字段可能是斜杠（pallets/flask）或双下划线（pallets__flask）格式，两边归一化
    repos = {r.replace("/", "__") for r in repos}
    picked = [inst for inst in instances if inst["repo"].replace("/", "__") in repos]
    if not picked:
        # 轻仓库没命中就退化为前 N 条（打印前几条实际 repo，便于排查）
        import sys
        actual = [i["repo"] for i in instances[:3]]
        print(f"[swe] 警告：未匹配到轻仓库（实际 repo 示例: {actual}），退化为全部", file=sys.stderr)
        picked = instances
    return picked if num <= 0 else picked[:num]


def split_repo_instances(instances: list[dict]) -> dict[str, list[dict]]:
    """按 repo 分组（同一 repo 克隆一次，多个实例复用）。"""
    grouped: dict[str, list[dict]] = {}
    for inst in instances:
        grouped.setdefault(inst["repo"], []).append(inst)
    return grouped
