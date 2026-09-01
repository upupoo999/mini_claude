"""SWE-bench 评估（Lite 子集）——真实 GitHub issue 修复。

流程：数据(HuggingFace) → checkout repo@base_commit → 我们的 harness 修 issue
      → git diff 收集 patch → 官方 swebench harness 评估 FAIL_TO_PASS。
"""
from __future__ import annotations

from .data import load_instances, LIGHT_REPOS
from .runner import run_swe_instance

__all__ = ["load_instances", "run_swe_instance", "LIGHT_REPOS"]
