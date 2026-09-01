"""轻量 SWE 评估器 —— 不用 swebench harness，直接跑 FAIL_TO_PASS。

流程（对轻仓库可行）：
    venv（装 pytest）→ 每 repo 装依赖一次 → 每实例：
        checkout base_commit → 应用 model_patch + test_patch → 跑 FAIL_TO_PASS
        → 全过 = resolved

方法可讲："在隔离 venv 里实现与 SWE-bench 一致的 FAIL_TO_PASS 评估"。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


def _git(repo: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)


def _apply_patch(repo: Path, patch: str, strict: bool = False) -> str | None:
    """应用 patch；成功返回 None，失败返回错误信息。

    strict=True（官方 test_patch）：只用 git apply，绝不 fuzz——
    fuzz 会漏掉/错放测试导致假通过。
    strict=False（agent 的 model_patch）：git apply 失败退化 patch -p1（宽容）。
    """
    if not patch.strip():
        return None
    r = subprocess.run(["git", "apply", "-"], cwd=repo, input=patch,
                       text=True, capture_output=True)
    if r.returncode == 0:
        return None
    if strict:
        return f"test_patch 严格应用失败: {r.stderr[:200]}"
    r2 = subprocess.run(["patch", "-p1", "--batch"], cwd=repo, input=patch,
                        text=True, capture_output=True)
    if r2.returncode != 0:
        return f"patch 应用失败: {(r.stderr or r2.stderr)[:200]}"
    return None


def ensure_venv(venv_dir: Path) -> Path:
    """直接用当前解释器（WSL /mnt 上 venv 建 python 软链不可靠），确保 pytest 可用。

    venv_dir 参数保留（兼容调用），实际不再创建 venv——评估依赖装进当前环境。
    """
    py = Path(sys.executable)
    try:
        import pytest  # noqa: F401
    except ImportError:
        subprocess.run([str(py), "-m", "pip", "install", "-q", "pytest"], check=True)
    return py


def _parse_install_requires(setup_py: Path) -> list[str]:
    """从 setup.py 粗提取 install_requires 的包名（去掉版本约束）。"""
    if not setup_py.is_file():
        return []
    import re
    text = setup_py.read_text(errors="replace")
    m = re.search(r"(?:install_requires|requires)\s*=\s*\[(.*?)\]", text, re.S)
    if not m:
        return []
    names = []
    for item in re.findall(r"['\"]([A-Za-z0-9_.-]+)['\"]", m.group(1)):
        if item.lower() not in names:
            names.append(item)
    return names


def ensure_repo_deps(py: Path, repo_dir: Path) -> str | None:
    """装 repo 依赖。返回模式：
    - "editable"：pip install -e . 成功
    - "path"：editable 失败（如 requests 的 setup.py 自引用），装依赖 + PYTHONPATH 直跑
    - None：都失败
    """
    for cmd in (
        [str(py), "-m", "pip", "install", "-q", "-e", "."],
        [str(py), "-m", "pip", "install", "-q", "--no-build-isolation", "-e", "."],
    ):
        r = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            return "editable"
    deps = _parse_install_requires(repo_dir / "setup.py")
    if deps:
        r = subprocess.run([str(py), "-m", "pip", "install", "-q", *deps],
                           cwd=repo_dir, capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            print(f"  [path 模式] {repo_dir.name}: 装依赖 {deps}，PYTHONPATH 直跑")
            return "path"
        err = (r.stderr or "")[-300:]
        print(f"  [pip 依赖失败] {repo_dir.name}: {err}")
        return None
    # 无外部依赖（老版 requests 全 vendored 在 requests.packages）→ 直接 path 模式
    print(f"  [path 模式] {repo_dir.name}: 无外部依赖，PYTHONPATH 直跑")
    return "path"


def evaluate_one(instance: dict, repo_dir: Path, model_patch: str, py: Path,
                mode: str = "editable") -> dict:
    """评估单实例。返回 {resolved, failed_tests, error, seconds}。"""
    started = time.monotonic()
    _git(repo_dir, "checkout", "--", ".")
    _git(repo_dir, "clean", "-fd")
    _git(repo_dir, "checkout", "--quiet", instance["base_commit"])

    if not model_patch.strip():
        return {"resolved": False, "error": "(empty patch — agent 未产出改动)",
                "seconds": round(time.monotonic() - started, 2)}

    if err := _apply_patch(repo_dir, model_patch, strict=False):
        return {"resolved": False, "error": err, "seconds": round(time.monotonic() - started, 2)}
    if err := _apply_patch(repo_dir, instance.get("test_patch", ""), strict=True):
        return {"resolved": False, "error": err, "seconds": round(time.monotonic() - started, 2)}

    specs: list[str] = []
    for spec in instance.get("FAIL_TO_PASS", []) or []:
        specs.append("::".join(str(x) for x in spec) if isinstance(spec, (list, tuple)) else str(spec))

    if not specs:
        return {"resolved": False, "failed_tests": ["(no FAIL_TO_PASS)"], "total": 0,
                "seconds": round(time.monotonic() - started, 2)}

    # 所有 FAIL_TO_PASS 放一个 pytest 进程跑（import 一次，避免逐条起进程巨慢）
    print(f"  [eval-local]   {len(specs)} 个 FAIL_TO_PASS，跑 pytest ...", flush=True)
    env = None
    if mode == "path":
        import os
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_dir) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([str(py), "-m", "pytest", "-q", "--tb=no", *specs],
                       cwd=repo_dir, capture_output=True, text=True, timeout=1200, env=env)
    failed: list[str] = []
    if r.returncode != 0:
        for ln in r.stdout.splitlines():
            if "FAILED " in ln:
                failed.append(ln.split("FAILED ", 1)[1].strip().split()[0])
    return {"resolved": not failed, "failed_tests": failed, "total": len(specs),
            "seconds": round(time.monotonic() - started, 2)}


def run_local_eval(
    out: Path,
    *,
    data_path: str | None = None,
    repo_cache: Path,
    venv_dir: Path,
    repos: list[str] | None = None,
) -> dict:
    """读取 predictions.json → 逐条评估 → 汇总 pass@1。"""
    from mini_claude.eval.swe.data import load_instances

    preds = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
    instances = {i["instance_id"]: i for i in load_instances(
        num=0, repos=repos, data_path=data_path)}
    print(f"[eval-local] {len(preds)} 条预测，准备 venv + 依赖...")

    py = ensure_venv(venv_dir)

    # 按 repo 分组，每 repo 装一次依赖
    by_repo: dict[str, list] = {}
    for p in preds:
        inst = instances.get(p["instance_id"])
        if not inst:
            print(f"  ⚠️ {p['instance_id']} 不在数据集，跳过")
            continue
        by_repo.setdefault(inst["repo"], []).append((p, inst))

    results = []
    for repo, items in by_repo.items():
        repo_dir = repo_cache / repo.replace("/", "__")
        print(f"[eval-local] 装依赖: {repo} ...", flush=True)
        mode = ensure_repo_deps(py, repo_dir)
        if mode is None:
            print(f"  ❌ {repo} 依赖安装失败")
            for p, inst in items:
                results.append({"instance_id": p["instance_id"], "resolved": False,
                                "error": "依赖安装失败"})
            continue
        for p, inst in items:
            print(f"[eval-local] 评估 {p['instance_id']} ...", flush=True)
            r = evaluate_one(inst, repo_dir, p.get("model_patch", ""), py, mode=mode)
            r["instance_id"] = p["instance_id"]
            mark = "✅" if r["resolved"] else "❌"
            print(f"  {mark} {p['instance_id']}  {r.get('seconds',0)}s"
                  + (f"  ✗ {r.get('failed_tests', [])[:3]}" if not r["resolved"] and r.get("failed_tests") else "")
                  + (f"  ⚠️ {r.get('error','')}" if r.get("error") else ""))
            results.append(r)

    total = len(results)
    passed = sum(1 for r in results if r.get("resolved"))
    summary = {
        "total": total, "passed": passed,
        "pass_rate_1": round(passed / total * 100, 1) if total else 0.0,
        "failed": [r["instance_id"] for r in results if not r.get("resolved")],
    }
    (out / "eval_local_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2))
    (out / "eval_local_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[eval-local] 结果已写入 {out}/")
    return summary
