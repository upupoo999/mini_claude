"""evaluate —— 用官方 swebench harness 评估预测 patch（FAIL_TO_PASS）。

需要先装：pip install swebench
官方评估是 Docker 的（每 repo 一个镜像），单实例 5-20 分钟。
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from mini_claude.config.loader import model_name_or_default


def _stub_modal() -> None:
    """swebench.harness 会强制 import modal（云端评估用），本地 Docker 评估用不到。

    本机 modal/modal_proto 安装损坏导致 import 崩——用假 modal 顶替，
    只满足模块级代码（modal.App / modal.Image），实际不会调用 modal 功能。
    """
    if "modal" in sys.modules:
        return

    def _deco(*a, **k):
        def inner(f):
            return f
        return inner

    modal = types.ModuleType("modal")
    modal.App = lambda name: types.SimpleNamespace(
        function=_deco, cls=_deco, build=_deco, enter=_deco, web_endpoint=_deco,
    )

    class _ImageStub:
        """任何方法（debian_slim/pip_install/add_local_file/...）都返回自身，链式可调。"""

        def __getattr__(self, name):
            def _(*a, **k):
                return self
            return _

    modal.Image = _ImageStub()
    modal.Sandbox = types.SimpleNamespace(create=lambda *a, **k: None)
    modal.exception = types.SimpleNamespace(SandboxTimeoutError=TimeoutError)
    modal.enable_output = lambda *a, **k: _deco()

    modal.io_streams = types.ModuleType("modal.io_streams")
    modal.io_streams.StreamReader = object
    modal.container_process = types.ModuleType("modal.container_process")
    modal.container_process.ContainerProcess = object

    sys.modules["modal"] = modal
    sys.modules["modal.io_streams"] = modal.io_streams
    sys.modules["modal.container_process"] = modal.container_process


def save_predictions(results: list[dict], out: Path) -> Path:
    """保存预测（swebench 期望的格式：list[{instance_id, model_patch}]）。"""
    preds = [{"instance_id": r["instance_id"], "model_patch": r.get("model_patch", "")}
             for r in results]
    path = out / "predictions.json"
    path.write_text(json.dumps(preds, indent=2))
    return path


def run_official_eval(predictions: Path, out: Path,
                      dataset_name: str = "princeton-nlp/SWE-bench_Lite",
                      num_processes: int = 4, timeout: int = 1800):
    """调用 swebench 5.x harness 的 main()（本地 Docker 评估）。

    ⚠️ 必须在宿主跑（swebench 需要连宿主 Docker daemon 建 eval 镜像），
    不能在 mini-claude 的容器里跑（无 docker-in-docker）。
    """
    try:
        _stub_modal()   # 绕过本机损坏的 modal（本地 Docker 评估用不到）
        from swebench.harness.run_evaluation import main
    except ImportError as e:
        raise SystemExit(f"需要 swebench：pip install swebench（{e}）")

    # swebench 5.x 要求每条预测带 model_name_or_path（用于日志目录）
    preds_list = json.loads(Path(predictions).read_text(encoding="utf-8"))
    label = model_name_or_default()
    for p in preds_list:
        p.setdefault("model_name_or_path", label)
    enriched = Path(predictions).with_name("predictions_eval.json")
    enriched.write_text(json.dumps(preds_list, indent=2, ensure_ascii=False))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    main(
        dataset_name=dataset_name,
        split="test",
        instance_ids=[],
        predictions_path=str(enriched),
        max_workers=num_processes,
        open_file_limit=2048,
        run_id="mini-claude",
        timeout=timeout,
        rewrite_reports=False,
        modal=False,
        report_dir=str(out),
        task_repo=None,
    )
