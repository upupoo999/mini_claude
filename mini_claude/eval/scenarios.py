"""scenarios —— 扫描 polyglot-benchmark 任务并构造 prompt。

任务结构（exercism 风格）：
    <lang>/exercises/practice/<task>/
        <task>.py           骨架（agent 实现这个）
        <task>_test.py      测试（unittest）
        .docs/instructions.md  任务说明（prompt 来源）
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# 各语言测试命令（MVP 只保证 python；其余留接口）
TEST_COMMANDS: dict[str, str] = {
    "python": "python -m unittest {task}_test.py",
    "go": "go test ./...",
    "rust": "cargo test --quiet",
    "javascript": "npm test",
    "java": "mvn -q test",
    "cpp": "cmake -S . -B build && cmake --build build && cd build && ctest",
}


@dataclass(frozen=True)
class TaskInfo:
    lang: str
    name: str          # 文件名基线（下划线，如 affine_cipher）
    task_dir: Path

    @property
    def skeleton(self) -> Path:
        return self.task_dir / f"{self.name}.py"

    @property
    def test_file(self) -> Path:
        return self.task_dir / f"{self.name}_test.py"


def discover_tasks(
    exercises_dir: str | Path,
    languages: tuple[str, ...] = ("python",),
) -> list[TaskInfo]:
    """扫描 <exercises_dir>/<lang>/exercises/practice/*/ 下的任务。"""
    base = Path(exercises_dir)
    tasks: list[TaskInfo] = []
    for lang in languages:
        practice = base / lang / "exercises" / "practice"
        if not practice.is_dir():
            continue
        for task_dir in sorted(practice.iterdir()):
            if not task_dir.is_dir():
                continue
            # 目录名是连字符（affine-cipher），文件用下划线（affine_cipher.py）：
            # 从 *_test.py 反推基线名，而不是用目录名
            test_files = sorted(task_dir.glob("*_test.py"))
            if not test_files:
                continue
            test_file = test_files[0]
            base = test_file.name[: -len("_test.py")]
            skeleton = task_dir / f"{base}.py"
            if not skeleton.is_file():
                continue
            tasks.append(TaskInfo(lang=lang, name=base, task_dir=task_dir))
    return tasks


def select_tasks(
    tasks: list[TaskInfo],
    *,
    names: list[str] | None = None,
    sample: int = 0,
) -> list[TaskInfo]:
    """按名字过滤 + 采样：`names` 非空时只留这些任务（重跑失败题用），再按 `sample` 截断。

    顺序必须是"先过滤再截断"：反过来的话 `--tasks` 指定的题会被 `--sample` 先砍掉。
    """
    picked = list(tasks)
    if names:
        wanted = {n.strip() for n in names if n.strip()}
        picked = [t for t in picked if t.name in wanted]
    if sample and sample < len(picked):
        picked = picked[:sample]
    return picked


def task_prompt(task: TaskInfo) -> str:
    """构造模型 prompt：instructions + 骨架。"""
    parts: list[str] = []

    instructions = task.task_dir / ".docs" / "instructions.md"
    if instructions.is_file():
        parts.append(instructions.read_text(encoding="utf-8", errors="replace"))
    append = task.task_dir / ".docs" / "instructions.append.md"
    if append.is_file():
        parts.append(append.read_text(encoding="utf-8", errors="replace"))

    if task.skeleton.is_file():
        skeleton = task.skeleton.read_text(encoding="utf-8", errors="replace")
        parts.append(
            f"## 当前骨架 {task.name}.py\n```python\n{skeleton}\n```"
        )

    parts.append(
        f"## 任务\n实现 {task.name}.py 使其通过 {task.name}_test.py 的全部测试。"
        "直接编辑文件，不要只给方案。"
    )
    return "\n\n".join(parts)


def test_command(task: TaskInfo) -> str:
    """该任务的验证命令。"""
    cmd = TEST_COMMANDS.get(task.lang)
    if cmd is None:
        raise ValueError(f"unsupported language: {task.lang}")
    return cmd.format(task=task.name)
