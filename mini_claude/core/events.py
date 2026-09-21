"""Event 事实模型 —— 「刚才发生了什么」。

事件是不可变（frozen）的事实记录，只追加、不修改。
一次 Run 产生的完整事件流 = 可回放、可评估、可观测的单一事实来源。

注意：
- Event 只是记录，不改变任何行为（改变行为是 Hook 的职责）
- Run 不持有事件列表，事件流向 recorder（observability/）
- 不可变是「约定 + 字段级冻结」：frozen 阻止字段重新赋值，
  但 dict/list 字段的内部内容仍可修改（浅不可变）。
  约定：事件创建后任何模块都不得修改其内容。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .messages import ToolCall
from .run import RunStatus
from .todos import TodoItem

#: 事件流（轨迹）格式版本。事件字段本身就是对外数据格式的一部分：
#: 新增 / 重命名 / 修改语义的字段时递增此常量。
#: 用途：读方（`--trace` 查看器、eval 回放、第三方分析脚本）先看版本号，
#: 再决定能否解析；不认识的版本应明确报错，而不是猜着解析。
#: 写入位置：轨迹文件**首行的版本头**（`header_record()`）+ `index.jsonl` 每行的 `"v"`。
#: 语义：1 = 首个带版本号的格式（旧文件没有版本头，按这一版读）。
#: 2 = 新增 `TodosUpdated`（W6-T5）+ 版本头落盘（W6-T11）。
EVENT_SCHEMA_VERSION = 2

#: 轨迹文件首行「版本头」的记录类型。它**不是事件**：读方（`--trace` / eval / 第三方脚本）
#: 必须跳过它，不能算进事件统计。
HEADER_TYPE = "header"

#: 没有版本头的旧轨迹按这一版处理（形状与 v2 兼容：新版只是多了几种事件类型）。
LEGACY_SCHEMA_VERSION = 1


def header_record(cli_version: str, *, created: float | None = None) -> dict[str, Any]:
    """轨迹文件首行的版本头。`created` 默认取当前时间。"""
    return {
        "type": HEADER_TYPE,
        "schema_version": EVENT_SCHEMA_VERSION,
        "cli_version": cli_version,
        "created": time.time() if created is None else created,
    }


def is_header(record: dict[str, Any]) -> bool:
    """这一行是不是版本头（而不是事件）。"""
    return record.get("type") == HEADER_TYPE


@dataclass(frozen=True, kw_only=True)
class Event:
    """所有事件的基类。kw_only=True 避免继承时的字段顺序问题。"""
    run_id: str
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True, kw_only=True)
class RunStarted(Event):
    task: str
    cwd: str


@dataclass(frozen=True, kw_only=True)
class ModelCallStarted(Event):
    """模型调用开始（本轮请求发出前）。"""


@dataclass(frozen=True, kw_only=True)
class ModelCallCompleted(Event):
    """模型调用完成，携带返回内容。"""
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True, kw_only=True)
class ModelCallRetried(Event):
    """模型调用失败后即将重试（退避等待开始前）。

    落盘后 `--trace` 能回答「这次会话重试了几次、每次等多久、为什么」；
    `loop.retry_count` 是同一事实的计数器（`/stats` 读它）。
    """
    attempt: int                    # 第几次重试（1-based，不含首发）
    max_attempts: int
    delay_s: float                  # 这次会等多久
    category: str                   # network / rate_limit
    status_code: int | None = None


@dataclass(frozen=True, kw_only=True)
class ToolCallStarted(Event):
    """工具调用开始（执行前）。"""
    call_id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class ToolCallCompleted(Event):
    """工具调用完成，携带执行结果。"""
    call_id: str
    name: str
    ok: bool
    result: str


@dataclass(frozen=True, kw_only=True)
class RunCompleted(Event):
    """Run 结束（completed / failed / aborted 都走这里，status 记录具体结局）。"""
    status: RunStatus
    error: str | None = None


@dataclass(frozen=True, kw_only=True)
class ContextCompressStarted(Event):
    """一次压缩即将调模型生成摘要（W6-T8）。

    为什么单独一个事件：这是压缩里唯一会等几秒的步骤，UI 要在这时显示等待提示；
    纯裁剪（L1 / L2(a)）不调模型，不会发这个事件。
    `ratio` = 触发时的上下文占比（估算），None 表示算不出来（没有窗口配置）。
    """
    kind: str                     # auto | manual
    ratio: float | None = None


@dataclass(frozen=True, kw_only=True)
class ContextCompressed(Event):
    """一次压缩已提交（W6-T8）。

    发在历史**已经改完**之后：消费方（UI / 轨迹 / eval）看到的就是最终事实，
    不需要自己判断"这次到底成没成"。
    """
    kind: str                     # auto | manual
    removed_messages: int
    removed_tool_rounds: int
    freed_tokens: int             # 估算值（词/字符估算，不是 tokenizer 真值）
    summary_used: bool
    warning: str | None = None    # 降级说明（摘要失败 / 归档写不出去），正常压缩为 None


@dataclass(frozen=True, kw_only=True)
class TodosUpdated(Event):
    """待办列表被更新（W6-T5）。

    谁发：loop —— 工具写完待办后，发现投影（`TodoBoard.revision`）变了就广播一次。
    同轮多次 `todo_write` **各发一次**（消费方以最后一次为准），所以事件顺序 = 调用顺序。

    为什么带上全量列表而不是增量 diff：待办是"当前状态"不是"操作日志"，
    全量让消费方（状态栏 / 落盘回放 / eval）不需要重放历史就能渲染。
    """
    todos: tuple[TodoItem, ...]
