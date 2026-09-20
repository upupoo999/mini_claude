"""ContextAssembler —— 每回合组装「模型看到什么」+ 分层压缩（W4b）。

流程（每次模型调用前跑一次 `assemble`）：
  ① L1 内容级清理（免费 / 每轮 / 幂等 / 写回 canonical）：
     超长工具结果截断 + 旧只读结果换占位符；不改条数 → 不动计数与 usage 基线
  ② 注入：ContextSource.collect()（CLAUDE.md / memory / skill、以及上次压缩后的待注入项）
  ③ 判定：真实 usage 基线 + 增量估算 → ratio（口径与"实际发送内容"一致）
  ④ 结构化压缩（**只有真删到东西**才归档 / 记账 / 失效基线）：
       ratio ≥ 0.8 且冷却满足（或活跃轮次超限）→ L2(a) 工具回合按水位裁剪
                                                →（仍超水位）→ L2(b) 丢整轮 + 摘要
       ratio > 0.95（或累计轮次超限）        → 同上，但保留更少的轮
  ⑤ 每个用户轮最多做一次结构化压缩（`turn_compress_done`）；L1 不受此限
"""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Iterable

from mini_claude.config.run import RunConfig
from mini_claude.core.errors import ModelCallError
from mini_claude.core.messages import Message, SystemMessage, UserMessage
from mini_claude.core.protocols import (
    CompressEvent,
    CompressObserver,
    CompressReport,
    CompressReporter,
    ContextSource,
)

logger = logging.getLogger(__name__)

from .archiver import CompactArchiver
from .compressor import clean_tool_outputs
from .plan import CompactionPlan, apply_compaction, boundary_message, plan_compaction
from .state import CompressionState
from .token_estimator import TokenEstimator
from .turns import split_turns, turn_spans

# 摘要器签名：输入被压缩的轮次（list[list[Message]]），返回摘要文本
Summarizer = Callable[[list[list[Message]]], Awaitable[str]]


def _summary_error_note(e: BaseException) -> str:
    """摘要异常 → 一行给用户看的话（超时单独说一句，别混进"失败"里）。"""
    if isinstance(e, TimeoutError):
        return "摘要超时 —— 本次只丢轮、没写摘要"
    if isinstance(e, ModelCallError):
        # 分类错误的 describe() 就是面向用户的文案（不含 provider 原文，见 core/errors）
        return f"摘要没写成功（{e.describe()}）—— 本次只丢轮"
    return f"摘要没写成功（{type(e).__name__}）—— 本次只丢轮"


def _kind_of(trigger: str) -> str:
    """归档用的 trigger（trigger / force / manual）→ 上报用的 kind（auto / manual）。

    两套名字的受众不同：归档要区分"哪条路径压的"（排查用），事件只要回答
    "是用户要求的还是系统自己做的"（UI 文案用）。
    """
    return "manual" if trigger == "manual" else "auto"


def _group_as_turns(messages: list[Message]) -> list[list[Message]]:
    """把扁平消息按 UserMessage 边界重新分组（摘要器的入参形状）。"""
    out: list[list[Message]] = []
    for m in messages:
        if not out or isinstance(m, UserMessage):
            out.append([])
        out[-1].append(m)
    return out


class ContextAssembler:
    def __init__(
        self,
        max_window: int | None = None,
        threshold: float | None = None,
        estimator: TokenEstimator | None = None,
        config: RunConfig | None = None,
        archiver: CompactArchiver | None = None,
        summarizer: Summarizer | None = None,
        namespace: str = "session",
        pinned_tools: Iterable[str] = (),
        reporter: CompressReporter | None = None,
    ):
        self._config = config or RunConfig()
        # 兼容旧参数：显式 max_window/threshold 覆盖 config
        self._max_window = max_window or self._config.max_context_window
        self._threshold = threshold or self._config.compress_threshold
        self._estimator = estimator or TokenEstimator()
        self._sources: list[ContextSource] = []
        self._archiver = archiver or CompactArchiver()
        self._summarizer = summarizer
        self._namespace = namespace
        # 常驻状态的工具名（W6 的 todo）：它们所在的工具回合不参与压缩。
        # context 不认识 tools —— 这里收到的只是一组名字（装配层负责收集）。
        self._pinned_tools = frozenset(pinned_tools)

        # 压缩状态：正常情况下由 loop 按会话注入（state=...）；
        # 这个默认实例只服务"没接线的调用方"（旧测试 / 一次性组装）。
        self._default_state = CompressionState()
        self._active_state: CompressionState | None = None
        # 压缩后观察者（W4-T6）：压缩刚发生时收集要重新注入的上下文
        self._compress_observers: list = []
        # 压缩过程上报（W6-T8）：让"正在压缩 / 压掉了多少"在 UI 与轨迹里可见。
        # 默认没有（headless / 旧调用方）→ 静默，不影响压缩本身。
        self._reporter: CompressReporter | None = reporter

    # ── ContextSource 注入 ────────────────────────────────────

    def add_source(self, source: ContextSource) -> None:
        self._sources.append(source)

    def add_compress_observer(self, observer: CompressObserver) -> None:
        """注册压缩后挂点（`CompressObserver`）；返回项在下一轮注入一次。"""
        self._compress_observers.append(observer)

    def set_reporter(self, reporter: CompressReporter | None) -> None:
        """注入压缩上报端口（由 loop 在构造期绑一次；run_id 在它那边随 run 改写）。

        也可以构造期直接传 `reporter=`。没接 = 静默（headless / 旧调用方不受影响）。
        """
        self._reporter = reporter

    @property
    def archiver(self) -> CompactArchiver:
        return self._archiver

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def state(self) -> CompressionState:
        """当前生效的压缩状态（注入的会话级状态，或内部默认）。"""
        return self._active_state or self._default_state

    def set_namespace(self, name: str) -> None:
        """切换归档命名空间（= 会话 id）。

        由 loop 在绑定会话时调用：assembler 是进程内单例，而会话会切换
        （`/resume`、新会话），归档必须跟着会话走，否则跨会话串档（W4-T1）。
        """
        if name:
            self._namespace = name

    async def force_compress(
        self,
        history: list[Message],
        keep_recent: int | None = None,
        *,
        state: CompressionState | None = None,
    ) -> list[Message]:
        """手动 /compact：走同一分级压缩，但保留更少轮（keep_recent_manual）+ 重置累计。"""
        # 手动是显式意图 → 不看阈值；但**空删同样不归档**（W4b 需求 §5.5）
        keep = keep_recent or self._config.keep_recent_manual
        st = self._resolve_state(state)
        usage = self._estimator.estimate_messages(history)
        plan = plan_compaction(
            history,
            usage_tokens=usage,
            target_tokens=int(self._config.compress_warn_ratio * self._max_window),
            keep_recent_tool_rounds=self._config.keep_recent_tool_rounds,
            keep_recent_turns=keep,
            estimator=self._estimator,
            pinned_tools=self._pinned_tools,
            force_turns=True,          # 手动 = 显式意图：不靠 token 水位
            # 窗口内那些"只剩骨架"的工具回合也允许丢（W6-T8：手动 = 尽力腾空间）
            emptied_rounds_only=True,
        )
        if plan.is_empty:
            return history
        return await self._do_compress(
            history, st, plan, trigger="manual", ratio=self._ratio(usage)
        )

    def reset_state(self) -> None:
        """重置压缩状态（保留给旧调用方；正常情况下由 revision 机制自动处理）。"""
        self.state.reset_for_history_change()

    # ── 主入口 ────────────────────────────────────────────────

    async def assemble(
        self,
        history: list[Message],
        task: str = "",
        *,
        state: CompressionState | None = None,
        revision: int | None = None,
    ) -> list[Message]:
        st = self._resolve_state(state)
        # 历史被整体替换（/restore、ESC 中断回退）→ 计数与 usage 基线都失效。
        # 由 revision 自动发现，调用方不需要记得调 reset_state()（W4-T4）。
        if revision is not None:
            st.sync_revision(revision)

        # ① L1 内容级清理（每轮无条件，W4b-T1）：截断超长工具结果 + 剪旧只读结果。
        #    只改内容、不改条数 → 不动 revision / append_count / usage 基线。
        #    必须在 _judge_tokens 之前，否则"判定值"与"实际发送内容"口径不一致。
        #    但**当前用户轮的结果不剪**（B16）：那是模型正在用的工作记忆，抹掉会让它重读。
        cleaned, changed = clean_tool_outputs(
            history,
            keep_recent=self._config.keep_recent_tool_results,
            protect_from=self._current_turn_start(history),
        )
        if changed:
            history[:] = cleaned

        # ② 先收集注入项：判定用量要把"本轮注入"算进去。
        #    各 source 都不看 history，提前收集不影响内容，还能复用到最后注入。
        items = await self._collect_sources(task, history)
        # 上次压缩时观察者攒下的重注入项：本轮**一次性**用掉（读走即清空），
        # 放最后 → 离对话最近，且不会被本轮 source 的内容盖住（W4-T6）。
        if st.pending_injections:
            items = items + list(st.pending_injections)
            st.pending_injections = []
        injection_tokens = self._estimate_items(items)

        # ③ 判定"模型将看到多少 token"：真实基线 + 增量估算（W4-T5）
        usage, basis = self._judge_tokens(history, st, injection_tokens, revision)
        st.last_judge_tokens = usage
        st.last_judge_basis = basis

        # ④ 分级压缩（可能就地更新 canonical history；摘要 await）
        msgs = await self._maybe_compress(history, st, usage)

        # ⑤ 记下本轮注入量：下一轮判定靠它区分"新增注入"与"基线里已含的注入"
        st.last_injection_tokens = injection_tokens

        # ⑥ 注入 ContextSource（CLAUDE.md / memory / skill）
        if items:
            msgs = self._inject(msgs, items)
        return msgs

    async def _collect_sources(self, task: str, history: list[Message]) -> list:
        items: list = []
        for src in self._sources:
            items.extend(await src.collect(task, history))
        return items

    def _estimate_items(self, items) -> int:
        return sum(self._estimator.estimate(item.text) for item in items)

    def _judge_tokens(
        self,
        history: list[Message],
        st: CompressionState,
        injection_tokens: int,
        revision: int | None,
    ) -> tuple[int, str]:
        """本轮"模型将看到多少 token"的判定值。

        - 有真实基线且历史没被整体替换 → `真值 + 增量估算`（更准）
        - 否则 → 纯估算（老行为；本地没有真值时唯一能做的）

        增量的注入部分只算**比基线那次多出来的**：上一轮的注入已经包含在
        `prompt_tokens` 里了，整份再加一次会让稳定的 CLAUDE.md 每轮虚高一份。
        """
        if revision is not None and st.is_baseline_valid(revision=revision):
            mark = min(st.baseline_mark, len(history))   # 防御：测量点不会越过历史
            delta_msgs = self._estimator.estimate_messages(history[mark:])
            delta_inj = max(0, injection_tokens - st.last_injection_tokens)
            return st.baseline_tokens + delta_msgs + delta_inj, "baseline"
        return self._estimator.estimate_messages(history) + injection_tokens, "estimate"

    def _resolve_state(self, state: CompressionState | None) -> CompressionState:
        st = state or self._default_state
        self._active_state = st
        return st

    @staticmethod
    def _current_turn_start(history: list[Message]) -> int | None:
        """当前（最后）用户轮的起始下标；没有轮次时返回 None。见 B16。

        L1 只清理这个下标**之前**的工具结果：轮内是新读到的素材，模型还要用来干活；
        轮到下一轮时它们才变成"历史素材"，那时回收才安全。
        """
        _, spans = turn_spans(history)
        return spans[-1][0] if spans else None

    # ── 分级压缩 ──────────────────────────────────────────────

    async def _maybe_compress(
        self, history: list[Message], st: CompressionState, usage_tokens: int
    ) -> list[Message]:
        _, turns = split_turns(history)
        active = len(turns)
        if active > st.turn_base:
            # 累计轮次按变化量累加；同时这是"新的用户轮" —— 重开每轮一次的闸门
            st.accumulated += active - st.turn_base
            st.turn_compress_done = False
        st.turn_base = active

        cfg = self._config
        if st.turn_compress_done:
            # 本轮已经压过一次结构（L1 每轮照跑）：再压只会反复归档 / 反复摘要
            return history

        # 判定口径统一用 _judge_tokens 给出的用量（真实基线优先）
        ratio = usage_tokens / self._max_window if self._max_window else 0
        cooldown_ok = (st.accumulated - st.last_compress_at) >= cfg.compress_cooldown
        force = (ratio > cfg.compress_force_threshold
                 or st.accumulated >= cfg.compress_force_turns)
        trigger = cooldown_ok and (
            ratio >= self._threshold or active >= cfg.compress_turns
        )
        if not (force or trigger):
            return history

        plan = plan_compaction(
            history,
            usage_tokens=usage_tokens,
            target_tokens=int(cfg.compress_warn_ratio * self._max_window),
            keep_recent_tool_rounds=cfg.keep_recent_tool_rounds,
            keep_recent_turns=cfg.keep_recent_force if force else cfg.keep_recent_turns,
            estimator=self._estimator,
            pinned_tools=self._pinned_tools,
            # 只有真超了预警线才动"轮内工具回合"；否则（例如轮数超限）只丢整轮
            allow_tool_rounds=ratio >= cfg.compress_warn_ratio,
            # 轮数超限这条路径不看 token 水位（否则轮数触发会因为水位不够而空转）
            force_turns=(
                active >= cfg.compress_turns
                or st.accumulated >= cfg.compress_force_turns
            ),
        )
        if plan.is_empty:
            # 空删：不归档、不重置计数、不失效基线（W4b 需求 §5.5）
            return history
        return await self._do_compress(
            history, st, plan,
            trigger="force" if force else "trigger",
            ratio=ratio,
        )

    async def _do_compress(
        self,
        history: list[Message],
        st: CompressionState,
        plan: CompactionPlan,
        *,
        trigger: str,
        ratio: float | None = None,
    ) -> list[Message]:
        """提交一次结构性压缩：归档快照 → 摘要（可选）→ 就地更新 canonical + 记账。

        原子性是相对于 canonical history 与压缩计数而言（W4-T6）：
        写法固定为「先落盘 → 再 await 摘要 → 最后一步才改内存」。
        因此摘要阶段的取消/异常都会在改动之前退出：历史与计数保持压缩前的样子，
        只多留一份未使用的归档快照（它是压缩前的完整备份，留着无害且便于排查）。
        **不要把 `history[:] = kept` 或计数重置提到 await 之前。**

        只有 `plan` 真的删了东西才会走到这里（空删在 `_maybe_compress` 就返回了）。

        `ratio` 只用于上报（UI 显示"在多少占比时压的"），不参与任何判定。
        """
        kind = _kind_of(trigger)
        # 归档是"被丢掉的旧轮"的**唯一副本**：写不出去就不许丢（W6-T12）。
        # 这不是洁癖 —— 快照失败还继续丢，就等于静默销毁用户的历史。
        try:
            seq = self._archiver.latest_seq(self._namespace) + 1
            self._archiver.snapshot(
                self._namespace, history, trigger=trigger, seq=seq,
                dropped_tool_rounds=plan.dropped_tool_rounds,
                dropped_turns=plan.dropped_turns,
            )
        except OSError as e:
            logger.warning("archive failed, skipping compression: %s", e)
            st.turn_compress_done = True   # 本轮别再试：别每轮刷同一行
            self._report_finished(CompressReport(
                kind=kind, removed_messages=0, removed_tool_rounds=0,
                freed_tokens=0, summary_used=False,
                warning=f"归档目录写不进去（{e}）—— 历史保持原样",
            ))
            return history

        kept, cut_at = apply_compaction(history, plan)
        # 边界标记落在"最靠前的删除位置"：历史因此被分成压缩前 / 压缩后两段（W4b-T4）
        kept = kept[:cut_at] + [
            boundary_message(
                trigger=trigger,
                dropped_tool_rounds=plan.dropped_tool_rounds,
                dropped_turns=plan.dropped_turns,
                archive_seq=seq,
            )
        ] + kept[cut_at:]

        # 只对"被丢掉的整轮"做摘要：工具回合是可重读的噪音，摘要它纯属浪费 token
        summary = ""
        summary_error: str | None = None
        if plan.dropped_turns and self._summarizer is not None:
            # 上报"开始了"：这是压缩里唯一会等几秒的步骤（需求 §5.5 明确要求有提示）
            self._report_started(kind, ratio)
            dropped_messages = [
                history[i]
                for start, end in plan.removed_turn_spans
                for i in range(start, end)
            ]
            try:
                summary = await self._summarizer(_group_as_turns(dropped_messages))
            except Exception as e:
                # 摘要失败/超时 → 跳过摘要（只丢不摘），Run 不中断（§7）。
                # 为什么不是"取消整次压缩"：历史已经落盘归档，丢轮是安全的；
                # 而且摘要只是"更好读"，不是"能不能丢"的前提。
                # CancelledError 是 BaseException，不会被这里吞掉 —— 取消必须传播。
                logger.warning("summarizer failed, compressing without summary: %s", e)
                summary = ""
                summary_error = _summary_error_note(e)
            if summary:
                kept = self._inject_summary(kept, summary)

        # 就地更新 canonical（真丢：旧轮只存在于归档）
        history[:] = kept

        # 重置状态：累计 = 保留轮数，冷却基线
        _, turns = split_turns(kept)
        st.turn_base = len(turns)
        st.accumulated = len(turns)
        st.last_compress_at = st.accumulated
        st.turn_compress_done = True
        # 历史刚被裁短 → 旧基线的测量对象已不存在，下一次模型响应会重新建立
        st.invalidate_baseline()

        # 压缩已提交，这时才通知观察者；它返回的注入项下一轮用一次（W4-T6）
        await self._notify_compress(
            st, trigger, dropped_turns=plan.dropped_turns, kept_turns=len(turns)
        )
        self._report_finished(CompressReport(
            kind=kind,
            removed_messages=len(plan.removed),
            removed_tool_rounds=plan.dropped_tool_rounds,
            freed_tokens=plan.freed_tokens,
            summary_used=bool(summary),
            warning=summary_error,
        ))
        return kept

    # ── 压缩上报（W6-T8）────────────────────────────────────

    def usage_snapshot(self) -> dict:
        """最近一次判定的上下文占用（`/status` 与 `/compact` 的文案用）。

        口径与压缩判定**同源**（`_judge_tokens` 的结果）：真实 `prompt_tokens` 基线 +
        增量估算；没有基线时退化为纯估算。`basis` 就是"这次是哪种"——
        需求要求标明是估算，所以不能只给一个数。
        """
        st = self.state
        window = self._max_window
        tokens = st.last_judge_tokens
        ratio = (tokens / window) if window else 0.0
        return {
            "tokens": tokens,
            "window": window,
            "ratio": ratio,
            "basis": st.last_judge_basis,            # baseline | estimate
            # 判定跑过没有：`0` 既可能是"真的空"也可能是"还没判过"，
            # 展示方要能区分（否则 `/status` 会在还没跑过一轮时报"占用 0"）
            "judged": tokens > 0,
            "level": self._config.compression_level(ratio),
            "warn_ratio": self._config.compress_warn_ratio,
            "threshold": self._threshold,
            "force_threshold": self._config.compress_force_threshold,
            # 命令层解释"手动为什么没压"要知道保底量：没删东西不是坏了，是这些都受保护
            "keep_recent_manual": self._config.keep_recent_manual,
            "keep_recent_tool_rounds": self._config.keep_recent_tool_rounds,
        }

    def _ratio(self, tokens: int) -> float | None:
        return (tokens / self._max_window) if self._max_window else None

    def _report_started(self, kind: str, ratio: float | None) -> None:
        self._report("started", kind, ratio)

    def _report_finished(self, report: CompressReport) -> None:
        self._report("finished", report)

    def _report(self, method: str, *args) -> None:
        """调上报端口；没接或抛错都只告警（压缩已经发生，观测的 bug 不该把它毁掉）。"""
        if self._reporter is None:
            return
        try:
            getattr(self._reporter, method)(*args)
        except Exception as e:      # noqa: BLE001 —— 与 CompressObserver 同款策略
            logger.warning("compress reporter %s failed: %s", method, e)

    async def _notify_compress(
        self, st: CompressionState, trigger: str, *, dropped_turns: int, kept_turns: int
    ) -> None:
        """串行通知压缩观察者；返回项存入 pending，抛错只告警（CompressObserver 契约）。"""
        if not self._compress_observers:
            return
        event = CompressEvent(
            trigger=trigger,
            dropped_turns=dropped_turns,
            kept_turns=kept_turns,
        )
        for obs in self._compress_observers:
            try:
                produced = await obs.after_compress(event)
            except Exception as e:
                logger.warning(
                    "compress observer %s failed: %s", type(obs).__name__, e
                )
                continue
            if produced:
                st.pending_injections.extend(produced)

    @staticmethod
    def _inject_summary(msgs: list[Message], summary: str) -> list[Message]:
        head = (
            f"\n\n# Conversation summary (previous turns)\n{summary}"
        )
        if msgs and isinstance(msgs[0], SystemMessage):
            return [SystemMessage(content=msgs[0].content + head)] + msgs[1:]
        return [SystemMessage(content=head.strip())] + msgs

    @staticmethod
    def _inject(history: list[Message], items) -> list[Message]:
        """把注入项追加到 system 消息后面（skill 提示属于指令层）。"""
        if not history or not isinstance(history[0], SystemMessage):
            return history
        extra = "\n\n".join(item.text for item in items)
        head = [SystemMessage(content=history[0].content + "\n\n" + extra)]
        return head + history[1:]
