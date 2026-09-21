"""W4b-T2：工具回合切分 + B+K 裁剪判据（纯函数，无 async / 无 IO / 无模型）。"""
import unittest

from mini_claude.context.compressor import SNIP_PLACEHOLDER
from mini_claude.context.plan import CompactionPlan, apply_compaction, plan_compaction
from mini_claude.context.plan import boundary_message
from mini_claude.context.token_estimator import TokenEstimator
from mini_claude.context.turns import split_turns, tool_round_spans, turn_spans
from mini_claude.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

EST = TokenEstimator()
#: 每回合的估算 token（400 字符的只读结果 ≈ 115）—— 数字变了下面对应的断言也要改
ROUND_TOKENS = 115


def read_round(i: int, *, chars: int = 400, name: str = "read_file") -> list[Message]:
    return [
        AssistantMessage(
            content=None,
            tool_calls=[ToolCall(id=f"t{i}", name=name, arguments={"file_path": f"f{i}.py"})],
        ),
        ToolMessage(tool_call_id=f"t{i}", content="x" * chars),
    ]


def one_turn(n_rounds: int, *, name: str = "read_file") -> list[Message]:
    msgs: list[Message] = [SystemMessage(content="sys"), UserMessage(content="读源码并总结")]
    for i in range(n_rounds):
        msgs.extend(read_round(i, name=name))
    return msgs


def two_turns(first_rounds: int) -> list[Message]:
    msgs: list[Message] = [SystemMessage(content="sys"), UserMessage(content="req0")]
    for i in range(first_rounds):
        msgs.extend(read_round(i))
    msgs.append(UserMessage(content="req1"))
    msgs.append(AssistantMessage(content="ok"))
    return msgs


def text_turns(n: int) -> list[Message]:
    msgs: list[Message] = [SystemMessage(content="sys")]
    for i in range(n):
        msgs.append(UserMessage(content=f"req{i}"))
        msgs.append(AssistantMessage(content=f"answer{i}"))
    return msgs


# ── 切分 ─────────────────────────────────────────────────────

class TestTurnSpans(unittest.TestCase):
    def sample(self) -> list[Message]:
        return [
            SystemMessage(content="sys"),
            UserMessage(content="hi"),
            AssistantMessage(content="a"),
            SystemMessage(content="[compacted ...]"),   # 轮内标记（W4b-T4 会插这种）
            UserMessage(content="again"),
        ]

    def test_系统前缀只认开头连续的(self):
        prefix, spans = turn_spans(self.sample())
        self.assertEqual(prefix, 1)
        self.assertEqual(spans, [(1, 4), (4, 5)])

    def test_轮内system不被提升(self):
        msgs = self.sample()
        system, turns = split_turns(msgs)
        self.assertEqual(system, [msgs[0]])
        self.assertIs(turns[0][2], msgs[3])   # 标记留在原位

    def test_没有系统前缀(self):
        msgs: list[Message] = [UserMessage(content="hi"), AssistantMessage(content="a")]
        self.assertEqual(turn_spans(msgs), (0, [(0, 2)]))


class TestToolRoundSpans(unittest.TestCase):
    def test_配对完整(self):
        spans = tool_round_spans(one_turn(2))
        self.assertEqual([(s.start, s.end, s.complete, s.pinned) for s in spans],
                         [(2, 4, True, False), (4, 6, True, False)])

    def test_缺结果时不完整(self):
        msgs: list[Message] = [
            AssistantMessage(content=None, tool_calls=[
                ToolCall(id="a", name="read_file", arguments={}),
                ToolCall(id="b", name="read_file", arguments={}),
            ]),
            ToolMessage(tool_call_id="a", content="only one"),
        ]
        spans = tool_round_spans(msgs)
        self.assertEqual(len(spans), 1)
        self.assertFalse(spans[0].complete)
        self.assertEqual(spans[0].end, 2)

    def test_外来结果不算入本回合(self):
        msgs: list[Message] = [
            AssistantMessage(content=None, tool_calls=[ToolCall(id="a", name="read_file", arguments={})]),
            ToolMessage(tool_call_id="zzz", content="别的回合的结果"),
        ]
        spans = tool_round_spans(msgs)
        self.assertFalse(spans[0].complete)
        self.assertEqual(spans[0].length, 1)

    def test_pinned_标记(self):
        msgs = one_turn(1, name="todo_write")
        spans = tool_round_spans(msgs, pinned_tools=frozenset({"todo_write"}))
        self.assertTrue(spans[0].pinned)
        self.assertFalse(tool_round_spans(msgs)[0].pinned)


# ── 裁剪判据 ─────────────────────────────────────────────────

class TestPlanCompaction(unittest.TestCase):
    def plan(self, msgs, **kw):
        base = dict(
            usage_tokens=10 ** 9,
            target_tokens=0,
            keep_recent_tool_rounds=5,
            keep_recent_turns=15,
            estimator=EST,
        )
        base.update(kw)
        return plan_compaction(msgs, **base)

    def test_删到水位就停而不是全删(self):
        msgs = one_turn(20)
        usage = 11_000
        target = usage - 200                     # 只需要释放 200 → 2 个回合（≈230）
        plan = self.plan(msgs, usage_tokens=usage, target_tokens=target)
        self.assertEqual(plan.dropped_tool_rounds, 2)
        self.assertEqual(plan.removed, (2, 3, 4, 5))
        self.assertGreaterEqual(plan.freed_tokens, 200)
        self.assertLess(plan.freed_tokens, 200 + ROUND_TOKENS)
        self.assertLessEqual(usage - plan.freed_tokens, target, "删够了（可以略超）")
        self.assertGreater(usage - (plan.freed_tokens - ROUND_TOKENS), target,
                           "少删一个回合就不够")

    def test_保留最近K个回合(self):
        msgs = one_turn(4)
        plan = self.plan(msgs, keep_recent_tool_rounds=2)
        self.assertEqual(plan.dropped_tool_rounds, 2)
        self.assertEqual(plan.removed, (2, 3, 4, 5))   # 最旧的两个回合

    def test_候选不够时删多少算多少(self):
        msgs = one_turn(3)
        plan = self.plan(msgs, keep_recent_tool_rounds=1)
        self.assertEqual(plan.dropped_tool_rounds, 2)
        self.assertTrue(all(2 <= i < 6 for i in plan.removed))

    def test_pinned_回合不删(self):
        msgs = one_turn(10, name="todo_write")
        plan = self.plan(msgs, pinned_tools=frozenset({"todo_write"}),
                         keep_recent_tool_rounds=1, keep_recent_turns=2)
        self.assertTrue(plan.is_empty)

    # ── B17：pinned 回合所在的轮不能被**轮级**裁剪丢掉 ──────────
    #
    # L2(a) 的 `r.pinned` 判定管不到 L2(b)：后者原先纯按"位置窗口"切，
    # 会把 `todo_write` 所在的旧轮整个丢掉。下面钉四条：
    #   ① 只丢整轮的路径（`allow_tool_rounds=False`）保护它；
    #   ② 保护的是**轮**而不是"整轮不动" —— 同轮里可丢的回合仍由 L2(a) 清掉；
    #   ③ 手动 `/compact` 的 `force_turns` 路径（水位以下也压）同样保护；
    #   ④ 候选轮全是 pinned → 空计划（调用方据此跳过归档，不白写快照）。

    @staticmethod
    def mixed_turns() -> list[Message]:
        """4 轮：T0 = todo_write 回合 + read_file 回合，T1–T3 纯文本。"""
        return [
            SystemMessage(content="sys"),
            UserMessage(content="t0"),
            AssistantMessage(content=None, tool_calls=[
                ToolCall(id="a0", name="todo_write", arguments={})]),
            ToolMessage(tool_call_id="a0", content="x" * 400),
            AssistantMessage(content=None, tool_calls=[
                ToolCall(id="a1", name="read_file", arguments={})]),
            ToolMessage(tool_call_id="a1", content="y" * 400),
            UserMessage(content="t1"), AssistantMessage(content="ans1"),
            UserMessage(content="t2"), AssistantMessage(content="ans2"),
            UserMessage(content="t3"), AssistantMessage(content="ans3"),
        ]

    def test_pinned_回合所在的轮不被整轮丢掉(self):
        msgs = self.mixed_turns()
        plan = self.plan(msgs, pinned_tools=frozenset({"todo_write"}),
                         keep_recent_turns=1, allow_tool_rounds=False)
        kept, _ = apply_compaction(msgs, plan)
        texts = [m.content for m in kept]
        self.assertIn("t0", texts, "pinned 回合所在的轮保留")
        self.assertNotIn("t1", texts)
        self.assertNotIn("t2", texts, "其余旧轮照丢")
        self.assertIn("t3", texts, "窗口内的轮不动")
        self.assertEqual(plan.dropped_turns, 2)

    def test_同轮里可丢的回合仍被清理(self):
        """保护的是轮，不是"这一轮整个动不得" —— 别把 pinned 做成压缩开关。"""
        msgs = self.mixed_turns()
        plan = self.plan(msgs, pinned_tools=frozenset({"todo_write"}),
                         keep_recent_tool_rounds=0, keep_recent_turns=1)
        kept, _ = apply_compaction(msgs, plan)
        kept_ids = [
            m.tool_call_id for m in kept if isinstance(m, ToolMessage)
        ]
        self.assertEqual(kept_ids, ["a0"],
                         "同轮的 read 回合被 L2(a) 清掉，pinned 回合留下")

    def test_手动路径的_force_turns_同样保护(self):
        """手动 `/compact` 走 `force_turns=True`（不看水位），保护不能漏掉这条路径。"""
        msgs = self.mixed_turns()
        plan = self.plan(msgs, pinned_tools=frozenset({"todo_write"}),
                         usage_tokens=100, target_tokens=1000,   # 水位以下
                         force_turns=True, emptied_rounds_only=True,
                         keep_recent_turns=1)
        kept, _ = apply_compaction(msgs, plan)
        texts = [m.content for m in kept]
        self.assertIn("t0", texts)
        self.assertNotIn("t1", texts)
        self.assertEqual(plan.dropped_turns, 2)

    def test_候选轮全是_pinned_时返回空计划(self):
        msgs: list[Message] = [
            SystemMessage(content="sys"),
            UserMessage(content="t0"),
            AssistantMessage(content=None, tool_calls=[
                ToolCall(id="a0", name="todo_write", arguments={})]),
            ToolMessage(tool_call_id="a0", content="x" * 400),
            UserMessage(content="t1"), AssistantMessage(content="ans1"),
        ]
        plan = self.plan(msgs, pinned_tools=frozenset({"todo_write"}),
                         keep_recent_turns=1, allow_tool_rounds=False)
        self.assertTrue(plan.is_empty, "没有可丢的轮 → 空计划（不归档、不记账）")

    def test_保留的_pinned_轮仍是完整的一轮(self):
        msgs = self.mixed_turns()
        plan = self.plan(msgs, pinned_tools=frozenset({"todo_write"}),
                         keep_recent_turns=1, allow_tool_rounds=False)
        kept, _ = apply_compaction(msgs, plan)
        _, spans = turn_spans(kept)
        self.assertEqual(len(spans), 2, "T0（pinned）+ T3（窗口内）")
        self.assertIsInstance(kept[spans[0][0]], UserMessage, "轮首 user 没被拆掉")

    def test_不完整回合不删(self):
        msgs: list[Message] = [
            SystemMessage(content="sys"),
            UserMessage(content="req"),
            AssistantMessage(content=None, tool_calls=[
                ToolCall(id="a", name="read_file", arguments={}),
                ToolCall(id="b", name="read_file", arguments={}),
            ]),
            ToolMessage(tool_call_id="a", content="x" * 400),
        ]
        plan = self.plan(msgs)
        self.assertTrue(plan.is_empty)

    def test_需要时回退到整轮(self):
        msgs = text_turns(6)
        plan = self.plan(msgs, keep_recent_turns=2)
        self.assertEqual(plan.dropped_turns, 4)
        self.assertEqual(plan.dropped_tool_rounds, 0)
        self.assertEqual(plan.removed, tuple(range(1, 9)))

    def test_禁用工具回合粒度时只删整轮(self):
        msgs = two_turns(6)
        plan = self.plan(msgs, keep_recent_turns=1, allow_tool_rounds=False)
        self.assertEqual(plan.dropped_turns, 1)
        self.assertEqual(plan.dropped_tool_rounds, 0)
        self.assertEqual(min(plan.removed), 1)

    def test_整轮删除覆盖到的回合不重复计数(self):
        msgs = two_turns(6)
        plan = self.plan(msgs, keep_recent_turns=1)
        self.assertEqual(plan.dropped_turns, 1)
        self.assertEqual(plan.dropped_tool_rounds, 0, "整轮删掉的不算成工具回合")

    def test_没超水位就不动(self):
        msgs = one_turn(3)
        plan = self.plan(msgs, usage_tokens=100, target_tokens=1000)
        self.assertTrue(plan.is_empty)
        self.assertEqual(plan.freed_tokens, 0)


class TestEmptiedRoundsOnly(unittest.TestCase):
    """手动 `/compact` 的"尽力"档（W6-T8）：**窗口内**只剩占位符的回合也可以丢。

    为什么值得单钉：这是"手动压缩在短会话里必然 no-op"的解药，
    而它动了自动路径最核心的不变式 —— 窗口内的回合默认受保护。
    所以正反两面都要测：空壳能丢、有真实内容的绝不动。
    """

    def plan(self, msgs, **kw):
        base = dict(
            usage_tokens=100,          # 远低于水位：自动路径什么都不该动
            target_tokens=1000,
            keep_recent_tool_rounds=5,  # 三个回合全在"最近 5 个"窗口内
            keep_recent_turns=15,
            estimator=EST,
        )
        base.update(kw)
        return plan_compaction(msgs, **base)

    def _emptied(self, msgs, *round_indexes):
        """把指定回合的结果换成 L1 占位符（模拟"已经被清成空壳"）。"""
        out = list(msgs)
        for i in round_indexes:
            idx = 3 + i * 2                       # 结果消息的位置：2 = 第一个回合的调用
            tc = out[idx].tool_call_id
            out[idx] = ToolMessage(tool_call_id=tc, content=SNIP_PLACEHOLDER)
        return out

    def test_窗口内空壳回合可以丢(self):
        msgs = self._emptied(one_turn(3), 0, 1)
        self.assertTrue(self.plan(msgs).is_empty, "自动路径不该碰窗口内的回合")
        plan = self.plan(msgs, emptied_rounds_only=True)
        self.assertEqual(plan.removed, (2, 3, 4, 5))
        self.assertEqual(plan.dropped_tool_rounds, 2)

    def test_窗口内还有真实内容的回合不动(self):
        msgs = self._emptied(one_turn(3), 0)      # 只有第 0 个是空壳
        plan = self.plan(msgs, emptied_rounds_only=True)
        self.assertEqual(plan.removed, (2, 3), "只丢空壳那一个")

    def test_pinned的空壳也不丢(self):
        msgs = self._emptied(one_turn(2, name="todo_write"), 0)
        plan = self.plan(msgs, emptied_rounds_only=True,
                         pinned_tools=frozenset({"todo_write"}))
        self.assertTrue(plan.is_empty)

    def test_不完整的空壳不丢(self):
        """缺结果的回合连"空壳"都不算：配对不完整就一律不动（历史不能自相矛盾）。"""
        msgs = [
            SystemMessage(content="sys"),
            UserMessage(content="req"),
            AssistantMessage(content=None, tool_calls=[
                ToolCall(id="a", name="read_file", arguments={}),
                ToolCall(id="b", name="read_file", arguments={}),
            ]),
            ToolMessage(tool_call_id="a", content=SNIP_PLACEHOLDER),
        ]
        self.assertTrue(self.plan(msgs, emptied_rounds_only=True).is_empty)

    def test_混合内容不算空壳(self):
        """一个回合里只要有一条结果还有内容，整条回合就还有信息量。"""
        msgs = [
            SystemMessage(content="sys"),
            UserMessage(content="req"),
            AssistantMessage(content=None, tool_calls=[
                ToolCall(id="a", name="read_file", arguments={}),
                ToolCall(id="b", name="read_file", arguments={}),
            ]),
            ToolMessage(tool_call_id="a", content=SNIP_PLACEHOLDER),
            ToolMessage(tool_call_id="b", content="真实内容"),
        ]
        self.assertTrue(self.plan(msgs, emptied_rounds_only=True).is_empty)


# ── 应用 ─────────────────────────────────────────────────────

class TestApplyCompaction(unittest.TestCase):
    def test_cut_at_指向最靠前的删除点(self):
        msgs: list[Message] = [UserMessage(content=f"m{i}") for i in range(10)]
        kept, cut_at = apply_compaction(msgs, CompactionPlan(removed=(2, 5, 6)))
        self.assertEqual([m.content for m in kept],
                         ["m0", "m1", "m3", "m4", "m7", "m8", "m9"])
        self.assertEqual(cut_at, 2)

    def test_空计划原样返回(self):
        msgs: list[Message] = [UserMessage(content="a")]
        kept, cut_at = apply_compaction(msgs, CompactionPlan())
        self.assertEqual(len(kept), 1)
        self.assertEqual(cut_at, 0)

    def test_应用后工具配对完整(self):
        msgs = one_turn(20)
        plan = plan_compaction(
            msgs, usage_tokens=11_000, target_tokens=10_800,
            keep_recent_tool_rounds=5, keep_recent_turns=15, estimator=EST,
        )
        kept, _ = apply_compaction(msgs, plan)
        called = {tc.id for m in kept if isinstance(m, AssistantMessage) and m.tool_calls
                  for tc in m.tool_calls}
        answered = {m.tool_call_id for m in kept if isinstance(m, ToolMessage)}
        self.assertEqual(called, answered)


class TestBoundaryMessage(unittest.TestCase):
    def test_格式稳定可断言(self):
        m = boundary_message(
            trigger="trigger", dropped_tool_rounds=6, dropped_turns=2, archive_seq=3
        )
        self.assertIsInstance(m, SystemMessage)
        self.assertRegex(
            m.content,
            r"^\[compacted at \d{2}:\d{2}:\d{2} · trigger=trigger · "
            r"dropped 6 tool rounds / 2 turns · snapshot #3\]$",
        )

    def test_不含祈使句(self):
        """标记是陈述事实，不能诱导模型重读（同 SNIP_PLACEHOLDER 的教训）。"""
        m = boundary_message(
            trigger="force", dropped_tool_rounds=1, dropped_turns=0, archive_seq=1
        )
        self.assertNotIn("re-read", m.content)
        self.assertNotIn("please", m.content.lower())


if __name__ == "__main__":
    unittest.main()
