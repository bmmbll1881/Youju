"""两跳问答：先做极值比较定实体，再把该实体的另一个属性取出来。

真实提问经常是"链式"的，抽取式生成器一跳解决不了：

    毛利率最高的那个季度，营业收入是多少？

第一跳（比较）：四个季度毛利率 29%/32%/35%/31% -> 第三季度；
第二跳（取值）：把范围锁到"第三季度"，再取它**营业收入**那条原句。

只用一次检索、两条确定性步骤，不额外做"查询改写再检索"：极值所在的片段通常
就在候选里（比较类会加深到 ``comparison_top_k``），第二跳的取值必须来自
"标签匹配的片段 + 标签匹配的句子"，这样不会把第四季度的营收当成第三季度的。

拆解规则刻意保守：

* 前半句有极值词、后半句有"多少/什么"，才认作两跳；
* 后半句带"各/分别/都/每个"时**不拆**——那是并列多诉求，不是第二跳；
* 两跳中任一步凑不齐证据就放弃（返回 ``None``），由调用方拒答，
  绝不退回"挑个最相关的句子"，那会把某一个季度的数字冒充成答案。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import comparison
from .comparison import ComparedItem, ComparisonResult
from .factcheck import extract_facts

#: 后半句的"取值"信号
_ASK = re.compile(r"是多少|为多少|多少|是什么|什么")
#: 并列多诉求（"各季度营业收入分别是多少"）不是两跳
_MULTI = re.compile(r"各|分别|都|每个|所有|以及")
#: 子句分隔
_CLAUSE_SPLIT = re.compile(r"[，,；;]")


@dataclass(frozen=True)
class MultiHopPlan:
    """一条两跳问句的拆解结果。"""

    question: str
    #: 第一跳：属性必须出现在这段文本里
    comparison_scope: str
    #: 第二跳：要取的属性必须出现在这段文本里
    followup: str
    direction: str


@dataclass(frozen=True)
class MultiHopResult:
    """两跳结果：``answer`` 为空表示第二跳没找到证据。"""

    answer: str | None
    first: ComparisonResult
    second: ComparedItem | None

    @property
    def winner(self) -> ComparedItem:
        return self.first.winner


def _candidates(text: str):
    """可能的（前半句, 后半句）切法，从粗到细。"""
    parts = [part.strip() for part in _CLAUSE_SPLIT.split(text) if part.strip()]
    for index in range(1, len(parts)):
        yield "，".join(parts[:index]), "，".join(parts[index:])
    # 没有逗号时（"毛利率最高的季度营业收入是多少"）按最后一个"的"切
    cut = text.rfind("的")
    if cut > 0:
        yield text[:cut], text[cut + 1 :]


def detect(question: str) -> MultiHopPlan | None:
    """识别两跳问句；不是两跳返回 ``None``。"""
    text = (question or "").strip().rstrip("？?。！! ")
    if not text:
        return None
    direction = comparison.detect_direction(text)
    if direction is None:
        return None
    for head, tail in _candidates(text):
        if not head or not tail:
            continue
        if comparison.detect_direction(head) is None:
            continue
        if not _ASK.search(tail) or _ASK.search(head):
            continue
        if _MULTI.search(tail):
            # "各季度营业收入分别是多少"是并列诉求，交给多句合成，不做第二跳
            continue
        return MultiHopPlan(
            question=text,
            comparison_scope=head,
            followup=tail,
            direction=direction,
        )
    return None


def _follow_up(
    followup: str,
    label: str,
    winner_citation: str,
    hits: list,
) -> ComparedItem | None:
    """在"标签匹配的片段"里取第二跳的属性值。

    标签缺失时只认第一跳命中的那个片段——否则无法保证取到的是同一个实体。
    """
    pool = list(enumerate(hits, start=1))
    if label:
        pool = [(index, hit) for index, hit in pool if label in hit.text]
    else:
        winner_index = int(winner_citation[1:]) - 1
        pool = [(index, hit) for index, hit in pool if index - 1 == winner_index]

    for index, hit in pool:
        for sentence in comparison.sentences_of(hit.text):
            if label and label not in sentence:
                continue
            for fact in extract_facts(sentence):
                if not fact.attribute or fact.attribute not in followup:
                    continue
                parsed = comparison.parse_value(fact.value)
                if parsed is None:
                    continue
                value, _ = parsed
                return ComparedItem(
                    attribute=fact.attribute,
                    value=value,
                    display=fact.value,
                    sentence=sentence,
                    citation=f"S{index}",
                    label=label,
                )
    return None


def resolve(plan: MultiHopPlan, hits: list) -> MultiHopResult | None:
    """执行两跳；第一跳凑不齐可比项时返回 ``None``。"""
    first = comparison.compare_with_direction(plan.comparison_scope, plan.direction, hits)
    if first is None:
        return None
    second = _follow_up(plan.followup, first.winner.label, first.winner.citation, hits)
    if second is None:
        return MultiHopResult(answer=None, first=first, second=None)
    if second.sentence == first.winner.sentence:
        # 两跳落在同一句（问的就是被比较的那个属性），一行结论已经够了
        return MultiHopResult(answer=first.headline, first=first, second=second)
    answer = f"{first.headline}\n{second.sentence} [{second.citation}]"
    return MultiHopResult(answer=answer, first=first, second=second)


def describe(result: MultiHopResult) -> str:
    """一行依据，写进 trace。"""
    hop1 = comparison.describe(result.first)
    if result.second is None:
        return f"{hop1} | hop2: no evidence for the follow-up attribute"
    return (
        f"{hop1} | hop2: {result.second.attribute}={result.second.display}"
        f"({result.second.citation}) on {result.winner.label or 'winner chunk'}"
    )


__all__ = ["MultiHopPlan", "MultiHopResult", "describe", "detect", "resolve"]
