"""两跳问答：先做极值比较定实体，再把该实体的其他属性取出来。

真实提问经常是"链式"的，抽取式生成器一跳解决不了：

    毛利率最高的那个季度，营业收入是多少？

第一跳（比较）：四个季度毛利率 29%/32%/35%/31% -> 第三季度；
第二跳（取值）：把范围锁到"第三季度"，再取它**营业收入**那条原句。

只用一次检索、两条确定性步骤，不额外做"查询改写再检索"：极值所在的片段通常
就在候选里（比较类会加深到 ``comparison_top_k``），第二跳的取值必须来自
"实体匹配的片段 + 实体匹配的句子"，这样不会把第四季度的营收当成第三季度的。

拆解规则刻意保守：

* 前半句有极值词、后半句有"多少/什么"，才认作两跳；
* 后半句指向**多个实体**（"各/每个/所有/各个"）时不拆——那是并列多诉求；
  但指向**多个属性**（"营业收入和净利润分别是多少"）要拆，这是合法的多属性第二跳；
* 前半句出现两个极值（"毛利率最高、净利润最低的那个季度"）时不拆：一句里挑了两次，
  谁赢谁输没有唯一答案；
* 两跳中任一步凑不齐证据就放弃（``answer=None``），由调用方拒答，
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
#: 后半句指向多个实体（"各季度营业收入分别是多少"）：并列诉求，不是第二跳
_MULTI_ENTITY = re.compile(r"各|每个|所有|各个|每一个")
#: 子句分隔
_CLAUSE_SPLIT = re.compile(r"[，,；;]")
#: 极值词（前半句里出现两个就说明在同时问两件事）
_EXTREMUM = re.compile(r"最高|最低|最大|最小|最多|最少|最贵|最便宜|最强|最弱")

#: 实体别名：Q3 / 第3季度 / 三季度 / 三季 -> Q3；2025年 -> 2025
_QUARTER_TOKEN = re.compile(r"[Qq]\s*([1-4])|第?\s*([一二三四1-4])\s*季(?:度)?")
_YEAR_TOKEN = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)\s*(?:年度|年)?")
_CN_DIGIT = {"一": "1", "二": "2", "三": "3", "四": "4"}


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
    """两跳结果。

    ``answer`` 为空表示第二跳没走完：可能缺某个属性的证据，也可能第二跳的时间
    与第一跳实体冲突。``reason`` 说明具体是哪一种，写进 trace 供排查。
    """

    answer: str | None
    first: ComparisonResult
    values: tuple[ComparedItem, ...] = ()
    missing: tuple[str, ...] = ()
    reason: str = ""

    @property
    def winner(self) -> ComparedItem:
        return self.first.winner

    @property
    def second(self) -> ComparedItem | None:
        return self.values[0] if self.values else None


def entity_tokens(text: str) -> list[str]:
    """抽取并规范化实体 token（季度 ``Q3``、年份 ``2025``），按出现位置排序。

    别名必须归一：同一个季度在文档里可能写成 "第三季度"、"Q3"、"3季度"，
    逐字匹配会在第二跳漏掉正确片段。
    """
    if not text:
        return []
    found: list[tuple[int, str]] = []
    for match in _QUARTER_TOKEN.finditer(text):
        number = match.group(1) or _CN_DIGIT.get(match.group(2) or "", match.group(2) or "")
        if number:
            found.append((match.start(), f"Q{number}"))
    for match in _YEAR_TOKEN.finditer(text):
        found.append((match.start(), match.group(1)))
    found.sort(key=lambda item: item[0])
    return [token for _, token in found]


def _primary_entity(winner: ComparedItem) -> tuple[str, str] | None:
    """胜出实体的匹配键：``("Q", "Q3")`` / ``("Y", "2025")`` / ``("L", 标签字面)``。

    季度优先于年份——同一个片段里既有年份又有季度时，季度才是"哪个季度"的答案。
    """
    tokens = entity_tokens(winner.sentence) or entity_tokens(winner.label)
    for token in tokens:
        if token.startswith("Q"):
            return ("Q", token)
    if tokens:
        return ("Y", tokens[0])
    if winner.label:
        return ("L", winner.label)
    return None


def _matches_entity(text: str, key: tuple[str, str]) -> bool:
    kind, token = key
    if kind == "L":
        return token in (text or "")
    return token in entity_tokens(text)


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
        if len(_EXTREMUM.findall(head)) > 1:
            # "毛利率最高、净利润最低的那个季度"：一句里挑了两次，没有唯一答案
            continue
        if not _ASK.search(tail) or _ASK.search(head):
            continue
        if _MULTI_ENTITY.search(tail):
            # "各季度营业收入分别是多少"是并列实体，交给多句合成
            continue
        return MultiHopPlan(
            question=text,
            comparison_scope=head,
            followup=tail,
            direction=direction,
        )
    return None


def ambiguous(question: str) -> str | None:
    """一句里同时挑了多个极值（"毛利率最高、净利润最低的那个季度"）。

    这类问题没有唯一答案：按毛利率挑是第三季度，按净利润挑也是第三季度只是巧合，
    换个数据就分叉了。与其让抽取式生成器"挑一条最相关的句子"冒充回答，
    不如明确拒答——返回的字符串就是写进失败报告的原因。
    """
    extrema = _EXTREMUM.findall(question or "")
    if len(extrema) >= 2:
        return (
            f"the question asks for {len(extrema)} extremes at once "
            f"({', '.join(extrema)}); ask them one at a time"
        )
    return None


def _time_conflict(followup: str, winner: ComparedItem) -> str | None:
    """第二跳显式写了别的时间（"2024年的营业收入"）时，不能拿胜出实体的值顶上去。"""
    followup_tokens = entity_tokens(followup)
    if not followup_tokens:
        return None
    winner_tokens = entity_tokens(winner.sentence) or entity_tokens(winner.label)

    for kind in ("Q", "Y"):
        asked = [token for token in followup_tokens if _is_kind(token, kind)]
        if not asked:
            continue
        own = [token for token in winner_tokens if _is_kind(token, kind)]
        if own and asked[0] not in own:
            return f"the follow-up asks for {asked[0]} but the winning entity is {' '.join(own)}"
    return None


def _is_kind(token: str, kind: str) -> bool:
    return token.startswith("Q") if kind == "Q" else token.isdigit()


def _requested_attributes(followup: str, pool: list[tuple[int, object]]) -> list[str]:
    """第二跳要取哪些属性：证据里抽到的属性词必须出现在后半句里。

    多属性（"营业收入和净利润分别是多少"）按**用户提问顺序**返回，
    去重且只保留第一次出现的位置，保证答案行序稳定。
    """
    found: dict[str, int] = {}
    for _, hit in pool:
        for sentence in comparison.sentences_of(hit.text):
            for fact in extract_facts(sentence):
                attribute = fact.attribute
                if not attribute or attribute in found:
                    continue
                position = followup.find(attribute)
                if position < 0:
                    continue
                found[attribute] = position
    return [attribute for attribute, _ in sorted(found.items(), key=lambda item: item[1])]


def _pool(hits: list, winner: ComparedItem, winner_citation: str) -> list[tuple[int, object]]:
    """第二跳的片段池：实体匹配的片段优先，胜出片段永远在内。"""
    indexed = list(enumerate(hits, start=1))
    key = _primary_entity(winner)
    matched = [(index, hit) for index, hit in indexed if key and _matches_entity(hit.text, key)]
    if not matched:
        # 实体抽不出来（或没有任何片段带这个实体）：只能读第一跳命中的那一个
        matched = [
            (index, hit) for index, hit in indexed if f"S{index}" == winner_citation
        ] or indexed[:1]

    winner_index = next(
        (index for index, _ in indexed if f"S{index}" == winner_citation),
        0,
    )
    matched.sort(key=lambda item: (item[0] != winner_index, item[0]))
    if winner_index and all(index != winner_index for index, _ in matched):
        matched.insert(0, indexed[winner_index - 1])
    return matched


def resolve(plan: MultiHopPlan, hits: list) -> MultiHopResult | None:
    """执行两跳；第一跳凑不齐可比项时返回 ``None``。

    Returns:
        ``MultiHopResult``：``answer`` 为 ``None`` 时 ``reason``/``missing`` 说明原因。
    """
    first = comparison.compare_with_direction(plan.comparison_scope, plan.direction, hits)
    if first is None:
        return None
    winner = first.winner

    conflict = _time_conflict(plan.followup, winner)
    if conflict is not None:
        return MultiHopResult(answer=None, first=first, reason=conflict)

    pool = _pool(hits, winner, winner.citation)
    key = _primary_entity(winner)
    # 属性清单要看**全部证据**，取值只看实体匹配的片段：
    # 否则"该季度没有这个指标"会被误报成"问题里没提到任何指标"。
    requested = _requested_attributes(plan.followup, list(enumerate(hits, start=1)))
    if not requested:
        return MultiHopResult(
            answer=None,
            first=first,
            # 把原话带进 reason：不然"证据不足"里看不出到底要查什么
            reason=(
                f"the follow-up ({plan.followup!r}) does not name any attribute "
                "found in the evidence"
            ),
        )

    values: list[ComparedItem] = []
    missing: list[str] = []
    for attribute in requested:
        # 第一跳那句话本身就答到了这个属性（"毛利率最高的季度，毛利率是多少"）
        if attribute in winner.sentence:
            continue
        item = _find_value(attribute, pool, key, winner)
        if item is None:
            missing.append(attribute)
        else:
            values.append(item)

    if missing:
        return MultiHopResult(
            answer=None,
            first=first,
            values=tuple(values),
            missing=tuple(missing),
            reason=f"no evidence for {', '.join(missing)} on {winner.label or 'the winning chunk'}",
        )

    lines = [first.headline]
    for item in values:
        line = f"{item.sentence} [{item.citation}]"
        if line not in lines:
            lines.append(line)
    return MultiHopResult(answer="\n".join(lines), first=first, values=tuple(values))


def _find_value(
    attribute: str,
    pool: list[tuple[int, object]],
    key: tuple[str, str] | None,
    winner: ComparedItem,
) -> ComparedItem | None:
    """在片段池里找"同一实体 + 同一属性"的那句原句。"""
    for index, hit in pool:
        for sentence in comparison.sentences_of(hit.text):
            if key and not _matches_entity(sentence, key):
                continue
            if sentence == winner.sentence and attribute in winner.sentence:
                # 就是第一跳那句：已经由结论行覆盖
                continue
            for fact in extract_facts(sentence):
                if fact.attribute != attribute:
                    continue
                parsed = comparison.parse_value(fact.value)
                if parsed is None:
                    continue
                value, _ = parsed
                return ComparedItem(
                    attribute=attribute,
                    value=value,
                    display=fact.value,
                    sentence=sentence,
                    citation=f"S{index}",
                    label=winner.label,
                )
    return None


def describe(result: MultiHopResult) -> str:
    """一行依据，写进 trace。"""
    hop1 = comparison.describe(result.first)
    if result.answer is None:
        return f"{hop1} | hop2: {result.reason}"
    if not result.values:
        return f"{hop1} | hop2: answered by the winning sentence itself"
    detail = "、".join(
        f"{item.attribute}={item.display}({item.citation})" for item in result.values
    )
    return f"{hop1} | hop2: {detail} on {result.winner.label or 'winner chunk'}"


__all__ = [
    "MultiHopPlan",
    "MultiHopResult",
    "ambiguous",
    "describe",
    "detect",
    "entity_tokens",
    "resolve",
]
