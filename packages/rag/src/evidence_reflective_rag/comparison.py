"""跨片段比较（多跳的一类）：把「哪个季度毛利率最高」这类问题答成可读、可溯源的结论。

抽取式生成器只选「最相关的一句」，不理解「最高/最低」：证据同时含 Q1 29%、Q2 32%、Q3 35% 时，
它可能选中 Q3（碰巧），也可能选中 Q1（主题最相关），且无法说明比较依据。

这里的做法完全确定性、可解释：

1. 识别比较意图（最高/最低/最大/最小…）与「哪个/哪一」这类选择疑问；
2. 在检索到的候选片段上抽「属性 ↔ 数值」对（复用 :mod:`factcheck` 的抽取器）；
3. 只保留属性出现在问题里的那些对，按同一单位分组（百分号与金额不可混比）；
4. 组内比较取极值，把**该值所在的原句**配上 ``[Sx]`` 作为首行结论；
5. 可比项少于 2 个就放弃，交回普通生成流程——宁可答不出，也不要假装比较过。

答案对用户是两行：结论（原文整句）+ 明细（全部候选按序排列，引用统一放行尾）。
明细不能省——只给一个数字，用户无从判断「最高」是怎么得出来的；而且明细里的每个值
仍然来自原文，事实级校验照旧生效，不会因为「可读化」放宽证据要求。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import entities
from .factcheck import extract_facts

#: 触发词：出现这些词才认为用户在要求比较
_SELECTION = re.compile(r"哪个|哪一|哪家|哪年|哪季度|哪一种|哪个季度")
_EXTREMUM = re.compile(r"最高|最低|最大|最小|最多|最少|最贵|最便宜|最强|最弱")
#: 方向
_MIN_WORDS = re.compile(r"最低|最小|最少|最便宜|最弱")
#: 数值单位 -> （基准, 倍率）。百分号单独成一类，不与金额/计数混比。
_UNIT_SCALE = {"万": 1e4, "亿": 1e8, "%": 1.0, "": 1.0}
#: 允许负号：亏损/净流出的差值也要能比较
_UNIT_PATTERN = re.compile(r"^(-?\d+(?:\.\d+)?)(万亿|万|亿|%)?$")

#: 句子切分（与 factcheck 保持一致的粗粒度）
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；])|\n")


@dataclass(frozen=True)
class ComparisonIntent:
    """一次比较请求。属性词不在这里固定，而是「证据里抽到的属性必须出现在问题里」。"""

    direction: str  # "max" | "min"


@dataclass(frozen=True)
class ComparedItem:
    """一个可比较项：值、原句、引用编号、实体标签。"""

    attribute: str
    value: float
    display: str
    sentence: str
    citation: str
    label: str = ""


@dataclass(frozen=True)
class ComparisonResult:
    """比较结果：面向用户的两行答案 + 结构化依据。

    ``answer`` 是给用户看的（结论行 + 明细行），``ranked`` 是给 trace/测试看的。
    """

    answer: str
    winner: ComparedItem
    ranked: tuple[ComparedItem, ...]
    attribute: str = ""
    direction: str = "max"

    @property
    def citation(self) -> str:
        return self.winner.citation

    @property
    def headline(self) -> str:
        """结论行：极值所在的原文整句 + 引用。"""
        return f"{self.winner.sentence} [{self.winner.citation}]"

    @property
    def detail(self) -> str:
        """明细行：全部候选按序排列（不含内嵌引用，引用统一放在行尾）。"""
        order = "从高到低" if self.direction == "max" else "从低到高"
        body = "，".join(_render_item(item) for item in self.ranked)
        label = self.attribute or "候选"
        return f"比较明细（{label}，{order}）：{body}。"

    @property
    def citations(self) -> tuple[str, ...]:
        """明细行覆盖到的全部引用（按排序去重）。"""
        seen: list[str] = []
        for item in self.ranked:
            if item.citation not in seen:
                seen.append(item.citation)
        return tuple(seen)


def detect(question: str) -> ComparisonIntent | None:
    """判断问题是否在要求「跨多个取值做极值比较」。"""
    if not question:
        return None
    direction = detect_direction(question)
    if direction is None:
        return None
    # 「最高」必须配「哪个/哪一」才是挑一项；「最高值是多少」属于普通取值问题
    if not _SELECTION.search(question):
        return None
    return ComparisonIntent(direction=direction)


def detect_direction(text: str) -> str | None:
    """只看极值词判断方向（不做「哪个」检查）。

    多跳问句的前半句（「毛利率最高的季度」）没有「哪个」，但仍是在做极值比较，
    所以单独暴露出来给 :mod:`multihop` 用。
    """
    if not text or not _EXTREMUM.search(text):
        return None
    return "min" if _MIN_WORDS.search(text) else "max"


def parse_value(token: str) -> tuple[float, str] | None:
    """把数值 token 解析成（可比较的数值, 单位桶）。无法解析返回 None。"""
    match = _UNIT_PATTERN.match(token)
    if not match:
        return None
    try:
        number = float(match.group(1))
    except ValueError:
        return None
    unit = match.group(2) or ""
    scale = _UNIT_SCALE.get(unit)
    if scale is None:
        return None
    # 单位桶：百分比自成一体；金额按「元」折算后可以互比（万/亿）
    bucket = "%" if unit == "%" else "currency"
    return number * scale, bucket


def sentences_of(text: str) -> list[str]:
    """按句末标点/换行切句（比较与多跳共用同一口径）。"""
    return [part.strip() for part in _SENTENCE_SPLIT.split(text) if part and part.strip()]


def sentence_containing(sentences: list[str], display: str) -> str | None:
    """找到包含该数值的那句原文——答案是原文整句，不能是拼出来的片段。"""
    for sentence in sentences:
        if display in sentence:
            return sentence
    return None


def _render_item(item: ComparedItem) -> str:
    return f"{item.label} {item.display}" if item.label else item.display


def _labeled_uniquely(ranked: tuple[ComparedItem, ...]) -> bool:
    """标签必须齐全且互不相同，否则明细行反而更难读（「第三季度 35%，第三季度 32%」）。"""
    labels = [item.label for item in ranked]
    return all(labels) and len(set(labels)) == len(labels)


def _strip_labels(ranked: tuple[ComparedItem, ...]) -> tuple[ComparedItem, ...]:
    return tuple(
        ComparedItem(
            attribute=item.attribute,
            value=item.value,
            display=item.display,
            sentence=item.sentence,
            citation=item.citation,
            label="",
        )
        for item in ranked
    )


def _render(winner: ComparedItem, ranked, attribute: str, direction: str) -> str:
    """结论行 + 明细行（明细行末尾挂上它覆盖到的全部引用）。"""
    provisional = ComparisonResult(
        answer="", winner=winner, ranked=ranked, attribute=attribute, direction=direction
    )
    # 引用紧邻书写（"[S1][S2]"）：校验器按句号切句后会把它们并回上一句；
    # 带空格的 「[S1] [S2]「 不是单个」纯引用片段」，会被当成无引用的断言。
    citations = "".join(f"[{citation}]" for citation in provisional.citations)
    return f"{provisional.headline}\n{provisional.detail} {citations}"


def compare_with_direction(
    attribute_scope: str,
    direction: str,
    hits: list,
) -> ComparisonResult | None:
    """按给定方向做极值比较，属性必须出现在 ``attribute_scope`` 里。

    Args:
        attribute_scope: 用于筛属性的文本（通常就是问题；多跳时是前半句）
        direction: ``「max「`` 或 ``」min」``
        hits: ``EvidenceSet.hits``（顺序决定 ``[S1]``… 的编号）

    Returns:
        比较结果；可比项不足或单位不可比时返回 ``None``。
    """
    if not attribute_scope or direction not in {"max", "min"}:
        return None

    # 单位桶 -> 属性 -> 可比较项
    groups: dict[tuple[str, str], list[ComparedItem]] = {}
    for index, hit in enumerate(hits, start=1):
        citation = f"S{index}"
        sentences = sentences_of(hit.text)
        for fact in extract_facts(hit.text):
            if not fact.attribute or fact.attribute not in attribute_scope:
                continue
            parsed = parse_value(fact.value)
            if parsed is None:
                continue
            value, bucket = parsed
            sentence = sentence_containing(sentences, fact.value)
            if not sentence:
                continue
            groups.setdefault((bucket, fact.attribute), []).append(
                ComparedItem(
                    attribute=fact.attribute,
                    value=value,
                    display=fact.value,
                    sentence=sentence,
                    citation=citation,
                    label=entities.label_for(sentence),
                )
            )

    # 选可比项最多的一组（并列时按属性长度取更具体的那个）
    if not groups:
        return None
    _, items = max(groups.items(), key=lambda entry: (len(entry[1]), len(entry[0][1])))
    if len(items) < 2:
        return None

    # 同一句被重复抽到多个数值时去重（保留第一个）
    unique: list[ComparedItem] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        key = (item.sentence, item.display)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    if len(unique) < 2:
        return None

    ranked = tuple(sorted(unique, key=lambda item: item.value, reverse=direction == "max"))
    if not _labeled_uniquely(ranked):
        ranked = _strip_labels(ranked)
    winner = ranked[0]
    return ComparisonResult(
        answer=_render(winner, ranked, winner.attribute, direction),
        winner=winner,
        ranked=ranked,
        attribute=winner.attribute,
        direction=direction,
    )


def find_item(
    pool: Sequence[tuple[int, Any]],
    attribute: str,
    entity: entities.Entity | None,
    *,
    skip_sentence: str = "",
    label: str = "",
    fallback_label: str = "",
) -> ComparedItem | None:
    """在片段池里找「同一实体 + 同一属性」的原句，并构造明细项。

    知识点：这是 **delta（区间比较）与 multihop（两跳追问）的唯一取值点**。
    改造前两处各写一份「遍历片段 → 匹配实体 → 抽事实 → 解析数值 → 构造明细」的
    五层嵌套循环（pylint duplicate-code 报的就是这段），任何一处调整实体匹配或
    数值解析口径，两条推理路径的取值就会悄悄分叉。

    Args:
        pool: ``(引用序号, 片段)`` 列表，引用序号用于生成 ``[S{n}]``
        attribute: 要取的指标（如「营业收入」）
        entity: 期望的实体；``None`` 表示不限制实体
        skip_sentence: 需要跳过的句子（第一跳的结论句，已由结论行覆盖）
        label: 显式指定行标签；为空时退回 ``entities.label_for(sentence)``
        fallback_label: 标签兜底（抽不到实体时用）
    """
    for index, hit in pool:
        for sentence in sentences_of(hit.text):
            if entity is not None and not entities.matches(entity, sentence):
                continue
            if skip_sentence and sentence == skip_sentence:
                continue
            for fact in extract_facts(sentence):
                if fact.attribute != attribute:
                    continue
                parsed = parse_value(fact.value)
                if parsed is None:
                    continue
                value, _ = parsed
                return ComparedItem(
                    attribute=attribute,
                    value=value,
                    display=fact.value,
                    sentence=sentence,
                    citation=f"S{index}",
                    label=label or entities.label_for(sentence) or fallback_label,
                )
    return None


def compare(question: str, hits: list) -> ComparisonResult | None:
    """在候选片段上做极值比较（对外主入口）。"""
    intent = detect(question)
    if intent is None:
        return None
    return compare_with_direction(question, intent.direction, hits)


def describe(result: ComparisonResult) -> str:
    """把比较依据压成一行，写进 trace 供排查（与答案的明细行同源）。"""
    detail = "、".join(f"{_render_item(item)}({item.citation})" for item in result.ranked)
    unit = "percent" if "%" in result.winner.display else "currency"
    return f"compared {len(result.ranked)} candidates on {unit}: {detail}"


__all__ = [
    "ComparedItem",
    "ComparisonIntent",
    "ComparisonResult",
    "compare",
    "compare_with_direction",
    "describe",
    "detect",
    "detect_direction",
    "find_item",
    "parse_value",
    "sentence_containing",
    "sentences_of",
]
