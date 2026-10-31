"""跨片段比较（多跳的一类）：把"哪个季度毛利率最高"这类问题答成一句可溯源的原句。

为什么需要单独一层：抽取式生成器只会"挑最相关的整句"，它不理解"最高/最低"。
证据里同时有 Q1 29%、Q2 32%、Q3 35% 时，它可能挑到 Q3（碰巧），也可能挑到 Q1（主题最相关），
而且**无法解释比较依据**。

这里的做法完全确定性、可解释：

1. 识别比较意图（最高/最低/最大/最小…）与"哪个/哪一"这类选择疑问；
2. 在检索到的候选片段上抽"属性 ↔ 数值"对（复用 :mod:`factcheck` 的抽取器）；
3. 只保留属性出现在问题里的那些对，按同一单位分组（百分号与金额不可混比）；
4. 组内比较取极值，把**该值所在的原句**配上 ``[Sx]`` 作为答案；
5. 可比项少于 2 个就放弃，交回普通生成流程——宁可答不出，也不要假装比较过。

答案仍然由原文整句构成，因此引用校验与事实级数字校验都照常生效。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .factcheck import extract_facts

#: 触发词：出现这些词才认为用户在要求比较
_SELECTION = re.compile(r"哪个|哪一|哪家|哪年|哪季度|哪一种|哪个季度")
_EXTREMUM = re.compile(r"最高|最低|最大|最小|最多|最少|最贵|最便宜|最强|最弱")
#: 方向
_MIN_WORDS = re.compile(r"最低|最小|最少|最便宜|最弱")
#: 数值单位 -> （基准, 倍率）。百分号单独成一类，不与金额/计数混比。
_UNIT_SCALE = {"万": 1e4, "亿": 1e8, "%": 1.0, "": 1.0}
_UNIT_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)(万亿|万|亿|%)?$")

#: 句子切分（与 factcheck 保持一致的粗粒度）
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；])|\n")


@dataclass(frozen=True)
class ComparisonIntent:
    """一次比较请求。属性词不在这里固定，而是"证据里抽到的属性必须出现在问题里"。"""

    direction: str  # "max" | "min"


@dataclass(frozen=True)
class ComparedItem:
    """一个可比较项：值、原句、引用编号。"""

    attribute: str
    value: float
    display: str
    sentence: str
    citation: str


@dataclass(frozen=True)
class ComparisonResult:
    """比较结果：答案句 + 依据（依据写进 trace，不塞进答案）。"""

    answer: str
    winner: ComparedItem
    ranked: tuple[ComparedItem, ...]

    @property
    def citation(self) -> str:
        return self.winner.citation


def detect(question: str) -> ComparisonIntent | None:
    """判断问题是否在要求"跨多个取值做极值比较"。"""
    if not question:
        return None
    if not _EXTREMUM.search(question):
        return None
    # "最高"必须配"哪个/哪一"才是挑一项；"最高值是多少"属于普通取值问题
    if not _SELECTION.search(question):
        return None
    return ComparisonIntent(direction="min" if _MIN_WORDS.search(question) else "max")


def _parse_value(token: str) -> tuple[float, str] | None:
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
    # 单位桶：百分比自成一体；金额按"元"折算后可以互比（万/亿）
    bucket = "%" if unit == "%" else "currency"
    return number * scale, bucket


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text) if part and part.strip()]


def _sentence_for(sentences: list[str], display: str) -> str | None:
    """找到包含该数值的那句原文。"""
    for sentence in sentences:
        if display in sentence:
            return sentence
    return None


def compare(question: str, hits: list) -> ComparisonResult | None:
    """在候选片段上做极值比较。

    Args:
        question: 用户问题
        hits: ``EvidenceSet.hits``（顺序决定 ``[S1]``… 的编号）

    Returns:
        比较结果；不可比（无触发词、可比项不足、单位不一致）时返回 ``None``。
    """
    intent = detect(question)
    if intent is None:
        return None

    # 单位桶 -> 属性 -> 可比较项
    groups: dict[tuple[str, str], list[ComparedItem]] = {}
    for index, hit in enumerate(hits, start=1):
        citation = f"S{index}"
        sentences = _sentences(hit.text)
        for fact in extract_facts(hit.text):
            if not fact.attribute or fact.attribute not in question:
                continue
            parsed = _parse_value(fact.value)
            if parsed is None:
                continue
            value, bucket = parsed
            sentence = _sentence_for(sentences, fact.value)
            if not sentence:
                continue
            groups.setdefault((bucket, fact.attribute), []).append(
                ComparedItem(
                    attribute=fact.attribute,
                    value=value,
                    display=fact.value,
                    sentence=sentence,
                    citation=citation,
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

    ranked = sorted(unique, key=lambda item: item.value, reverse=intent.direction == "max")
    winner = ranked[0]
    return ComparisonResult(
        answer=f"{winner.sentence} [{winner.citation}]",
        winner=winner,
        ranked=tuple(ranked),
    )


def describe(result: ComparisonResult) -> str:
    """把比较依据压成一行，写进 trace 供排查（不放进答案）。"""
    detail = "、".join(f"{item.display}({item.citation})" for item in result.ranked)
    unit = "percent" if "%" in result.winner.display else "currency"
    return f"compared {len(result.ranked)} candidates on {unit}: {detail}"


__all__ = [
    "ComparedItem",
    "ComparisonIntent",
    "ComparisonResult",
    "compare",
    "describe",
    "detect",
]
