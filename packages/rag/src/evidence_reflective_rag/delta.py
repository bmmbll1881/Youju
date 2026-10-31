"""区间比较：把「A 比 B 增长多少」算成差值 + 百分比，并且能被独立重算。

为什么单独一层：这不是"找一句话"，而是**算术**。抽取式生成器只会挑一句最相关的原句，
它给不出差值；而差值又不存在于任何原文里——所以生成与校验必须成对设计：

* 生成：两条原句（各自带引用）+ 一行计算结论；
* 校验：计算结论**不走字面匹配**，而是从引用片段里重新取两个值、重新算一遍，
  对不上就判 ``verification_failed``（见 :func:`verify_line`）。

边界一次说清，宁可拒答也不给一个"看起来对"的数：

============================  ==================================================
情况                          处理
============================  ==================================================
基期（B）为零                  不给百分比，注记「基期为零」
基期（B）为负                  不给百分比，注记「基期为负」（负基期的"增长率"没有公认语义）
两期相等                       输出「持平，差值为零」
指标单位不同（% vs 金额）       拒答：百分比与金额不可相减
A 与 B 是同一个实体            拒答：自己减自己没有意义
问题里出现多个指标              拒答：不确定要算哪个
任一侧取不到值                 拒答：并指出缺哪一侧
============================  ==================================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import comparison, entities
from .comparison import ComparedItem
from .factcheck import extract_facts

#: "比 / 较 / 相比 / 对比"——没有比较词就不是区间比较
_COMPARATOR = re.compile(r"比|较|相比|对比")
#: 增减方向词（也接受"高/低/多/少"，"A 比 B 高多少"同样要求差值）
#: 注意"多少"里的 多/少 不是增减词，必须排除——否则"…营业收入是多少"会被当成区间比较
_GROWTH = re.compile(r"增长|增加|上升|提高|扩大|下降|减少|降低|收窄|缩小|高|低|多(?!少)|(?<!多)少")
#: 取值意图
_ASK = re.compile(r"多少|几|百分|幅度|率|差")

#: 计算结论的尾部：``较B增长10万元，增幅11.11%`` / ``较B持平`` / ``…（基期为零，不计增幅）``
_TAIL = re.compile(
    r"(?P<right>.+?)"
    r"(?P<verb>增长|下降|增加|减少|上升|提高|降低)"
    r"(?P<diff>\d+(?:\.\d+)?)"
    r"(?P<unit>万亿元|亿元|万元|个百分点|万亿|万|亿|元|%)"
    r"(?:，(?P<kind>相对增幅|相对降幅|增幅|降幅)(?P<pct>\d+(?:\.\d+)?)%)?"
    r"(?:（(?P<note>[^）]*)）)?"
    r"。?$"
)

#: 单位 -> 倍率（用于把"10万元"折回与证据可比的基础数值）
_UNIT_SCALE = {
    "万亿元": 1e12,
    "亿元": 1e8,
    "万元": 1e4,
    "万亿": 1e12,
    "亿": 1e8,
    "万": 1e4,
    "元": 1.0,
    "个百分点": 1.0,
    "%": 1.0,
}
_PCT_ROUNDING_TOLERANCE = 0.02


@dataclass(frozen=True)
class DeltaPlan:
    """一次区间比较请求：``left`` 是"比"之前的那个，``right`` 是基期。"""

    question: str
    left: entities.Entity
    right: entities.Entity


@dataclass(frozen=True)
class DeltaResult:
    """区间比较结果：两条来源 + 一行计算结论。"""

    attribute: str
    left: ComparedItem
    right: ComparedItem
    diff: float
    pct: float | None
    direction: str
    note: str = ""
    bucket: str = "currency"

    @property
    def diff_text(self) -> str:
        """差值只报绝对量：方向由"增长/下降"这个词表达，不要写成"下降 -10 万元"。"""
        unit, scale = _display_unit(self.left.display)
        return f"{_format_number(abs(self.diff) / scale)}{unit}"

    @property
    def pct_text(self) -> str:
        if self.pct is None:
            return ""
        return f"{'相对' if self.bucket == '%' else ''}{'增幅' if self.direction == '增长' else '降幅'}{self.pct:.2f}%"

    def source_lines(self) -> list[str]:
        lines = [
            f"{self.left.sentence} [{self.left.citation}]",
            f"{self.right.sentence} [{self.right.citation}]",
        ]
        # 两条来源可能落在同一个片段：去重，避免出现「同一句两遍」
        unique: list[str] = []
        for line in lines:
            if line not in unique:
                unique.append(line)
        return unique

    def derived_line(self) -> str:
        head = f"{self.left.label or self.left.citation}{self.attribute}较{self.right.label or self.right.citation}"
        if self.direction == "持平":
            return f"{head}持平，差值为零。"
        if self.pct is None:
            return f"{head}{self.direction}{self.diff_text}（{self.note}，不计增幅）。"
        return f"{head}{self.direction}{self.diff_text}，{self.pct_text}。"

    def citations(self) -> tuple[str, ...]:
        seen: list[str] = []
        for item in (self.left, self.right):
            if item.citation not in seen:
                seen.append(item.citation)
        return tuple(seen)

    def answer(self) -> str:
        refs = "".join(f"[{citation}]" for citation in self.citations())
        return "\n".join([*self.source_lines(), f"{self.derived_line()} {refs}"])


@dataclass(frozen=True)
class DeltaOutcome:
    """``result`` 为空表示算不出来，``reason`` 说明卡在哪一步。"""

    result: DeltaResult | None
    reason: str = ""

    @property
    def answer(self) -> str | None:
        return self.result.answer() if self.result is not None else None

    def derived_lines(self) -> list[str]:
        return [self.result.derived_line()] if self.result is not None else []


def _format_number(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(round(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _display_unit(display: str) -> tuple[str, float]:
    """从数值写法推断展示单位与倍率：``100万`` -> (``万元``, 1e4)。"""
    if display.endswith("%"):
        return "个百分点", 1.0
    for suffix in ("万亿", "亿", "万"):
        if display.endswith(suffix):
            return f"{suffix}元", _UNIT_SCALE[suffix]
    return "元", 1.0


def _select_pair(found: list[entities.Entity]) -> tuple[entities.Entity, entities.Entity] | None:
    """挑出"要比的那两个实体"。

    按季度 > 产品 > 机构 > 年份找**同一类恰好两个**的实体：一句话里往往还带着年份
    （"2025年第三季度比第二季度增长多少"），年份是上下文而不是比较对象。
    """
    for kind in (entities.QUARTER, entities.PRODUCT, entities.ORG, entities.YEAR):
        raw = [entity for entity in found if entity.kind == kind]
        candidates: list[entities.Entity] = []
        for entity in raw:
            if any(entity.canonical == item.canonical for item in candidates):
                continue
            candidates.append(entity)
        if len(candidates) == 2:
            return candidates[0], candidates[1]
        if len(candidates) == 1 and len(raw) >= 2:
            # "第三季度比第三季度"：两侧是同一个实体。照样返回，让 compute 给出明确拒绝理由
            return raw[0], raw[1]
        if len(candidates) > 2:
            return None
    return None


def detect(question: str) -> DeltaPlan | None:
    """识别区间比较问句；不是就返回 ``None``。"""
    text = (question or "").strip().rstrip("？?。！! ")
    if not text:
        return None
    if not _COMPARATOR.search(text) or not _GROWTH.search(text) or not _ASK.search(text):
        return None
    pair = _select_pair(entities.extract(text))
    if pair is None:
        return None
    return DeltaPlan(question=text, left=pair[0], right=pair[1])


def _attribute_in(question: str, hits: list) -> list[str]:
    """问题里点名的指标（来自证据里真实出现过的属性词），按长度降序。"""
    found: set[str] = set()
    for hit in hits:
        for fact in extract_facts(hit.text):
            if fact.attribute and fact.attribute in question:
                found.add(fact.attribute)
    return sorted(found, key=len, reverse=True)


def _item_for(
    entity: entities.Entity,
    attribute: str,
    hits: list,
) -> ComparedItem | None:
    """找到"这个实体 + 这个指标"的原句。"""
    for index, hit in enumerate(hits, start=1):
        for sentence in comparison.sentences_of(hit.text):
            if not entities.matches(entity, sentence):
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
                    label=entities.label_for(sentence) or entity.text,
                )
    return None


def compute(plan: DeltaPlan, hits: list) -> DeltaOutcome:
    """执行区间比较。"""
    attributes = _attribute_in(plan.question, hits)
    if not attributes:
        return DeltaOutcome(None, "the question does not name any attribute found in the evidence")
    if len(attributes) > 1:
        return DeltaOutcome(
            None,
            f"the question names several attributes ({', '.join(attributes)}); ask one at a time",
        )
    attribute = attributes[0]

    if entities.core(plan.left.text) == entities.core(plan.right.text):
        return DeltaOutcome(None, "the two sides of the comparison are the same entity")

    left = _item_for(plan.left, attribute, hits)
    right = _item_for(plan.right, attribute, hits)
    missing = [
        entity.text for entity, item in ((plan.left, left), (plan.right, right)) if item is None
    ]
    if missing:
        return DeltaOutcome(None, f"no evidence for {attribute} on {', '.join(missing)}")

    return _outcome(left, right, attribute)


def _outcome(left: ComparedItem, right: ComparedItem, attribute: str) -> DeltaOutcome:
    """拿到的两个原句 -> 差值/方向/百分比（区间比较与排名比较共用）。"""
    left_value, left_bucket = comparison.parse_value(left.display) or (None, None)
    right_value, right_bucket = comparison.parse_value(right.display) or (None, None)
    if left_value is None or right_value is None:
        return DeltaOutcome(None, f"cannot parse the values of {attribute}")
    if left_bucket != right_bucket:
        return DeltaOutcome(
            None,
            f"cannot compare {left.display} with {right.display}: different units",
        )

    diff = left_value - right_value
    if abs(diff) < 1e-9:
        direction, pct, note = "持平", None, ""
    elif diff > 0:
        direction = "增长"
    else:
        direction = "下降"

    if abs(diff) >= 1e-9:
        if right_value == 0:
            pct, note = None, "基期为零"
        elif right_value < 0:
            # 负基期上算"增长率"没有公认口径：50 万对 -100 万，增长率是 -150% 还是 +150%？
            pct, note = None, "基期为负"
        else:
            pct, note = round(abs(diff) / abs(right_value) * 100, 2), ""

    return DeltaOutcome(
        DeltaResult(
            attribute=attribute,
            left=left,
            right=right,
            diff=diff,
            pct=pct,
            direction=direction,
            note=note,
            bucket=left_bucket or "currency",
        )
    )


#: "比第二名/次高/第二高…"——比较对象是**排名**而不是一个写出来的实体
_RANK_SECOND = re.compile(r"第二名|第二高|第二低|次高|次低|排名第二|第二位|亚军")


@dataclass(frozen=True)
class RankDeltaPlan:
    """排名区间比较：第一名 vs 第二名（同一次比较的前两名）。"""

    question: str
    direction: str


def detect_rank(question: str) -> RankDeltaPlan | None:
    """识别「X 最高的那个实体比第二名高多少」这类排名比较。

    只在问句**没有点名具体实体**时才认：如果"比"的左侧已经写明了实体
    （"第三季度比第二名…"），那要么是普通区间比较，要么本身就有歧义，
    交给确定性检测器各自判断，这里不抢。
    """
    text = (question or "").strip().rstrip("？?。！! ")
    if not text:
        return None
    if not _RANK_SECOND.search(text) or not _COMPARATOR.search(text) or not _ASK.search(text):
        return None
    direction = comparison.detect_direction(text)
    if direction is None:
        return None
    if any(
        entity.kind in {entities.QUARTER, entities.YEAR, entities.PRODUCT, entities.ORG}
        for entity in entities.extract(text)
    ):
        return None
    return RankDeltaPlan(question=text, direction=direction)


def compute_ranked(plan: RankDeltaPlan, hits: list) -> DeltaOutcome:
    """第一名 vs 第二名：排序交给比较器，算术交给 :func:`_outcome`。"""
    result = comparison.compare_with_direction(plan.question, plan.direction, hits)
    if result is None or len(result.ranked) < 2:
        return DeltaOutcome(
            None,
            "fewer than two comparable values were retrieved for the ranking",
        )
    return _outcome(result.ranked[0], result.ranked[1], result.attribute)


def is_interval(question: str) -> bool:
    """这句话是不是区间比较（含排名比较）。只做识别，不算数——给检索深度用。"""
    return detect_rank(question) is not None or detect(question) is not None


def resolve(question: str, hits: list) -> tuple[str, DeltaOutcome] | None:
    """区间比较的统一入口：先试排名比较（更具体），再试普通区间比较。

    Returns:
        ``(kind, outcome)``；``kind`` 是 ``"rank"`` 或 ``"pair"``。
        不是区间比较问句返回 ``None``。
    """
    rank_plan = detect_rank(question)
    if rank_plan is not None:
        return "rank", compute_ranked(rank_plan, hits)
    plan = detect(question)
    if plan is not None:
        return "pair", compute(plan, hits)
    return None


@dataclass(frozen=True)
class ParsedDelta:
    """从计算结论里解析出的结构（校验用）。"""

    left_text: str
    right_text: str
    attribute: str
    direction: str
    diff_text: str = ""
    diff: float | None = None
    pct: float | None = None
    note: str = ""
    standing: bool = False


def parse_line(sentence: str, attribute: str) -> ParsedDelta | None:
    """把计算结论行解析成结构；不是这个格式返回 ``None``。"""
    position = sentence.find(attribute)
    if position <= 0:
        return None
    left_text = sentence[:position]
    rest = sentence[position + len(attribute) :]
    if rest[:1] not in {"较", "与"}:
        return None
    rest = rest[1:]

    if "持平" in rest:
        right_text = rest.split("持平")[0]
        return ParsedDelta(
            left_text=left_text,
            right_text=right_text,
            attribute=attribute,
            direction="持平",
            standing=True,
        )

    match = _TAIL.match(rest)
    if not match:
        return None
    unit = match.group("unit")
    scale = _UNIT_SCALE.get(unit)
    if scale is None:
        return None
    pct_text = match.group("pct")
    return ParsedDelta(
        left_text=left_text,
        right_text=match.group("right"),
        attribute=attribute,
        direction=match.group("verb"),
        diff_text=f"{match.group('diff')}{unit}",
        diff=float(match.group("diff")) * scale,
        pct=float(pct_text) if pct_text else None,
        note=match.group("note") or "",
    )


def _value_in(chunk_text: str, entity_text: str, attribute: str) -> float | None:
    found = entities.extract(entity_text)
    entity = found[0] if found else None
    for sentence in comparison.sentences_of(chunk_text):
        if entity is not None and not entities.matches(entity, sentence):
            continue
        if entity is None and entity_text not in sentence:
            continue
        for fact in extract_facts(sentence):
            if fact.attribute != attribute:
                continue
            parsed = comparison.parse_value(fact.value)
            if parsed is not None:
                return parsed[0]
    return None


def verify_line(sentence: str, chunk_text: str) -> list[str]:
    """从引用片段重算这行计算结论，返回问题列表（空 = 通过）。

    这是"派生数值"的唯一可信校验方式：字面匹配天然查不到算出来的差值，
    所以改成**用被引用的原文重新算一遍**。
    """
    problems: list[str] = []
    attributes = sorted(
        {fact.attribute for fact in extract_facts(chunk_text) if fact.attribute},
        key=len,
        reverse=True,
    )
    parsed = None
    for attribute in attributes:
        parsed = parse_line(sentence, attribute)
        if parsed is not None:
            break
    if parsed is None:
        return ["derived claim does not match a known delta format"]

    left = _value_in(chunk_text, parsed.left_text, parsed.attribute)
    right = _value_in(chunk_text, parsed.right_text, parsed.attribute)
    if left is None or right is None:
        return [
            (
                f"cannot re-derive the delta: {parsed.left_text} / {parsed.right_text} "
                "values are not in the cited chunks"
            )
        ]

    actual = left - right
    if parsed.standing:
        if abs(actual) > 1e-9:
            return [f"claim says flat, but the cited values differ by {_format_number(actual)}"]
        return []

    if parsed.diff is None:
        return ["derived claim has no comparable value"]
    tolerance = max(1e-6, abs(parsed.diff) * 1e-6 + 0.01)
    if abs(abs(actual) - abs(parsed.diff)) > tolerance:
        return [
            (
                f"derived delta {parsed.diff_text} does not match the cited values "
                f"({_format_number(left)} vs {_format_number(right)})"
            )
        ]
    if "基期为零" in parsed.note and abs(right) > 1e-9:
        problems.append("claim says the base period is zero, but the cited base is not")
    if "基期为负" in parsed.note and right >= 0:
        problems.append("claim says the base period is negative, but the cited base is not")
    if parsed.pct is not None:
        if right <= 0:
            return ["a percentage is reported, but the base period is zero or negative"]
        expected = abs(actual) / abs(right) * 100
        if abs(expected - parsed.pct) > _PCT_ROUNDING_TOLERANCE:
            problems.append(
                f"derived percentage {parsed.pct}% does not match {expected:.2f}% "
                "recomputed from the cited values"
            )
    return problems


__all__ = [
    "DeltaOutcome",
    "DeltaPlan",
    "DeltaResult",
    "ParsedDelta",
    "RankDeltaPlan",
    "compute",
    "compute_ranked",
    "detect",
    "parse_line",
    "verify_line",
]
