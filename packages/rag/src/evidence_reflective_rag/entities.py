"""实体识别：时间（季度/年份）、机构（公司/组织）、产品型号。

为什么需要单独一层：比较与两跳都要"锁定同一个实体"，而早期只认季度和年份，
其余实体只能**整串匹配**。可同一件事在文档与提问里的写法经常不同：

    文档：华兴科技有限公司        提问：华兴科技
    文档：星辰 X200 营业收入…     提问：X200 的营业收入…

整串匹配会把它们当成两个实体，第二跳要么取不到值、要么取到别的实体的值。
这里按**实体粒度**归一后再比：机构去掉「有限公司/股份有限公司/集团/委员会」等后缀，
产品去掉空白并大小写归一；再把"一侧是另一侧前缀（≥3 字）"视为同一实体，
于是 ``星辰 X200`` 与 ``X200``、``华兴科技`` 与 ``华兴科技有限公司`` 都能对上。

只做确定性规则，不引入模型：识别不准的代价是"退回整串匹配"，而不是编造实体。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

QUARTER = "quarter"
YEAR = "year"
ORG = "org"
PRODUCT = "product"

#: 明细/标签优先级：季度最具体，年份最不具区分度（同一份年报里每行都带年份）
LABEL_PRIORITY = (QUARTER, PRODUCT, ORG, YEAR)

_QUARTER = re.compile(r"[Qq]\s*([1-4])|第?\s*([一二三四1-4])\s*季(?:度)?")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)\s*(?:年度|年)?")
#: 机构：品牌 + 法律后缀。后缀必须出现，否则"利润中心"这类词会被当成实体
_ORG = re.compile(
    r"([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)"
    r"(股份有限公司|有限责任公司|有限公司|公司|集团|银行|证券|保险|事务所|研究院|大学|医院|委员会)"
)
#: 产品：字母+数字的型号（X100 / Mate60 / iPhone 15），可选中文品牌前缀
_PRODUCT = re.compile(
    # 品牌前不能紧跟数字：否则"2025年星辰 X200"里的"年星辰"会被当成品牌
    # 品牌里不能出现时间词（"第三季度星辰 X200" 的品牌是"星辰"，不是"第三季度星辰"）
    r"(?P<brand>(?<!\d)(?:(?![年月日季度第号期，。、])[\u4e00-\u9fa5]){2,6})?\s?"
    r"(?P<model>[A-Za-z]{1,5}-?\d{2,5}[A-Za-z0-9]*|[A-Za-z]{1,8}\s?\d{2,4})"
)
#: 品牌前缀里常见的"非品牌"字（"本年度星辰 X200" -> 星辰 X200）
_BRAND_STOPWORDS = set("本年度该这个那其和与及各每年的款系列")

#: 机构后缀（归一时去掉；顺序从长到短，避免"有限公司"只被削掉"公司"）
_ORG_SUFFIXES = (
    "股份有限公司",
    "有限责任公司",
    "有限公司",
    "委员会",
    "公司",
    "集团",
    "银行",
    "证券",
    "保险",
    "事务所",
    "研究院",
    "大学",
    "医院",
)

_CN_DIGIT = {"一": "1", "二": "2", "三": "3", "四": "4"}


@dataclass(frozen=True)
class Entity:
    """一个被识别出来的实体。

    ``text`` 用于展示（保留原文写法），``canonical`` 用于比较（时间实体归一成
    ``Q3``/``2025``，机构/产品归一成去后缀、去空白的小写形式）。
    """

    kind: str
    text: str
    start: int
    end: int

    @property
    def canonical(self) -> str:
        if self.kind == QUARTER:
            if self.text.upper().startswith("Q"):
                return f"Q{self.text.upper()[1:].strip()}"
            match = re.search(r"([一二三四1234])", self.text)
            number = _CN_DIGIT.get(match.group(1), match.group(1)) if match else ""
            return f"Q{number}"
        if self.kind == YEAR:
            digits = re.sub(r"\D", "", self.text)
            return digits
        if self.kind == PRODUCT:
            # 产品只比型号：品牌写法经常省略（"X200" 与 "星辰 X200" 是同一个产品）
            return re.sub(r"[^a-z0-9]", "", self.text.lower())
        return core(self.text)


def core(text: str) -> str:
    """实体核心形式：去机构后缀、去空白、小写。"""
    compact = re.sub(r"\s+", "", text or "").lower()
    for suffix in _ORG_SUFFIXES:
        if compact.endswith(suffix) and len(compact) > len(suffix):
            return compact[: -len(suffix)]
    return compact


def same(left: str, right: str) -> bool:
    """两个实体写法是否指同一个东西（粒度匹配）。

    先比核心形式是否相等；再允许"短的一侧是长的一侧的前缀"（≥3 字），
    这样 ``X200`` ⊂ ``星辰 X200``、``华兴科技`` ⊂ ``华兴科技有限公司`` 都成立。
    长度 <3 的前缀不算——"星辰" 太短，容易和别的产品混。
    """
    left_core, right_core = core(left), core(right)
    if not left_core or not right_core:
        return False
    if left_core == right_core:
        return True
    short, long = sorted((left_core, right_core), key=len)
    if len(short) < 3:
        return False
    # 前缀与后缀都算：``华兴科技`` ⊂ ``华兴科技有限公司``（前缀）、
    # ``X200`` ⊂ ``星辰X200``（后缀，产品型号常跟在品牌后面）
    return long.startswith(short) or long.endswith(short)


def _quarter_text(match: re.Match[str]) -> str:
    """展示形式保留原文写法（"第三季度" / "Q3" / "3季度"），只在比较时归一。"""
    return re.sub(r"\s+", "", match.group(0))


def _clean_brand(brand: str) -> str:
    """去掉品牌前缀里的"本年度/该/这个"等修饰字，保住真正的品牌名。"""
    while len(brand) > 2 and brand[0] in _BRAND_STOPWORDS:
        brand = brand[1:]
    return brand.strip("的")


def extract(text: str) -> list[Entity]:
    """抽取实体，按出现位置排序。重叠时保留先识别到的（季度优先于年份）。"""
    if not text:
        return []
    found: list[Entity] = []
    for match in _QUARTER.finditer(text):
        found.append(
            Entity(
                kind=QUARTER,
                text=_quarter_text(match),
                start=match.start(),
                end=match.end(),
            )
        )
    for match in _YEAR.finditer(text):
        found.append(
            Entity(kind=YEAR, text=match.group(0).strip(), start=match.start(), end=match.end())
        )
    for match in _ORG.finditer(text):
        found.append(
            Entity(kind=ORG, text=match.group(0).strip(), start=match.start(), end=match.end())
        )
    for match in _PRODUCT.finditer(text):
        brand = _clean_brand(match.group("brand") or "")
        model = match.group("model").strip()
        display = re.sub(r"\s+", " ", f"{brand} {model}".strip()).strip()
        found.append(Entity(kind=PRODUCT, text=display, start=match.start(), end=match.end()))
    found.sort(key=lambda entity: (entity.start, entity.end))
    return found


def tokens(text: str) -> list[str]:
    """时间实体的规范形式（``Q3`` / ``2025``），按出现位置排序。

    只返回时间实体：调用方（比较、两跳）用它做"同一季度/同一年"的判定。
    """
    return [entity.canonical for entity in extract(text) if entity.kind in {QUARTER, YEAR}]


def label_for(sentence: str) -> str:
    """挑一个最适合当"行标签"的实体。

    优先级 季度 > 产品 > 机构 > 年份：年份在同一年报里每行都有，
    拿它当标签会让明细行变成一串重复的 "2025年"。
    """
    found = extract(sentence)
    if not found:
        return ""
    for kind in LABEL_PRIORITY:
        for entity in found:
            if entity.kind == kind:
                return entity.text
    return ""


def primary(sentence: str, fallback: str = "") -> Entity | None:
    """句子里的主实体（按 ``LABEL_PRIORITY``），没有就用 ``fallback`` 造一个"原文"实体。"""
    found = extract(sentence)
    for kind in LABEL_PRIORITY:
        for entity in found:
            if entity.kind == kind:
                return entity
    if fallback:
        return Entity(kind="literal", text=fallback, start=0, end=len(fallback))
    return None


def matches(entity: Entity, text: str) -> bool:
    """``text`` 里是否出现了这个实体。

    时间实体比规范 token；其它实体在 ``text`` 里重新抽一遍再按粒度比对。
    """
    if entity.kind in {QUARTER, YEAR}:
        return entity.canonical in tokens(text)
    if entity.kind == "literal":
        return re.sub(r"\s+", "", entity.text) in re.sub(r"\s+", "", text or "")
    return any(
        candidate.kind == entity.kind
        # 机构走"去后缀 + 前缀"的粒度比对；产品只比型号（品牌常被省略）
        and (same(entity.text, candidate.text) or candidate.canonical == entity.canonical)
        for candidate in extract(text)
    )


__all__ = [
    "LABEL_PRIORITY",
    "ORG",
    "PRODUCT",
    "QUARTER",
    "YEAR",
    "Entity",
    "core",
    "extract",
    "label_for",
    "matches",
    "primary",
    "same",
    "tokens",
]
