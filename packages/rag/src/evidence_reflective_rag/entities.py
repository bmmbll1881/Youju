"""实体识别：时间（季度/年份）、机构（公司/组织）、产品（型号或名称）。

为什么需要单独一层：比较与两跳都要"锁定同一个实体"，而早期只认季度和年份，
其余实体只能**整串匹配**。可同一件事在文档与提问里的写法经常不同：

    文档：华兴科技有限公司        提问：华兴科技
    文档：星辰 X200 营业收入…     提问：X200 的营业收入…

整串匹配会把它们当成两个实体，第二跳要么取不到值、要么取到别的实体的值。

这里做的是**按实体粒度归一**，不是模糊相似度：

* 时间：``Q3`` / ``第3季度`` / ``三季度`` → ``Q3``；``2025年`` → ``2025``；
* 机构：去掉「股份有限公司/有限公司/集团/委员会」等后缀后比；
* 产品：**两级比对**——型号必须相同，两边都写了品牌时品牌也要对得上。
  这样 ``X200`` ≡ ``星辰 X200``（提问省略品牌），而 ``星辰 X200`` ≠ ``月华 X200``
  （同型号不同品牌是两个产品）。产品名可以没有型号（``星辰 Air``），
  但必须"中文品牌 + 英文名"，否则"营业收入"这类词会被误认成产品。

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

#: 品牌：连续 2-6 个中文字。
#: 不能紧跟数字（"2025年星辰 X200" 不能把"年星辰"当品牌）；
#: 时间词由 :func:`_clean_brand` 事后从品牌前缀里剥掉——
#: 直接把它们排除在字符类里会误伤"月华""日日顺"这类正常品牌名。
_BRAND = r"(?P<brand>(?<!\d)[\u4e00-\u9fa5]{2,6})"
#: 型号式产品：X100 / Mate60 / X-200 / iPhone 15（字母 + 数字）
_PRODUCT_MODEL = re.compile(
    _BRAND + r"?\s?(?P<model>[A-Za-z]{1,5}-?\d{2,5}[A-Za-z0-9]*|[A-Za-z]{1,8}\s?\d{2,4})"
)
#: 无型号产品（"星辰 Air"）：中文品牌 + 空格 + 英文名。
#: 没有品牌的英文单词（Air）和没有英文名的中文串（星辰）都不认——
#: 否则"营业收入""毛利率"这类词都会被当成产品。
_PRODUCT_NAME = re.compile(_BRAND + r"\s+(?P<model>[A-Za-z]{2,12})")

#: 品牌前缀里常见的"非品牌"字（"本年度星辰 X200" -> 星辰 X200；"其中 X200" -> X200；
#: "比星辰 X100" -> "星辰 X100"——比较词会被品牌贪婪匹配吞进去）。
#: 注意代价：以这些字开头的真实品牌（如"比亚迪"）会被削成"亚迪"——
#: 两边同样削所以匹配仍自洽，只是展示少一个字；比错误配对便宜。
_BRAND_STOPWORDS = set(
    "本年度该这个那其和与及各每年的款系列其中其它其他还有另外各自每款这那比较跟同"
)
#: 这些"泛指词 + 英文单词"不是产品（"报告 Report" 是文档结构，不是产品名）
_GENERIC_HEADS = {
    "报告",
    "文档",
    "附录",
    "章节",
    "说明",
    "数据",
    "情况",
    "结果",
    "对比",
    "参考",
    "来源",
    "引用",
    "示例",
    "注意",
    "问题",
    "答案",
    "分析",
    "摘要",
    "目录",
    "表格",
    "条款",
    "合同",
    "文件",
    "记录",
    "日志",
    "列表",
}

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
#: 型号归一时保留的字符（中文与字母数字；空格、连字符、点都去掉）
_MODEL_KEEP = re.compile(r"[^a-z0-9\u4e00-\u9fa5]")


@dataclass(frozen=True)
class Entity:
    """一个被识别出来的实体。

    ``text`` 用于展示（保留原文写法），``canonical`` 用于比较。
    产品额外记录 ``brand`` / ``model``：只比型号会把同型号的两个品牌混成一个。
    """

    kind: str
    text: str
    start: int
    end: int
    brand: str = ""
    model: str = ""

    @property
    def canonical(self) -> str:
        if self.kind == QUARTER:
            if self.text.upper().startswith("Q"):
                return f"Q{self.text.upper()[1:].strip()}"
            match = re.search(r"([一二三四1234])", self.text)
            number = _CN_DIGIT.get(match.group(1), match.group(1)) if match else ""
            return f"Q{number}"
        if self.kind == YEAR:
            return re.sub(r"\D", "", self.text)
        if self.kind == PRODUCT:
            model = _MODEL_KEEP.sub("", (self.model or self.text).lower())
            # 品牌有就带上（"星辰 X200" ≠ "月华 X200"），没有就只比型号
            return f"{core(self.brand)}/{model}" if self.brand else model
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

    先比核心形式是否相等；再允许"短的一侧是长的一侧的前缀/后缀"（≥3 字），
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
    """剥掉品牌前缀里的时间词与修饰字（"第三季度星辰" -> "星辰"）。

    返回空串表示整个前缀都是修饰语（"其中 X200" 里没有品牌）。
    """
    brand = brand.strip()
    changed = True
    while changed and brand:
        changed = False
        for pattern in (_QUARTER, _YEAR):
            match = pattern.match(brand)
            if match and match.end() < len(brand):
                brand = brand[match.end() :]
                changed = True
        if brand and brand[0] in _BRAND_STOPWORDS:
            brand = brand[1:]
            changed = True
    return brand.strip("的")


def extract(text: str) -> list[Entity]:
    """抽取实体，按出现位置排序。"""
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
    for pattern, require_brand in ((_PRODUCT_MODEL, False), (_PRODUCT_NAME, True)):
        for match in pattern.finditer(text):
            raw_brand = match.group("brand") or ""
            brand = _clean_brand(raw_brand)
            model = match.group("model").strip()
            if brand in _GENERIC_HEADS or (require_brand and not brand):
                # 品牌是泛指词（"报告 Report"）不是产品；
                # 名称式产品必须有品牌（"星辰 Air"），型号式可以没有（"X200"）
                continue
            display = re.sub(r"\s+", " ", f"{brand} {model}".strip()).strip()
            # 品牌前缀里剥掉了时间词/修饰字：真实起点要跟着右移，
            # 否则产品的区间会与季度/年份重叠，排序时插到它们前面
            start = match.start() + (len(raw_brand) - len(brand))
            found.append(
                Entity(
                    kind=PRODUCT,
                    text=display,
                    start=start,
                    end=match.end(),
                    brand=brand,
                    model=model,
                )
            )
    found.sort(key=lambda entity: (entity.start, entity.end))
    return found


def tokens(text: str) -> list[str]:
    """时间实体的规范形式（``Q3`` / ``2025``），按出现位置排序。"""
    return [entity.canonical for entity in extract(text) if entity.kind in {QUARTER, YEAR}]


def label_for(sentence: str) -> str:
    """挑一个最适合当"行标签"的实体。

    优先级 季度 > 产品 > 机构 > 年份：年份在同一年报里每行都有，
    拿它当标签会让明细行变成一串重复的 "2025年"。
    """
    for kind in LABEL_PRIORITY:
        for entity in extract(sentence):
            if entity.kind == kind:
                return entity.text
    return ""


def primary(sentence: str, fallback: str = "") -> Entity | None:
    """句子里的主实体（按 ``LABEL_PRIORITY``），没有就用 ``fallback`` 造一个"原文"实体。"""
    for kind in LABEL_PRIORITY:
        for entity in extract(sentence):
            if entity.kind == kind:
                return entity
    if fallback:
        return Entity(kind="literal", text=fallback, start=0, end=len(fallback))
    return None


def same_product(left: Entity, right: Entity) -> bool:
    """产品两级比对：型号必须相同；两边都有品牌时品牌也要对得上。

    ``X200`` 与 ``星辰 X200`` 是同一个产品（提问常省略品牌），
    但 ``星辰 X200`` 与 ``月华 X200`` 不是——只比型号会把两个品牌混成一个。
    """
    left_model = _MODEL_KEEP.sub("", (left.model or left.text).lower())
    right_model = _MODEL_KEEP.sub("", (right.model or right.text).lower())
    if not left_model or left_model != right_model:
        return False
    if left.brand and right.brand:
        return same(left.brand, right.brand)
    return True


def matches(entity: Entity, text: str) -> bool:
    """``text`` 里是否出现了这个实体。

    时间实体比规范 token；其它实体在 ``text`` 里重新抽一遍再按粒度比对。
    """
    if entity.kind in {QUARTER, YEAR}:
        return entity.canonical in tokens(text)
    if entity.kind == "literal":
        return re.sub(r"\s+", "", entity.text) in re.sub(r"\s+", "", text or "")
    for candidate in extract(text):
        if candidate.kind != entity.kind:
            continue
        if entity.kind == PRODUCT:
            if same_product(entity, candidate):
                return True
        elif same(entity.text, candidate.text):
            return True
    return False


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
    "same_product",
    "tokens",
]
