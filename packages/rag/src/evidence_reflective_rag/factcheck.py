"""事实级数字校验：不只查"数字在不在证据里"，还查"这个数字是否属于这个属性"。

为什么需要它：

抽取式答案大多由原文整句组成，但**多句合成**会把不同句子的片段拼在一起，于是出现
"张冠李戴"——两个数字都在引用片段里，只是配错了属性：

    证据：2025年第三季度毛利率为35%。2025年第三季度研发费用为8万元。
    答案：2025年第三季度毛利率为8万元。 [S1]        <- 旧校验判 PASS

旧实现只做子串存在性检查，这类错误必然漏掉；中文数字（三年/三十日）更是完全不在
检查范围内。这里改成**属性-数值绑定**：

1. 把答案里的"数字 + 紧邻属性词"配成一条事实（``毛利率`` ↔ ``35%``）；
2. 在引用片段里找含同一属性词的句子，取该句的数值集合；
3. 只有该句数值里存在等价项才算通过——属性对不上或数值不同都报错。

设计上宁可漏报不可误报：属性词抽不准时**退回存在性检查**（等价于旧行为），
绝不会因为解析失败把正确答案判成失败。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---------------------------------------------------------------- 数字归一化

#: 中文数字字面量
_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_NUMBER = re.compile(r"[零〇一二两三四五六七八九十百千]+")
#: 只有紧跟这些量词时才把中文数字当数值，避免把"一般""一致""万一"误转
_CN_MEASURE = (
    "年月日个天周次条件份项人倍期页条款项目成折位名户台套辆只张间层步秒分时小％%"
    # 金额量词：一百二十万元 -> 120万元
    "万亿"
)
_CN_NUMBER_WITH_MEASURE = re.compile(rf"({_CN_NUMBER.pattern})(?=[{_CN_MEASURE}])")

#: 数值 + 单位（长单位优先）。与 verifier 的 token 口径保持一致，便于对照。
#: 允许负号（亏损、净流出）：负号只在**前面不是数字/小数点**时才算数，
#: 否则 "3-5万" 这类区间会被读成 -5万。
_NUMBER_UNIT = re.compile(
    r"((?<![\d.])-?\d+(?:\.\d+)?)"
    r"(万亿美元|亿美元|万亿元|亿元|万美元|万元|万亿|亿|万|美元|元|%|％)?"
)
#: 纯粹的年份/季度在这里被排除，它们是时间约束而不是事实数值
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_QUARTER = re.compile(r"(?:第[一二三四1234]季度|[Qq][1-4])")

#: 数值左侧这些词不构成属性（系词、程度词、并列连词）
_CUE_WORDS = (
    "大约为",
    "分别达到",
    "分别约为",
    "可以",
    "分别",
    "共计",
    "合计",
    "约合",
    "达到",
    "超过",
    "不足",
    "仅有",
    "只有",
    "约为",
    "为",
    "是",
    "约",
    "达",
    "近",
    "仅",
    "共",
    "各",
    "在",
)
#: 属性词到此为止（不是属性的一部分）
_ATTRIBUTE_BOUNDARY = set("，。！？；：、,.!?;:\"'（）() \t\n和与及或")
#: 时间短语（年份、季度、月份、日期）。属性应止于它们之前，
#: 否则"第三季度毛利率"整段都会被当成属性词，锚定必然失败。
_TIME_PHRASE = re.compile(
    r"(?<!\d)(?:19|20)\d{2}年"
    r"|第[一二三四1234]季度"
    r"|[Qq][1-4]"
    r"|(?:19|20)\d{2}(?:年度|年)?"
    r"|\d+年|\d+月|\d+日|年度|季度|月份"
)
#: 属性词最大长度（中文按字计）
_MAX_ATTRIBUTE_CHARS = 8


def _cn_to_int(text: str) -> int | None:
    """把"三十""一百二十""三"这类中文数字转成整数；无法解析返回 None。"""
    if not text:
        return None
    total = 0
    section = 0
    digit: int | None = None
    for char in text:
        if char in _CN_DIGITS:
            digit = _CN_DIGITS[char]
            section = section * 10 + digit if section and digit else digit
        elif char in _CN_UNITS:
            unit = _CN_UNITS[char]
            if section == 0:
                section = 1
            total += section * unit
            section = 0
            digit = None
        else:
            return None
    return total + section


def _replace_cn_number(match: re.Match[str]) -> str:
    value = _cn_to_int(match.group(1))
    return str(value) if value is not None else match.group(1)


def normalize_numbers(text: str) -> str:
    """把文本里的中文数字、全角百分号、千分位归一化，便于逐值比对。

    只在中文数字紧跟量词时替换（"三年" -> "3年"），"一般/一致/万一"这类词保持原样。
    """
    if not text:
        return ""
    converted = _CN_NUMBER_WITH_MEASURE.sub(_replace_cn_number, text)
    converted = converted.replace("％", "%")
    # LLM 常输出"120 万元""8 万元"这种空格：不合并的话单位会被切掉，
    # 数值变成裸的 120，与证据里的 120万 无法匹配（既可能漏报也可能误报）。
    converted = re.sub(r"(?<=\d)[ \u3000]+(?=[\u4e00-\u9fff%])", "", converted)
    # 不能用 \b：中文里 "1,000元" 的 "0" 与 "元" 都是 word 字符，没有词边界，
    # 千分位会删不掉。改成"后面正好三位数字且不再是数字"。
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", converted)


# ---------------------------------------------------------------- 数值抽取


def _canonical(token: str) -> str:
    """规范数值 token：``100万元`` 与 ``100万`` 视为同一个值（保留负号）。"""
    compact = token.replace(" ", "")
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)(万亿|万|亿)(?:元)?", compact)
    if match:
        return f"{match.group(1)}{match.group(2)}"
    if compact.endswith("%"):
        return compact
    return compact


def _equivalent(left: str, right: str) -> bool:
    """两个数值 token 是否表示同一个值。

    允许"元"在"万/亿"后可省略（100万 ≡ 100万元），但不容忍单位缺失（8元 ≠ 8万元）
    或被截断的短前缀（3 ≠ 35%）。
    """
    return _canonical(left) == _canonical(right)


def values_in(text: str) -> list[str]:
    """抽取文本中所有数值 token（年份/季度不算），返回规范化后的值。"""
    if not text:
        return []
    normalized = normalize_numbers(text)
    stripped = _QUARTER.sub(" ", _YEAR.sub(" ", normalized))
    return [_canonical(match.group(0)) for match in _NUMBER_UNIT.finditer(stripped)]


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"[。！？；\n]", text)
    return [part.strip() for part in parts if part.strip()]


# ---------------------------------------------------------------- 属性抽取


def _strip_cue(prefix: str) -> str:
    """去掉数值前面紧邻的系词（"毛利率**为**35%"）。"""
    changed = True
    while changed and prefix:
        changed = False
        for cue in _CUE_WORDS:
            if prefix.endswith(cue):
                prefix = prefix[: -len(cue)]
                changed = True
                break
    return prefix


def attribute_before(text: str, index: int) -> str:
    """取数值位置之前最近的一个属性短语（可能是空串）。

    从右往左扫，遇到标点/连词/时间短语就停，最多取 ``_MAX_ATTRIBUTE_CHARS`` 个字。
    返回空串表示"这条数值没有明确属性"，调用方应退回存在性检查。

    时间短语必须在**绝对位置**上判断：只比较收集到的字符串前后缀是不行的——
    "第三季度毛利率"里时间词在左边，反向扫描时永远匹配不到尾缀。
    """
    raw_prefix = text[:index].rstrip()
    prefix = _strip_cue(raw_prefix)
    offset = len(raw_prefix) - len(prefix)
    time_spans = [(match.start(), match.end()) for match in _TIME_PHRASE.finditer(prefix)]

    collected: list[str] = []
    for position in range(len(prefix) - 1, -1, -1):
        if any(start <= position < end for start, end in time_spans):
            break
        char = prefix[position]
        if char in _ATTRIBUTE_BOUNDARY or char.isascii() or char.isdigit():
            break
        collected.append(char)
        if len(collected) >= _MAX_ATTRIBUTE_CHARS:
            break
    del offset  # 位置已由 prefix 内部坐标决定，保留变量仅为可读性
    return "".join(reversed(collected))


@dataclass(frozen=True)
class Fact:
    """一条"属性 ↔ 数值"事实。``attribute`` 为空时表示没有可锚定的属性。"""

    attribute: str
    value: str


def extract_facts(text: str) -> list[Fact]:
    """把文本拆成若干（属性, 数值）事实，按出现顺序返回。"""
    if not text:
        return []
    normalized = normalize_numbers(text)
    # 年份/季度是"时间约束"而不是事实数值，必须排除，否则每个句子都会多出一条
    # "2025 未在证据中"的假报警（values_in 已排除，两边口径要一致）。
    time_spans = [
        (match.start(), match.end())
        for pattern in (_YEAR, _QUARTER)
        for match in pattern.finditer(normalized)
    ]
    facts: list[Fact] = []
    for match in _NUMBER_UNIT.finditer(normalized):
        if any(start <= match.start() < end for start, end in time_spans):
            continue
        facts.append(
            Fact(
                attribute=attribute_before(normalized, match.start()),
                value=_canonical(match.group(0)),
            )
        )
    return facts


# ---------------------------------------------------------------- 一致性判定


def attributes_match(left: str, right: str) -> bool:
    """两个属性词是否指同一件事。

    允许一侧是另一侧的子串（"营收" vs "季度营收"），但限制长度差，
    避免"毛利率"因为包含"率"就去匹配"增长率"。
    """
    if not left or not right:
        return False
    if left == right:
        return True
    shorter, longer = sorted((left, right), key=len)
    return len(shorter) >= 2 and shorter in longer and len(longer) - len(shorter) <= 4


@dataclass(frozen=True)
class Inconsistency:
    """一条数值事实与证据不一致。"""

    attribute: str
    claimed: str
    supported: tuple[str, ...]
    reason: str


def check_claim(claim_text: str, chunk_text: str) -> list[Inconsistency]:
    """校验单条断言里的数值事实能否在引用片段中找到支撑。

    做法是在**断言与证据两侧都做属性-数值配对**，再按属性对齐比较：

        证据事实：[("营收", "100万"), ("成本", "60万")]
        答案事实：[("营收", "60万")]                  -> 营收对应 100万，报错

    早期按"句子"取值（"含该属性词的句子里的所有数字"）在同句包含多个属性时太宽松：
    "营收为 100 万元，成本为 60 万元"里把营收写成 60 万元也会被判通过。

    Args:
        claim_text: 断言正文（已去掉 ``[Sx]``）
        chunk_text: 引用片段原文（可多条拼接）

    Returns:
        不一致列表；空列表表示通过（包括"属性无法锚定，按存在性检查通过"的情况）。
    """
    facts = extract_facts(claim_text)
    if not facts:
        return []

    chunk_facts = extract_facts(chunk_text)
    all_chunk_values = values_in(chunk_text)

    inconsistencies: list[Inconsistency] = []
    for fact in facts:
        if not fact.attribute:
            # 没有属性可锚定：退回"值是否出现在证据里"的存在性检查
            if not any(_equivalent(fact.value, value) for value in all_chunk_values):
                inconsistencies.append(
                    Inconsistency(
                        attribute="",
                        claimed=fact.value,
                        supported=tuple(all_chunk_values),
                        reason=f"numeric mention {fact.value} is not found in the cited chunks",
                    )
                )
            continue

        # 属性锚定：只在"同一属性的数值对"里比对
        anchored = [
            item for item in chunk_facts if attributes_match(fact.attribute, item.attribute)
        ]
        if not anchored:
            # 属性词没出现在引用里（可能被改写/跨句），不做更强判断，退回存在性检查
            if not any(_equivalent(fact.value, value) for value in all_chunk_values):
                inconsistencies.append(
                    Inconsistency(
                        attribute=fact.attribute,
                        claimed=fact.value,
                        supported=tuple(all_chunk_values),
                        reason=(
                            f"numeric mention {fact.value} for {fact.attribute!r} "
                            "is not found in the cited chunks"
                        ),
                    )
                )
            continue

        supported_values = [item.value for item in anchored]
        if any(_equivalent(fact.value, value) for value in supported_values):
            continue

        # 同一属性在证据里对应的是别的值 —— 这正是"张冠李戴"
        detail = "、".join(dict.fromkeys(supported_values)) or "无"
        inconsistencies.append(
            Inconsistency(
                attribute=fact.attribute,
                claimed=fact.value,
                supported=tuple(dict.fromkeys(supported_values)),
                reason=(
                    f"{fact.attribute!r} is supported as {detail} in the cited chunks, "
                    f"but the answer states {fact.value}"
                ),
            )
        )
    return inconsistencies
