"""文本层面的共享工具：时间约束、并列要素切分。

``evidence``（证据门控）与 ``answer``（答案句子选择）都要判断"问题里提到的年份/季度
是否出现在给定文本中「，也都要识别」一个问题里并列问了几件事"，避免两处各写一份正则
而逐渐漂移。
"""

from __future__ import annotations

import re

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_QUARTER = re.compile(r"(?:第([一二三四1234])季度|[Qq]([1-4]))")
#: 时间短语（保留原写法）：用于失败原因告诉用户「缺的是哪一段时间」
_TIME_PHRASE = re.compile(
    r"(?:19|20)\d{2}\s*年\s*第?[一二三四1234]季度"  # 2024年第一季度
    r"|第?[一二三四1234]季度"  # 第一季度
    r"|(?:19|20)\d{2}\s*年(?:度)?"  # 2024年
)
_QUARTER_NUMBER = {"一": "1", "二": "2", "三": "3", "四": "4"}

#: 表示「并列多个诉求」的连接词（营业收入和净利润 / 毛利率与研发费用 / A、B）
_ASPECT_SEP = re.compile(r"以及|和|与|及|、")
#: 切出来的要素里需要去掉的疑问尾巴
_ASPECT_TAIL = re.compile(r"(分别是多少|分别是|各是多少|是多少|为多少|多少|是什么|吗|呢|？|\?)+$")


def temporal_constraints(text: str) -> list[str]:
    """抽取文本中的时间约束，季度统一规范为 ``Q1``-``Q4``，保持出现顺序去重。"""
    constraints = _YEAR.findall(text)
    for match in _QUARTER.finditer(text):
        quarter = match.group(1) or match.group(2)
        constraints.append(f"Q{_QUARTER_NUMBER.get(quarter, quarter)}")
    return list(dict.fromkeys(constraints))


def temporal_phrases(text: str) -> list[str]:
    """抽取时间短语的**原写法**（「2024年第一季度」、「第一季度」、「2024年」）。

    :func:`temporal_constraints` 给的是归一后的 token（``2024``、``Q1``），
    拿它去和用户说「缺 Q1 的证据」并不直观——这里保留原文，供失败原因使用。
    """
    return list(dict.fromkeys(match.group(0).strip() for match in _TIME_PHRASE.finditer(text)))


def normalize_temporal_text(text: str) -> str:
    """把「第三季度」等写法统一成 ``Q3``，便于与 :func:`temporal_constraints` 比对。"""
    for chinese, digit in _QUARTER_NUMBER.items():
        text = text.replace(f"第{chinese}季度", f"Q{digit}")
    return re.sub(r"[Qq]([1-4])", lambda match: f"Q{match.group(1)}", text)


def split_aspects(question: str) -> list[str]:
    """把「并列多诉求」的问题拆成要素列表，例如「营收和净利润是多少」 -> [营收, 净利润]。

    只在连接词两侧都有实际内容（≥2 字）时切分，避免"参与""和尚"这类词内误切；
    最多保留 3 个要素，超出部分不拆（真正复杂的问题应交给多轮/多跳方案）。
    返回空列表表示「不是并列问题」。
    """
    cleaned = (question or "").strip().rstrip("？?。 ")
    parts: list[str] = []
    start = 0
    for match in _ASPECT_SEP.finditer(cleaned):
        left = cleaned[start : match.start()]
        if len(left.strip()) >= 2 and len(cleaned) - match.end() >= 2:
            parts.append(left.strip())
            start = match.end()
    parts.append(cleaned[start:].strip())

    aspects: list[str] = []
    for part in parts:
        aspect = _ASPECT_TAIL.sub("", part).strip("，,、 ")
        if len(aspect) >= 2:
            aspects.append(aspect)
    return aspects if 2 <= len(aspects) <= 3 else []


def bigrams(text: str) -> set[str]:
    """去掉标点与空白后的字符二元组（答案去重与引用覆盖率校验共用一份实现）。"""
    compact = re.sub(r"[\W_]+", "", text, flags=re.UNICODE)
    return {compact[index : index + 2] for index in range(len(compact) - 1)}
