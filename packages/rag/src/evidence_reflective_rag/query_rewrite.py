"""查询重写：把「用户怎么问」和「文档怎么写」之间的措辞鸿沟，用**确定性规则**补上。

为什么需要它
------------
用户问「营收多少」，文档里写的是「营业收入」；用户问「第三季度」，索引里是「Q3」；
用户一口气问两件事（「营收和净利分别是多少」），单次检索只能命中一半。
这些都是**召回层**的问题——再怎么调重排也救不回没被召回的片段。

为什么不用 LLM 重写（至少不在第一跳用）
----------------------------------------
``reflection.py`` 已经有一条 LLM 重写路径，但它发生在**证据不足之后**（第二跳），
要等一次完整检索 + 门控 + 可能的 LLM 调用。第一跳就上 LLM 会有三个代价：
延迟翻倍、成本翻倍、以及**不可复现**（评测从 48/48 变成看运气）。
所以这里只做**确定性、可单测、零依赖**的改写，把 LLM 留给真正的兜底。

知识点
------
* **多查询召回（multi-query / query expansion）**：一条查询扩成多条，各自检索后融合，
  是提升召回最便宜的手段；代价是噪声变多，因此必须配合 RRF + 重排，而不是简单拼接。
* **改写必须可控**：每个变体都带 ``strategy`` 标签，出问题能定位是哪条规则放大了噪声。
* **不做同义替换的「全替换」**：只在用户用了**短形式**时补一个**长形式**变体，
  原查询始终保留——改写只做加法，不做减法。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .textutil import normalize_temporal_text, split_aspects

#: 短形式 -> 文档里更常见的规范形式。只收录「语义完全等价、不可逆歧义」的词。
SYNONYM_GROUPS: dict[str, str] = {
    "营收": "营业收入",
    "净利": "净利润",
    "毛利": "毛利率",
    "研发": "研发费用",
    "市占": "市场占有率",
    "员工数": "员工人数",
    "客单价": "客单价格",
    "同比": "同比增长",
    "环比": "环比增长",
    "库存周转": "存货周转率",
}

#: 疑问/语气词：BM25 对它们敏感（会把「多少」当成检索词），剥掉能提高词法召回精度。
_QUESTION_WORDS = re.compile(
    r"(请问|请|帮我|麻烦|分别是多少|分别是|各是多少|是多少|为多少|多少|是什么|"
    r"怎么样|如何|哪些|为什么|是否|能不能|可以吗|吗|呢|？|\?)+"
)
_WS = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class QueryRewrite:
    """一次查询重写的结果。

    Attributes:
        original: 原始查询（始终保留，改写只做加法）
        variants: 额外变体（不含 original），按策略优先级排序、已去重
        strategies: 与 ``variants`` 一一对应的策略标签
    """

    original: str
    variants: tuple[str, ...] = ()
    strategies: tuple[str, ...] = ()

    @property
    def all_queries(self) -> tuple[str, ...]:
        """原始查询 + 变体，供多路召回直接消费。"""
        return (self.original, *self.variants)

    def to_dict(self) -> dict[str, object]:
        return {
            "original": self.original,
            "variants": list(self.variants),
            "strategies": list(self.strategies),
        }


def normalize_query(query: str) -> str:
    """归一化：全角转半角（NFKC）、压缩空白、去首尾标点。不改变用词。"""
    text = unicodedata.normalize("NFKC", query or "")
    text = _WS.sub(" ", text).strip()
    return text.strip("。．.？！?!，,；;、 ")


def strip_question_words(query: str) -> str:
    """剥掉疑问/语气词，得到更「像文档措辞」的关键词串（过短则放弃）。"""
    stripped = _QUESTION_WORDS.sub(" ", query)
    stripped = _WS.sub(" ", stripped).strip(" ，,、")
    return stripped if len(stripped) >= 2 else ""


def expand_synonyms(query: str) -> str:
    """把短形式替换成文档里更常见的规范形式（可能同时命中多组）。"""
    expanded = query
    for short, canonical in SYNONYM_GROUPS.items():
        if short in expanded and canonical not in expanded:
            expanded = expanded.replace(short, canonical)
    return expanded


def rewrite_query(
    query: str,
    *,
    max_variants: int = 3,
    enable_synonyms: bool = True,
    enable_aspect_split: bool = True,
) -> QueryRewrite:
    """生成最多 ``max_variants`` 条改写变体。

    策略顺序即优先级（噪声从小到大）：
    1. ``normalize``：仅归一化（全角/空白/标点）——几乎无噪声，最该先跑；
    2. ``keywords``：剥疑问词——提升 BM25 精度；
    3. ``synonym``：短形式 → 规范形式——补措辞鸿沟；
    4. ``temporal``：季度写法归一（「第三季度」→「Q3」）——补时间表达差异；
    5. ``aspect``：并列诉求拆成子查询——多意图问题各召回一半。

    Args:
        query: 原始查询
        max_variants: 最多返回几条（0 表示只做归一化，不额外召回）
        enable_synonyms: 关掉同义扩展（评测时可用它做消融）
        enable_aspect_split: 关掉并列拆分

    Returns:
        :class:`QueryRewrite`；``variants`` 不含 original，且与原查询去重。
    """
    original = (query or "").strip()
    if not original or max_variants <= 0:
        return QueryRewrite(original=original)

    candidates: list[tuple[str, str]] = []

    def add(text: str, strategy: str) -> None:
        cleaned = _WS.sub(" ", (text or "").strip())
        if len(cleaned) < 2 or cleaned == original:
            return
        if any(cleaned == existing for existing, _ in candidates):
            return
        candidates.append((cleaned, strategy))

    normalized = normalize_query(original)
    add(normalized, "normalize")

    keywords = strip_question_words(normalized)
    add(keywords, "keywords")

    if enable_synonyms:
        add(expand_synonyms(normalized or original), "synonym")
        if keywords:
            add(expand_synonyms(keywords), "synonym")

    add(normalize_temporal_text(normalized or original), "temporal")

    if enable_aspect_split:
        for aspect in split_aspects(normalized or original):
            add(aspect, "aspect")

    picked = candidates[:max_variants]
    return QueryRewrite(
        original=original,
        variants=tuple(text for text, _ in picked),
        strategies=tuple(strategy for _, strategy in picked),
    )


__all__ = [
    "SYNONYM_GROUPS",
    "QueryRewrite",
    "expand_synonyms",
    "normalize_query",
    "rewrite_query",
    "strip_question_words",
]
