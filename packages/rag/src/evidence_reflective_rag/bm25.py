"""轻量 BM25 关键词检索（零外部依赖），基于**倒排索引**。

设计要点（面试知识点）
----------------------
- **中文无分词器**时用「CJK 二元组 + ASCII 单词/数字」切词，bigram 对中文足够稳健
  （「第三季度」 -> 「第三」/「三季」/「季度」），无需引入 jieba。
- Lucene 风格 IDF：``ln(1 + (N - df + 0.5) / (df + 0.5))``，保证非负。
- **倒排索引 / 复杂度**：改造前为每个文档存一个 ``Counter`` 前向列表，``scores()``
  要遍历全部 N 个文档、每个文档再遍历 Q 个查询词，复杂度 ``O(N·Q)``，且 N 很大时
  绝大多数文档与查询词毫无交集却仍要被扫一遍。改为
  ``dict[str, list[tuple[doc_id, tf]]]`` 的 posting list 后，查询只遍历**命中词**的
  posting list，复杂度降为 ``O(Σ|posting(t)|)``（空间换时间：用词项到文档的映射，
  避免全量文档扫描）。词表/idf/文档长度在建库时一次性算好。
- 仅用于**与 Dense 结果做 RRF 融合**，不单独对外提供排序接口。

正确性约束：``scores()`` 的浮点分数与 ``ranked_indices()`` 顺序必须与改造前的
朴素前向实现**完全一致**——同样的 IDF/归一化公式、同样的查询词（含重复词）顺序、
同分按 doc 下标升序。``tests/test_bm25_index.py`` 内联了朴素参考实现做参数化比对。
"""

from __future__ import annotations

import math
import re
from collections import Counter

#: ASCII 单词、编号、金额、百分比等（保留内部连字符/点，如 "q3-2025" "12.5%"）
_ASCII_TOKEN = re.compile(r"[a-z][a-z0-9_\-.]*|\d+(?:\.\d+)?%?")
#: 连续 CJK 片段，切 bigram
_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """把文本切为检索词元；返回顺序与原文一致（BM25 只关心词频）。"""
    if not text:
        return []
    lowered = text.lower()
    tokens = _ASCII_TOKEN.findall(lowered)
    for run in _CJK_RUN.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


class BM25Index:
    """在给定文档集合上计算 BM25 分数（集合规模为单个索引版本的全部 chunk）。"""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be within [0, 1]")
        self.k1 = k1
        self.b = b
        self._count = len(documents)
        self._lengths: list[int] = []
        # 知识点：倒排索引——词项 -> [(doc_id, tf), ...]，posting 内按 doc_id 升序，
        # 与前向 Counter 逐文档遍历时得到的顺序一致，保证浮点累加顺序不变。
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for doc_id, document in enumerate(documents):
            freq = Counter(tokenize(document))
            self._lengths.append(sum(freq.values()))
            for term, tf in freq.items():
                self._postings.setdefault(term, []).append((doc_id, tf))

        self._avg_length = (sum(self._lengths) / self._count) if self._count else 0.0
        self._idf = {
            term: math.log(1.0 + (self._count - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }
        # 预计算每个文档的 BM25 长度归一化项（与前向实现在 scores() 里逐文档算的表达式一致）。
        self._norm: list[float] = [
            self.k1 * (1.0 - self.b + self.b * length / self._avg_length)
            for length in self._lengths
        ]

    def scores(self, query: str) -> list[float]:
        """返回与构造时文档顺序对齐的 BM25 分数；无交集时为 0.0。

        只遍历查询命中词的 posting list：``O(Σ|posting(t)|)`` 而非 ``O(N·Q)``。
        """
        if not self._count:
            return []
        # 保留查询词的原始顺序（含重复词），与前向实现的累加顺序完全一致。
        terms = [term for term in tokenize(query) if term in self._idf]
        if not terms:
            return [0.0] * self._count

        scores = [0.0] * self._count
        for term in terms:
            idf = self._idf[term]
            for doc_id, tf in self._postings.get(term, ()):
                # 与前向实现逐项同序：((idf * tf) * (k1+1)) / (tf + normalization)
                scores[doc_id] += idf * tf * (self.k1 + 1.0) / (tf + self._norm[doc_id])
        return scores

    def ranked_indices(self, query: str) -> list[int]:
        """按 BM25 分数降序返回**有命中**的文档下标（同分按下标升序，保持稳定）。"""
        scores = self.scores(query)
        indices = [index for index, score in enumerate(scores) if score > 0.0]
        indices.sort(key=lambda index: (-scores[index], index))
        return indices
