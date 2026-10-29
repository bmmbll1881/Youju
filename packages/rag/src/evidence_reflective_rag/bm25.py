"""轻量 BM25 关键词检索（零外部依赖）。

设计要点：

- **中文无分词器**时，用「CJK 二元组 + ASCII 单词/数字」切词。bigram 对中文
  足够稳健（"第三季度" -> "第三"/"三季"/"季度"），且不需要引入 jieba。
- 采用 Lucene 风格的 IDF：``ln(1 + (N - df + 0.5) / (df + 0.5))``，保证非负。
- 仅用于**与 Dense 结果做 RRF 融合**，不单独对外提供排序接口。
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
        self._term_freqs = [Counter(tokenize(document)) for document in documents]
        self._lengths = [sum(freq.values()) for freq in self._term_freqs]
        self._count = len(documents)
        self._avg_length = (sum(self._lengths) / self._count) if self._count else 0.0

        document_freq: Counter[str] = Counter()
        for freq in self._term_freqs:
            document_freq.update(freq.keys())
        self._idf = {
            term: math.log(1.0 + (self._count - df + 0.5) / (df + 0.5))
            for term, df in document_freq.items()
        }

    def scores(self, query: str) -> list[float]:
        """返回与构造时文档顺序对齐的 BM25 分数；无交集时为 0.0。"""
        if not self._count:
            return []
        terms = [term for term in tokenize(query) if term in self._idf]
        if not terms:
            return [0.0] * self._count

        scores: list[float] = []
        for freq, length in zip(self._term_freqs, self._lengths, strict=True):
            total = 0.0
            normalization = self.k1 * (1.0 - self.b + self.b * length / self._avg_length)
            for term in terms:
                tf = freq.get(term, 0)
                if not tf:
                    continue
                total += self._idf[term] * tf * (self.k1 + 1.0) / (tf + normalization)
            scores.append(total)
        return scores

    def ranked_indices(self, query: str) -> list[int]:
        """按 BM25 分数降序返回**有命中**的文档下标（同分按下标升序，保持稳定）。"""
        scores = self.scores(query)
        indices = [index for index, score in enumerate(scores) if score > 0.0]
        indices.sort(key=lambda index: (-scores[index], index))
        return indices
