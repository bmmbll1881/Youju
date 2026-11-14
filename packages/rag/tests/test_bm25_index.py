"""倒排 BM25 实现与朴素前向实现的等价性回归测试。

面试知识点：倒排索引把复杂度从 O(N·Q) 降到 O(Σ|posting(t)|)，但**分数与排序必须
逐位一致**——IDF/归一化公式、查询词（含重复词）的累加顺序、同分按 doc 下标升序
都不能变。这里内联一个朴素参考实现做参数化比对，钉住这条不变量。
"""

from __future__ import annotations

import math
from collections import Counter

import pytest

from evidence_reflective_rag.bm25 import BM25Index, tokenize


def _naive_scores(
    documents: list[str], query: str, k1: float = 1.5, b: float = 0.75
) -> list[float]:
    """改造前的朴素前向实现：每文档一个 Counter，遍历全部 N 个文档。"""
    term_freqs = [Counter(tokenize(document)) for document in documents]
    lengths = [sum(freq.values()) for freq in term_freqs]
    count = len(documents)
    avg_length = (sum(lengths) / count) if count else 0.0
    document_freq: Counter[str] = Counter()
    for freq in term_freqs:
        document_freq.update(freq.keys())
    idf = {
        term: math.log(1.0 + (count - df + 0.5) / (df + 0.5)) for term, df in document_freq.items()
    }
    terms = [term for term in tokenize(query) if term in idf]
    scores: list[float] = []
    for freq, length in zip(term_freqs, lengths, strict=True):
        total = 0.0
        normalization = k1 * (1.0 - b + b * length / avg_length)
        for term in terms:
            tf = freq.get(term, 0)
            if not tf:
                continue
            total += idf[term] * tf * (k1 + 1.0) / (tf + normalization)
        scores.append(total)
    return scores


def _naive_ranked_indices(documents: list[str], query: str) -> list[int]:
    scores = _naive_scores(documents, query)
    indices = [index for index, score in enumerate(scores) if score > 0.0]
    indices.sort(key=lambda index: (-scores[index], index))
    return indices


CORPORA = [
    [],
    ["alpha beta", "gamma delta"],
    [
        "本合同约定了违约责任。",
        "营业收入为100万元，净利润为20万元。",
        "提前终止后未约定具体赔偿金额。",
    ],
    ["a a a", "a b", "b b", "c", "a c a"],
    ["2025年第三季度营业收入为100万元", "Q3-2025 12.5% growth", "第三季度 毛利率 35%"],
    ["重复 重复 重复", "重复", "其它"],
]

QUERIES = [
    "",
    "zeta",
    "营业收入是多少？",
    "a a",  # 重复查询词
    "第三季度 毛利率",
    "2025",
    "c a",
    "重复 重复",  # 重复词 + 同分场景
    "12.5%",
    "完全不存在的词xyz",
]


@pytest.mark.parametrize("documents", CORPORA)
@pytest.mark.parametrize("query", QUERIES)
def test_inverted_scores_match_naive_exactly(documents, query):
    index = BM25Index(documents)
    assert index.scores(query) == _naive_scores(documents, query)
    assert index.ranked_indices(query) == _naive_ranked_indices(documents, query)


@pytest.mark.parametrize(("k1", "b"), [(1.2, 0.3), (2.0, 1.0), (0.8, 0.0)])
def test_inverted_scores_match_naive_for_custom_bm25_params(k1, b):
    documents = CORPORA[3]
    query = "a b c"
    index = BM25Index(documents, k1=k1, b=b)

    def naive_with_params():
        term_freqs = [Counter(tokenize(document)) for document in documents]
        lengths = [sum(freq.values()) for freq in term_freqs]
        n = len(documents)
        avg = sum(lengths) / n if n else 0.0
        df: Counter[str] = Counter()
        for freq in term_freqs:
            df.update(freq.keys())
        idf = {t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        terms = [t for t in tokenize(query) if t in idf]
        out = []
        for freq, length in zip(term_freqs, lengths, strict=True):
            total = 0.0
            norm = k1 * (1.0 - b + b * length / avg)
            for t in terms:
                tf = freq.get(t, 0)
                if tf:
                    total += idf[t] * tf * (k1 + 1.0) / (tf + norm)
            out.append(total)
        return out

    assert index.scores(query) == naive_with_params()


def test_inverted_index_exposes_posting_lists_not_per_doc_counters():
    """倒排索引以词项到 (doc_id, tf) 的 posting list 存储，而非每文档一个 Counter。"""
    index = BM25Index(["alpha beta", "beta gamma", "alpha"])
    assert isinstance(index._postings, dict)
    # "alpha" 命中文档 0 与 2，posting 按 doc_id 升序
    assert index._postings["alpha"] == [(0, 1), (2, 1)]
    assert index._postings["beta"] == [(0, 1), (1, 1)]
