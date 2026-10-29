import pytest

from evidence_reflective_rag.bm25 import BM25Index, tokenize


def test_tokenize_splits_cjk_into_bigrams_and_keeps_ascii_tokens():
    tokens = tokenize("2025年第三季度营业收入为100万元，Q3-2025 12.5%")
    assert "2025" in tokens
    assert "100" in tokens
    assert "12.5%" in tokens
    assert "q3-2025" in tokens
    # CJK 二元组：第三 / 三季 / 季度
    assert {"第三", "三季", "季度"} <= set(tokens)
    # bigram 不应产生 "第" 这样的单字（连续片段长度 >= 2）
    assert "第" not in tokens


def test_tokenize_handles_empty_and_single_cjk_char():
    assert tokenize("") == []
    assert tokenize("额") == ["额"]


def test_bm25_ranks_exact_term_first():
    documents = [
        "本合同约定了违约责任。",
        "营业收入为100万元，净利润为20万元。",
        "提前终止后未约定具体赔偿金额。",
    ]
    index = BM25Index(documents)
    scores = index.scores("营业收入是多少？")
    assert len(scores) == 3
    assert scores[1] == max(scores)
    assert scores[1] > 0
    assert index.ranked_indices("营业收入是多少？")[0] == 1


def test_bm25_returns_zero_scores_when_no_term_overlaps():
    index = BM25Index(["alpha beta", "gamma delta"])
    assert index.scores("zeta") == [0.0, 0.0]
    assert index.ranked_indices("zeta") == []


def test_bm25_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="k1"):
        BM25Index(["doc"], k1=0)
    with pytest.raises(ValueError, match="b must be"):
        BM25Index(["doc"], b=1.5)


def test_bm25_handles_empty_corpus():
    index = BM25Index([])
    assert index.scores("anything") == []
    assert index.ranked_indices("anything") == []
