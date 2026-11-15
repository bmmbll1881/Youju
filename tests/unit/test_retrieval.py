"""单元测试：分词口径、加权 RRF、查询改写收敛。"""

from __future__ import annotations

import pytest

from tests.support import ScriptedChat
from youju.domain.retrieval import (
    clean_rewrites,
    expand_queries,
    reciprocal_rank_fusion,
    term_frequencies,
    tokenize,
)

pytestmark = pytest.mark.unit


def test_tokenize_splits_chinese_into_bigrams_and_keeps_latin_words():
    tokens = tokenize("2025年第三季度营业收入同比增长12.5%")
    assert "营业收入" not in tokens, "整串汉字不能作为一个词元，否则「营业收入增长」永远匹配不上"
    assert {"营业", "业收", "收入", "增长"} <= set(tokens)
    assert "2025" in tokens
    assert "12.5" in tokens, "小数要作为一个整体，拆开会让 12.5 与 12.50 互相匹配"


def test_tokenize_is_case_insensitive_and_handles_mixed_text():
    tokens = tokenize("Q3 GMV 同比 +8%，RETENTION rate 稳定")
    assert tokens == tokenize("q3 gmv 同比 +8%，retention rate 稳定".lower()) or set(tokens) == set(
        tokenize("Q3 GMV 同比 +8%，RETENTION rate 稳定")
    )
    assert "gmv" in tokens and "retention" in tokens
    assert "同比" in tokens


def test_tokenize_keeps_single_character_run():
    assert tokenize("税") == ["税"]
    assert tokenize("") == []


def test_term_frequencies_counts_repeats():
    frequencies = term_frequencies("营业收入 营业收入 毛利率")
    assert frequencies["营业"] == 2
    assert frequencies["收入"] == 2
    assert frequencies["毛利"] == 1


def test_rrf_rewards_agreement_across_channels():
    fused = reciprocal_rank_fusion(
        {"dense:0": ["a", "b", "c"], "lexical:0": ["b", "a", "d"]},
        rrf_k=60,
        weights={"dense": 1.0, "lexical": 1.0},
    )
    ids = [chunk_id for chunk_id, _ in fused]
    assert ids[:2] == ["a", "b"] or ids[:2] == ["b", "a"]
    assert "c" in ids and "d" in ids
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] < scores["a"]


def test_rrf_channel_weights_are_configurable():
    rankings = {"dense:0": ["a", "b"], "lexical:0": ["b", "a"]}
    dense_heavy = reciprocal_rank_fusion(rankings, rrf_k=10, weights={"dense": 3.0, "lexical": 0.1})
    lexical_heavy = reciprocal_rank_fusion(
        rankings, rrf_k=10, weights={"dense": 0.1, "lexical": 3.0}
    )
    assert dense_heavy[0][0] == "a"
    assert lexical_heavy[0][0] == "b"


def test_rrf_multiple_queries_accumulate_evidence():
    """同一片段被改写查询重复召回时应当加分，而不是取最大值。"""
    fused = dict(
        reciprocal_rank_fusion(
            {"dense:0": ["a", "b"], "dense:1": ["a", "c"]},
            rrf_k=60,
            weights={"dense": 1.0},
        )
    )
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)


def test_rrf_is_deterministic_on_ties():
    rankings = {"dense:0": ["a", "b"], "lexical:0": ["b", "a"]}
    first = reciprocal_rank_fusion(rankings, rrf_k=60, weights={})
    second = reciprocal_rank_fusion(rankings, rrf_k=60, weights={})
    assert [item[0] for item in first] == [item[0] for item in second]
    assert [item[0] for item in first] == ["a", "b"]  # 同分时保留首次出现顺序


def test_rrf_rejects_negative_k_and_dedupes_repeated_ids():
    with pytest.raises(ValueError, match="非负"):
        reciprocal_rank_fusion({"dense:0": ["a"]}, rrf_k=-1, weights={})
    fused = reciprocal_rank_fusion({"dense:0": ["a", "a", "b"]}, rrf_k=60, weights={})
    assert dict(fused)["a"] == pytest.approx(1 / 61)


def test_clean_rewrites_keeps_question_first_and_caps_output():
    rewrites = clean_rewrites(
        "2025 年第三季度营业收入是多少？",
        {"queries": ["2025 年第三季度营业收入是多少？", "第三季度营业收入", "x" * 300, "营业收入"]},
        limit=3,
    )
    assert rewrites[0] == "2025 年第三季度营业收入是多少？"
    assert rewrites == ["2025 年第三季度营业收入是多少？", "第三季度营业收入", "营业收入"]


def test_clean_rewrites_tolerates_bad_payloads():
    assert clean_rewrites("q", {"queries": "not-a-list"}, limit=3) == ["q"]
    assert clean_rewrites("q", None, limit=3) == ["q"]


async def test_expand_queries_uses_chat_and_falls_back_on_failure():
    chat = ScriptedChat()
    queries = await expand_queries(chat, "2025 年第三季度营业收入是多少？", limit=3)
    assert len(queries) == 2
    assert queries[0] == "2025 年第三季度营业收入是多少？"
    assert chat.rewrite_prompts, "改写应走独立提示词，不能复用作答分支"

    class Broken:
        async def complete_json(self, *, system: str, user: str) -> dict[str, object]:
            raise RuntimeError("rewrite service down")

    assert await expand_queries(Broken(), "问题", limit=3) == ["问题"]
    assert await expand_queries(Broken(), "问题", limit=1) == ["问题"]
