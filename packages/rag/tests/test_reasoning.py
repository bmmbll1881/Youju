"""推理层：实体识别、跨片段比较、两跳、区间比较。

这一层决定"答案能不能被算出来"，所以测试集中在三类边界：

1. **识别**：谁在比、比什么、按什么口径（季度/年份/机构/产品，别名归一）；
2. **边界**：可比项不足、单位不同、同实体、基期为零或为负、时间冲突、歧义问句
   —— 一律宁可不答，不做"看起来对"的推测；
3. **校验**：派生结论（差值、百分比）从引用片段重算，算不出来就是错。
"""

import pytest

from evidence_reflective_rag import delta, entities, multihop
from evidence_reflective_rag.comparison import compare, describe, detect
from evidence_reflective_rag.schemas import RetrievalHit, SourceLocation


@pytest.mark.parametrize(
    ("sentence", "kinds"),
    [
        ("2025年第三季度营业收入为100万元。", [entities.YEAR, entities.QUARTER]),
        ("Q3 毛利率为35%。", [entities.QUARTER]),
        ("华兴科技有限公司营业收入为1亿元。", [entities.ORG]),
        ("星辰 X200 营业收入为600万元。", [entities.PRODUCT]),
        ("iPhone 15 销量最好。", [entities.PRODUCT]),
        ("没有任何实体的句子。", []),
    ],
)
def test_extract_recognises_expected_kinds(sentence, kinds):
    assert [entity.kind for entity in entities.extract(sentence)] == kinds


def test_extract_keeps_position_order():
    found = entities.extract("2025年第三季度星辰 X200 营业收入为600万元。")
    assert [entity.text for entity in found] == ["2025年", "第三季度", "星辰 X200"]
    assert found[0].start < found[1].start < found[2].start


@pytest.mark.parametrize(
    ("text", "canonical"),
    [
        ("第三季度", "Q3"),
        ("第3季度", "Q3"),
        ("三季度", "Q3"),
        ("Q3", "Q3"),
        ("q4", "Q4"),
        ("2025年", "2025"),
    ],
)
def test_canonical_normalises_time_aliases(text, canonical):
    entity = entities.extract(text)[0]
    assert entity.canonical == canonical


def test_product_display_keeps_the_original_spelling():
    """展示用原文（带品牌与空格），比较用小写去空白形式。"""
    entity = entities.extract("星辰 X200 营业收入为600万元。")[0]
    assert entity.text == "星辰 X200"
    # 规范化带上品牌：只比型号会把"星辰 X200"和"月华 X200"混成一个
    assert entity.canonical == "星辰/x200"
    assert entity.brand == "星辰"
    assert entity.model == "X200"


def test_org_suffix_is_stripped_for_matching():
    assert entities.core("华兴科技有限公司") == "华兴科技"
    assert entities.core("上海仲裁委员会") == "上海仲裁"


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("星辰 X200", "X200", True),  # 型号是品牌的后缀（比对是对称的，只测一次）
        ("华兴科技", "华兴科技有限公司", True),  # 去掉法律后缀后同一条
        ("上海仲裁委", "上海仲裁委员会", True),
        ("X200", "X300", False),
        ("星辰", "星辰 X200", False),  # 太短，容易误配
        ("", "星辰 X200", False),
    ],
)
def test_same_uses_entity_granularity(left, right, expected):
    assert entities.same(left, right) is expected


@pytest.mark.parametrize(
    ("sentence", "label"),
    [
        ("2025年第三季度毛利率为35%。", "第三季度"),  # 季度优先于年份
        ("2025年星辰 X200 营业收入为600万元。", "星辰 X200"),  # 产品优先于年份
        ("华兴科技有限公司营业收入为1亿元。", "华兴科技有限公司"),
        ("2024年年度营业收入为9000万元。", "2024年"),  # 只有年份时用年份
        ("没有任何标签的句子。", ""),
    ],
)
def test_label_for_prefers_the_most_distinguishing_entity(sentence, label):
    assert entities.label_for(sentence) == label


def test_matches_accepts_aliases_and_rejects_other_entities():
    product = entities.extract("星辰 X200 营业收入为600万元。")[0]
    assert entities.matches(product, "其中 X200 的营收为600万元。")
    assert not entities.matches(product, "其中 X300 的营收为300万元。")

    quarter = entities.extract("第三季度").pop()
    assert entities.matches(quarter, "2025Q3 毛利率为35%。")
    assert not entities.matches(quarter, "2025Q4 毛利率为31%。")


def test_tokens_only_returns_time_entities():
    assert entities.tokens("2025年第三季度星辰 X200") == ["2025", "Q3"]


def test_primary_falls_back_to_the_given_label():
    entity = entities.primary("没有任何实体。", fallback="第三季度")
    assert entity is not None
    assert entity.kind == "literal"
    assert entities.matches(entity, "2025年第三季度的数据")


def test_product_name_without_a_model_number_is_recognised():
    """没有型号的产品名（"星辰 Air"）：中文品牌 + 英文名。"""
    found = entities.extract("星辰 Air 营业收入为300万元。")
    assert [(entity.kind, entity.text) for entity in found] == [(entities.PRODUCT, "星辰 Air")]
    assert found[0].canonical == "星辰/air"


@pytest.mark.parametrize("text", ["Air", "营业收入", "毛利率为 26%", "报告 Report 的附录"])
def test_bare_words_are_not_products(text):
    assert all(entity.kind != entities.PRODUCT for entity in entities.extract(text))


def test_same_model_different_brand_are_different_products():
    """同型号不同品牌是两个产品：只比型号会把它们混成一个。"""
    xing = entities.extract("星辰 X200 营业收入为600万元。")[0]
    yue = entities.extract("月华 X200 营业收入为500万元。")[0]
    assert xing.canonical != yue.canonical
    assert not entities.matches(xing, "月华 X200 营业收入为500万元。")
    assert not entities.matches(yue, "星辰 X200 营业收入为600万元。")


def test_brand_can_be_omitted_when_asking():
    """提问常省略品牌：只写型号时应能命中带品牌的那条。"""
    xing = entities.extract("星辰 X200 营业收入为600万元。")[0]
    assert entities.matches(xing, "X200 的营业收入为600万元。")


def test_brand_prefix_time_word_is_stripped():
    """句子里带时间词时，品牌不能把时间词吞进去。"""
    found = entities.extract("2025年第三季度星辰 X200 营业收入为600万元。")
    product = next(entity for entity in found if entity.kind == entities.PRODUCT)
    assert product.text == "星辰 X200"


def comparison_hit(text: str, index: int) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=f"c{index}",
        text=text,
        contextual_text="doc",
        source=SourceLocation(document_id="d", start=0, end=len(text), section=None),
        dense_score=0.9,
        rank=index,
    )


COMPARISON_QUARTERS = [
    comparison_hit("# Q1\n2025年第一季度毛利率为29%。", 1),
    comparison_hit("# Q2\n2025年第二季度毛利率为32%。", 2),
    comparison_hit("# Q3\n2025年第三季度毛利率为35%。", 3),
    comparison_hit("# Q4\n2025年第四季度毛利率为31%。", 4),
]


@pytest.mark.parametrize(
    ("question", "direction"),
    [
        ("哪个季度毛利率最高？", "max"),
        ("哪一季度毛利率最低？", "min"),
        ("四个季度里营业收入最大的是哪个？", "max"),
        ("哪个季度净利润最少？", "min"),
    ],
)
def test_detect_recognises_comparison_intent(question, direction):
    intent = detect(question)
    assert intent is not None
    assert intent.direction == direction


@pytest.mark.parametrize(
    "question",
    [
        "2025年第三季度毛利率是多少？",  # 普通取值
        "最高值是多少？",  # 没有"哪个"，不是选择题
        "毛利率最高的定义是什么？",
        "",
    ],
)
def test_detect_ignores_non_comparison_questions(question):
    assert detect(question) is None


def test_compare_picks_the_maximum_and_cites_it():
    result = compare("哪个季度毛利率最高？", COMPARISON_QUARTERS)
    assert result is not None
    assert result.headline == "2025年第三季度毛利率为35%。 [S3]"
    assert result.winner.citation == "S3"
    assert len(result.ranked) == 4


def test_answer_keeps_the_conclusion_line_and_adds_a_readable_breakdown():
    """只给一个数字，用户无法判断"最高"是怎么得出来的：必须附全部候选与来源。"""
    result = compare("哪个季度毛利率最高？", COMPARISON_QUARTERS)
    assert result is not None
    lines = result.answer.splitlines()
    assert lines[0] == "2025年第三季度毛利率为35%。 [S3]"
    assert lines[1].startswith("比较明细（毛利率，从高到低）：")
    assert "第三季度 35%" in lines[1]
    assert "第一季度 29%" in lines[1]
    # 明细行要把四个来源都标出来，读到任何一个数字都能回查原文
    for citation in ("S1", "S2", "S3", "S4"):
        assert f"[{citation}]" in lines[1]


def test_breakdown_orders_lowest_first_for_min_questions():
    result = compare("哪个季度毛利率最低？", COMPARISON_QUARTERS)
    assert result is not None
    assert "（毛利率，从低到高）" in result.answer.splitlines()[1]
    assert result.answer.splitlines()[1].index("第一季度 29%") < result.answer.splitlines()[
        1
    ].index("第三季度 35%")


def test_breakdown_drops_labels_when_they_are_not_unique():
    """标签重复（两个"第三季度"）时明细行会自相矛盾，这时只列数值。"""
    hits = [
        comparison_hit("第三季度毛利率为35%。", 1),
        comparison_hit("第三季度毛利率为31%。", 2),
    ]
    result = compare("哪一季度毛利率最高？", hits)
    assert result is not None
    assert "第三季度 35%" not in result.answer


def test_compare_picks_the_minimum():
    result = compare("哪个季度毛利率最低？", COMPARISON_QUARTERS)
    assert result is not None
    assert "29%" in result.answer
    assert result.winner.citation == "S1"


def test_compare_ranks_all_candidates_for_explainability():
    result = compare("哪个季度毛利率最高？", COMPARISON_QUARTERS)
    assert result is not None
    assert [item.display for item in result.ranked] == ["35%", "32%", "31%", "29%"]
    assert "compared 4 candidates" in describe(result)


def test_compare_converts_currency_units():
    """万元与亿元必须折算后才能比较。"""
    hits = [
        comparison_hit("2024年年度营业收入为9000万元。", 1),
        comparison_hit("2025年年度营业收入为1亿元。", 2),
    ]
    result = compare("哪一年营业收入最高？", hits)
    assert result is not None
    assert result.winner.citation == "S2"


def test_compare_refuses_to_mix_percent_and_currency():
    """百分比与金额不可比：只有一类有 2 个以上取值时才比较，否则放弃。"""
    hits = [
        comparison_hit("2025年第三季度毛利率为35%。", 1),
        comparison_hit("2025年第三季度营业收入为100万元。", 2),
    ]
    assert compare("哪个指标最高？", hits) is None


def test_compare_requires_at_least_two_candidates():
    hits = [comparison_hit("2025年第三季度毛利率为35%。", 1)]
    assert compare("哪个季度毛利率最高？", hits) is None


def test_compare_ignores_facts_whose_attribute_is_not_in_the_question():
    """问题问的是毛利率，片段里的营收不能被拿来比较。"""
    hits = [
        comparison_hit("2025年第三季度毛利率为35%。", 1),
        comparison_hit("2025年第三季度营业收入为100万元。", 2),
        comparison_hit("2025年第二季度营业收入为90万元。", 3),
    ]
    result = compare("哪个季度毛利率最高？", hits)
    assert result is None, "毛利率只有一条证据，不应退化成比较营收"


def test_compare_sentence_is_a_whole_original_sentence():
    """结论行必须是原文整句，否则引用校验与事实校验都无从下手。"""
    result = compare("哪个季度毛利率最高？", COMPARISON_QUARTERS)
    assert result is not None
    sentence = result.headline.rsplit(" [S", 1)[0]
    assert sentence in COMPARISON_QUARTERS[2].text
    assert sentence.startswith("2025年第三季度")


def test_compare_uses_trace_describe_for_the_same_candidates():
    result = compare("哪个季度毛利率最高？", COMPARISON_QUARTERS)
    assert result is not None
    assert "第三季度 35%(S3)" in describe(result)


MULTIHOP_QUARTERS = [
    (
        "# 2025年第一季度经营数据\n"
        "2025年第一季度营业收入为80万元。2025年第一季度毛利率为29%。2025年第一季度净利润为12万元。"
    ),
    (
        "# 2025年第二季度经营数据\n"
        "2025年第二季度营业收入为90万元。2025年第二季度毛利率为32%。2025年第二季度净利润为15万元。"
    ),
    (
        "# 2025年第三季度经营数据\n"
        "2025年第三季度营业收入为100万元。2025年第三季度毛利率为35%。2025年第三季度净利润为20万元。"
    ),
    (
        "# 2025年第四季度经营数据\n"
        "2025年第四季度营业收入为95万元。2025年第四季度毛利率为31%。2025年第四季度净利润为18万元。"
    ),
]


def multihop_hits(texts=MULTIHOP_QUARTERS) -> list[RetrievalHit]:
    return [
        RetrievalHit(
            chunk_id=f"c{index}",
            text=text,
            contextual_text="doc",
            source=SourceLocation(document_id="d", start=0, end=len(text), section=None),
            dense_score=0.5,
            rank=index,
        )
        for index, text in enumerate(texts, start=1)
    ]


@pytest.mark.parametrize(
    "question",
    [
        "毛利率最高的季度，营业收入是多少？",
        "哪个季度毛利率最高，它的营业收入是多少？",
        "净利润最高的那个季度，它的营业收入是多少？",
        "毛利率最高的季度营业收入是多少？",
    ],
)
def test_detect_splits_comparison_and_follow_up(question):
    plan = multihop.detect(question)
    assert plan is not None
    assert plan.direction in {"max", "min"}
    assert plan.comparison_scope
    assert plan.followup


@pytest.mark.parametrize(
    "question",
    [
        "哪个季度毛利率最高？",  # 单跳比较
        "2025年第三季度毛利率是多少？",  # 普通取值
        "哪个季度毛利率最高，各季度营业收入分别是多少？",  # 并列实体
        "毛利率最高、净利润最低的那个季度，营业收入是多少？",  # 一句挑了两个极值
        "",
    ],
)
def test_detect_ignores_single_hop_multi_entity_and_ambiguous_questions(question):
    assert multihop.detect(question) is None


def test_detect_keeps_multi_attribute_follow_ups():
    """多属性第二跳是合法的："营业收入和净利润分别是多少"。"""
    plan = multihop.detect("毛利率最高的季度，营业收入和净利润分别是多少？")
    assert plan is not None
    assert plan.followup.startswith("营业收入和净利润")


def test_resolve_answers_both_hops_from_original_sentences():
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits())
    assert result is not None
    assert result.answer is not None
    lines = result.answer.splitlines()
    assert lines[0].startswith("2025年第三季度毛利率为35%。")
    assert lines[1].startswith("2025年第三季度营业收入为100万元。")
    assert result.winner.label == "第三季度"
    assert len(result.values) == 1 and result.values[0].attribute == "营业收入"


def test_resolve_answers_multiple_follow_up_attributes_in_asked_order():
    """一次取两个属性：按用户提问顺序出行，每行都是原文整句 + 自己的引用。"""
    plan = multihop.detect("毛利率最高的季度，净利润和营业收入分别是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits())
    assert result is not None
    assert result.answer is not None
    lines = result.answer.splitlines()
    assert [line.split("。")[0] for line in lines[1:]] == [
        "2025年第三季度净利润为20万元",
        "2025年第三季度营业收入为100万元",
    ]
    assert [item.attribute for item in result.values] == ["净利润", "营业收入"]


def test_resolve_follows_the_lowest_quarter_not_the_first_hit():
    """反向极值 + 第二跳：取最低季度（Q1）的营业收入，不能把 Q3 的值带出来。"""
    plan = multihop.detect("哪个季度毛利率最低，它的营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits())
    assert result is not None
    assert result.answer is not None
    assert "第一季度净利润为12万元" not in result.answer
    assert "第一季度毛利率为29%" in result.answer
    assert "第一季度营业收入为80万元。" in result.answer


def test_follow_up_matches_entity_aliases():
    """实体别名必须归一："Q3"、"第3季度"、"第三季度" 是同一个季度。"""
    texts = [
        "2025年第一季度毛利率为29%。2025年第一季度营业收入为80万元。",
        "2025Q2毛利率为32%。2025Q2营业收入为90万元。",
        "2025年第3季度毛利率为35%。2025年第3季度营业收入为100万元。",
    ]
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits(texts))
    assert result is not None
    assert result.answer is not None
    assert "第3季度营业收入为100万元" in result.answer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2025年第三季度", ["2025", "Q3"]),
        ("Q3", ["Q3"]),
        ("2025年第3季度", ["2025", "Q3"]),
        ("三季度", ["Q3"]),
        ("2024年度", ["2024"]),
        ("没有任何实体", []),
    ],
)
def test_entity_tokens_normalise_aliases(text, expected):
    assert multihop.entity_tokens(text) == expected


def test_follow_up_prefers_the_winning_chunk_for_the_same_entity():
    """同一季度分散在两个片段时，第二跳必须读第一跳胜出的那个片段。"""
    texts = [
        "2025年第三季度毛利率为29%。2025年第三季度营业收入为80万元。",
        "2025年第三季度毛利率为35%。2025年第三季度营业收入为100万元。",
    ]
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits(texts))
    assert result is not None
    assert result.answer is not None
    assert "营业收入为100万元" in result.answer
    assert result.values[0].citation == "S2"


def test_follow_up_is_restricted_to_the_winner_chunk():
    """实体抽不出来时，只能读第一跳命中的那个片段。"""
    texts = [
        "毛利率为35%。",
        "毛利率为29%。营业收入为100万元。",
    ]
    plan = multihop.detect("毛利率最高的那个季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits(texts))
    # 胜出片段里没有营业收入 -> 宁可空答案，也不要拿另一片段的值顶上
    assert result is not None
    assert result.answer is None
    assert result.values == ()
    assert result.missing == ("营业收入",)


def test_missing_second_hop_returns_no_answer():
    """问的第二跳属性不在任何片段里：返回空答案，由调用方拒答。"""
    plan = multihop.detect("毛利率最高的季度，研发费用是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits())
    assert result is not None
    assert result.answer is None
    assert result.missing == ()
    assert "研发费用" in result.reason
    assert "hop2" in multihop.describe(result)


def test_follow_up_with_a_conflicting_period_is_rejected():
    """第二跳写了别的时间（2024 年），不能把 2025 年的值端上去。"""
    plan = multihop.detect("毛利率最高的季度，2024年的营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits())
    assert result is not None
    assert result.answer is None
    assert "2024" in result.reason


def test_follow_up_restating_the_same_period_is_accepted():
    plan = multihop.detect("毛利率最高的季度，第三季度的营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits())
    assert result is not None
    assert result.answer is not None
    assert "营业收入为100万元" in result.answer


def test_single_line_when_the_follow_up_asks_the_compared_attribute():
    """第二跳问的就是第一跳比较的属性：一行结论已经答到了。"""
    plan = multihop.detect("毛利率最高的季度，它的毛利率是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits())
    assert result is not None
    assert result.answer == result.first.headline
    assert result.values == ()


def test_first_hop_without_two_candidates_gives_up():
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    assert multihop.resolve(plan, multihop_hits(MULTIHOP_QUARTERS[:1])) is None


def test_resolve_handles_empty_hits():
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    assert multihop.resolve(plan, []) is None


def test_describe_records_both_hops_for_trace():
    plan = multihop.detect("毛利率最高的季度，营业收入是多少？")
    assert plan is not None
    result = multihop.resolve(plan, multihop_hits())
    assert result is not None
    detail = multihop.describe(result)
    assert "compared 4 candidates" in detail
    assert "营业收入=100万" in detail


DELTA_QUARTERS = [
    "2025年第一季度营业收入为80万元。2025年第一季度毛利率为29%。",
    "2025年第二季度营业收入为90万元。2025年第二季度毛利率为32%。",
    "2025年第三季度营业收入为100万元。2025年第三季度毛利率为35%。",
    "2025年第四季度营业收入为95万元。2025年第四季度毛利率为31%。",
]


def delta_hits(texts=DELTA_QUARTERS) -> list[RetrievalHit]:
    return [
        RetrievalHit(
            chunk_id=f"c{index}",
            text=text,
            contextual_text="doc",
            source=SourceLocation(document_id="d", start=0, end=len(text), section=None),
            dense_score=0.5,
            rank=index,
        )
        for index, text in enumerate(texts, start=1)
    ]


@pytest.mark.parametrize(
    "question",
    [
        "第三季度比第二季度营业收入增长多少？",
        "第三季度营业收入比第二季度增长百分之多少？",
        "第四季度毛利率比第三季度高多少？",
        "第二季度比第三季度营业收入下降多少？",
    ],
)
def test_detect_recognises_interval_comparisons(question):
    plan = delta.detect(question)
    assert plan is not None
    assert (plan.left.text, plan.right.text) in {
        ("第三季度", "第二季度"),
        ("第四季度", "第三季度"),
        ("第二季度", "第三季度"),
    }


@pytest.mark.parametrize(
    "question",
    [
        "2025年第三季度营业收入是多少？",  # 没有比较词
        "第三季度比第二季度营业收入是多少？",  # 没有增减词
        "哪个季度毛利率最高？",  # 极值比较，不是区间比较
        "第三季度。",  # 没有可比对象
    ],
)
def test_detect_ignores_non_interval_questions(question):
    assert delta.detect(question) is None


def test_detect_needs_exactly_two_entities():
    assert delta.detect("第一季度比第二季度比第三季度的营业收入增长多少？") is None


def test_compute_reports_growth_with_difference_and_percentage():
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    outcome = delta.compute(plan, delta_hits())
    result = outcome.result
    assert result is not None
    assert result.direction == "增长"
    assert result.diff_text == "10万元"
    assert result.pct == pytest.approx(11.11, abs=0.01)


def test_compute_follows_the_data_when_the_question_assumes_growth():
    """问"增长多少"但数据是下降：答案必须说下降，不能顺着提问编方向。"""
    plan = delta.detect("第二季度比第三季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, delta_hits()).result
    assert result is not None
    assert result.direction == "下降"
    assert result.pct == pytest.approx(10.0, abs=0.01)


def test_percentage_attributes_report_points_and_relative_change():
    """毛利率 31% vs 35%：差 4 个百分点，相对降幅 11.43%。"""
    plan = delta.detect("第四季度毛利率比第三季度高多少？")
    assert plan is not None
    result = delta.compute(plan, delta_hits()).result
    assert result is not None
    assert result.diff_text == "4个百分点"
    assert result.pct_text == "相对降幅11.43%"


def test_equal_values_render_as_flat():
    hits = delta_hits(
        [
            "2025年第二季度营业收入为100万元。",
            "2025年第三季度营业收入为100万元。",
        ]
    )
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, hits).result
    assert result is not None
    assert result.direction == "持平"
    assert result.pct is None
    assert "持平" in result.derived_line()
    assert "差值为零" in result.derived_line()


def test_zero_base_skips_the_percentage():
    """基期为零：增幅无意义，只报差值并注明原因。"""
    hits = delta_hits(
        [
            "2025年第二季度营业收入为0万元。",
            "2025年第三季度营业收入为100万元。",
        ]
    )
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, hits).result
    assert result is not None
    assert result.pct is None
    assert "基期为零" in result.note
    assert "不计增幅" in result.derived_line()


def test_negative_base_skips_the_percentage():
    """负基期（亏损）：-30 万到 20 万，增幅是 +166% 还是 -166% 没有公认口径。"""
    hits = delta_hits(
        [
            "2025年第一季度净利润为-30万元。",
            "2025年第二季度净利润为20万元。",
        ]
    )
    plan = delta.detect("第二季度比第一季度净利润增长多少？")
    assert plan is not None
    result = delta.compute(plan, hits).result
    assert result is not None
    assert result.pct is None
    assert "基期为负" in result.note
    assert result.diff_text == "50万元"


def test_uncomparable_units_are_refused():
    hits = delta_hits(["2025年第二季度毛利为32%。", "2025年第三季度毛利为100万元。"])
    plan = delta.detect("第三季度比第二季度毛利增长多少？")
    assert plan is not None
    outcome = delta.compute(plan, hits)
    assert outcome.result is None
    assert "different units" in outcome.reason


def test_same_entity_on_both_sides_is_refused():
    plan = delta.detect("第三季度比第三季度营业收入增长多少？")
    assert plan is not None
    outcome = delta.compute(plan, delta_hits())
    assert outcome.result is None
    assert "same entity" in outcome.reason


def test_missing_side_names_what_is_missing():
    plan = delta.detect("第三季度比第五季度营业收入增长多少？")
    if plan is None:  # 第五季度不是合法季度实体，直接识别失败也算合理
        return
    outcome = delta.compute(plan, delta_hits())
    assert outcome.result is None
    assert "第五季度" in outcome.reason


def test_multiple_attributes_are_refused():
    plan = delta.detect("第三季度比第二季度营业收入和毛利率增长多少？")
    assert plan is not None
    outcome = delta.compute(plan, delta_hits())
    assert outcome.result is None
    assert "several attributes" in outcome.reason


def test_answer_keeps_sources_and_the_derived_line():
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, delta_hits()).result
    assert result is not None
    lines = result.answer().splitlines()
    assert lines[0].startswith("2025年第三季度营业收入为100万元。")
    assert lines[1].startswith("2025年第二季度营业收入为90万元。")
    assert lines[2].startswith("第三季度营业收入较第二季度增长10万元，增幅11.11%。")
    assert "[S3]" in lines[2] and "[S2]" in lines[2]


def test_both_periods_may_live_in_the_same_chunk():
    """两期落在同一个片段里：两条来源句都保留，引用指向同一个 [S1]。"""
    hits = delta_hits(["2025年第三季度营业收入为100万元。2025年第二季度营业收入为90万元。"])
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, hits).result
    assert result is not None
    lines = result.source_lines()
    assert len(lines) == 2
    assert all(line.endswith("[S1]") for line in lines)
    assert result.citations() == ("S1",)


DELTA_CHUNK = "2025年第三季度营业收入为100万元。2025年第二季度营业收入为90万元。"
DELTA_GOOD = "第三季度营业收入较第二季度增长10万元，增幅11.11%。"


def test_verify_accepts_a_correct_derived_line():
    assert delta.verify_line(DELTA_GOOD, DELTA_CHUNK) == []


def test_verify_rejects_a_wrong_difference():
    problems = delta.verify_line("第三季度营业收入较第二季度增长12万元，增幅11.11%。", DELTA_CHUNK)
    assert problems and "does not match" in problems[0]


def test_verify_rejects_a_wrong_percentage():
    problems = delta.verify_line("第三季度营业收入较第二季度增长10万元，增幅20%。", DELTA_CHUNK)
    assert any("percentage" in problem for problem in problems)


def test_verify_rejects_a_flat_claim_when_values_differ():
    problems = delta.verify_line("第三季度营业收入较第二季度持平，差值为零。", DELTA_CHUNK)
    assert problems and "flat" in problems[0]


def test_verify_rejects_a_false_base_note():
    problems = delta.verify_line(
        "第三季度营业收入较第二季度增长10万元（基期为零，不计增幅）。", DELTA_CHUNK
    )
    assert any("base period is zero" in problem for problem in problems)


def test_verify_rejects_unparseable_derived_text():
    assert delta.verify_line("第三季度营业收入比第二季度好看一些。", DELTA_CHUNK) == [
        "derived claim does not match a known delta format"
    ]


def test_parse_line_roundtrips_the_rendered_text():
    plan = delta.detect("第三季度比第二季度营业收入增长多少？")
    assert plan is not None
    result = delta.compute(plan, delta_hits()).result
    assert result is not None
    parsed = delta.parse_line(result.derived_line(), "营业收入")
    assert parsed is not None
    assert parsed.left_text == "第三季度"
    assert parsed.right_text == "第二季度"
    assert parsed.diff == pytest.approx(100000)
    assert parsed.pct == pytest.approx(11.11, abs=0.01)


# ---------------------------------------------------------------- 排名区间比较（第一名 vs 第二名）


def test_detect_rank_needs_second_place_wording():
    assert delta.detect_rank("毛利率最高的季度比第二名高多少？") is not None
    assert delta.detect_rank("哪个季度净利润最高，比第二名高多少？") is not None
    # 点名了具体实体：不是排名比较，交给普通区间比较/各自拒答
    assert delta.detect_rank("第三季度毛利率比第二名高多少？") is None
    assert delta.detect_rank("毛利率最高的季度是多少？") is None
    assert delta.detect_rank("第三季度比第二季度营业收入增长多少？") is None


def test_compute_ranked_answers_first_vs_second():
    plan = delta.detect_rank("毛利率最高的季度比第二名高多少？")
    assert plan is not None
    result = delta.compute_ranked(plan, delta_hits()).result
    assert result is not None
    assert result.left.label == "第三季度"
    assert result.right.label == "第二季度"
    assert result.diff_text == "3个百分点"
    assert result.pct_text == "相对增幅9.38%"


def test_compute_ranked_refuses_with_fewer_than_two_values():
    plan = delta.detect_rank("毛利率最高的季度比第二名高多少？")
    assert plan is not None
    outcome = delta.compute_ranked(plan, delta_hits(DELTA_QUARTERS[:1]))
    assert outcome.result is None
    assert "two comparable values" in outcome.reason


def test_resolve_routes_rank_first_and_pair_second():
    ranked = delta.resolve("毛利率最高的季度比第二名高多少？", delta_hits())
    assert ranked is not None and ranked[0] == "rank"
    paired = delta.resolve("第三季度比第二季度营业收入增长多少？", delta_hits())
    assert paired is not None and paired[0] == "pair"
    assert delta.resolve("第三季度营业收入是多少？", delta_hits()) is None


def test_is_interval_only_classifies():
    assert delta.is_interval("毛利率最高的季度比第二名高多少？")
    assert delta.is_interval("第三季度比第二季度营业收入增长多少？")
    assert not delta.is_interval("第三季度营业收入是多少？")
