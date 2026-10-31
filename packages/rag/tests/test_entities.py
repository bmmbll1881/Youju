"""实体识别：时间 / 机构 / 产品，以及"粒度匹配"。

关键取舍：

- 机构必须带法律后缀才算（否则"利润中心"也会被当成实体）；
- 产品必须是"字母 + 数字"的型号（``X100`` / ``iPhone 15``），纯数字与年份不算；
- 粒度匹配允许"短的一侧是长的一侧的前缀/后缀"，但短的一侧至少 3 个字符——
  ``X200`` ⊂ ``星辰X200``、``华兴科技`` ⊂ ``华兴科技有限公司`` 成立，``星辰`` 不成立。
"""

import pytest

from evidence_reflective_rag import entities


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
        ("星辰 X200", "X200", True),  # 型号是品牌的后缀
        ("X200", "星辰 X200", True),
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
