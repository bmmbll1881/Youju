"""事实级数字校验：属性-数值绑定、中文数字归一化、单位等价。

这些断言同时守住"别漏报"和"别误报"：
漏报会让错误答案通过（张冠李戴），误报会把正确答案判死（用户直接看不到答案）。
"""

import pytest

from evidence_reflective_rag.factcheck import (
    check_claim,
    extract_facts,
    normalize_numbers,
    values_in,
)

# ---------------------------------------------------------------- 归一化


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("继续有效三年", "继续有效3年"),
        ("持续超过三十日", "持续超过30日"),
        ("五个工作日内", "5个工作日内"),
        ("一百二十万元", "120万元"),
        # 非量词语境的中文数字不能动："一般/一致/万一"
        ("一般情况", "一般情况"),
        ("一致同意", "一致同意"),
        ("以防万一", "以防万一"),
        # LLM 常输出"120 万元"，单位前的空格必须合并，否则单位会被切掉
        ("营收为 120 万元", "营收为 120万元"),
        ("毛利率为 35 ％", "毛利率为 35%"),
        ("金额为 1,000 元", "金额为 1000元"),
    ],
)
def test_normalize_numbers(text, expected):
    assert normalize_numbers(text) == expected


# ---------------------------------------------------------------- 抽取


def test_values_in_ignores_years_and_quarters():
    """年份/季度属于时间约束，不能混进事实数值，否则每句话都会多一条假报警。"""
    assert values_in("2025年第三季度营业收入为100万元") == ["100万"]


def test_values_in_normalizes_chinese_numerals():
    # 数值 token 只认金额与百分比单位；"年"这类量词不进入 token，靠数字区分
    assert values_in("保密义务继续有效三年") == ["3"]


@pytest.mark.parametrize(
    ("text", "attribute"),
    [
        ("2025年第三季度毛利率为35%", "毛利率"),
        ("2025年第三季度研发费用为8万元", "研发费用"),
        ("公司前五大客户收入占比约为60%", "五大客户收入占比"),
        ("保密义务在合同终止后继续有效3年", "同终止后继续有效"),
    ],
)
def test_attribute_before_stops_at_time_phrases_and_cues(text, attribute):
    facts = extract_facts(text)
    assert facts, text
    assert facts[0].attribute == attribute


def test_extract_facts_returns_one_fact_per_number():
    facts = extract_facts("毛利率为35%，研发费用为8万元")
    assert [(fact.attribute, fact.value) for fact in facts] == [
        ("毛利率", "35%"),
        ("研发费用", "8万"),
    ]


def test_extract_facts_skips_years():
    facts = extract_facts("2025年第三季度毛利率为35%")
    assert len(facts) == 1
    assert facts[0].value == "35%"


# ---------------------------------------------------------------- 一致性


CHUNK = (
    "2025年第三季度毛利率为35%。"
    "2025年第三季度研发费用为8万元。"
    "保密义务在合同终止后继续有效三年。"
    "甲方应在合同签署后五个工作日内支付首期款项人民币50万元。"
)


def test_correct_claims_pass():
    for claim in [
        "2025年第三季度毛利率为35%",
        "2025年第三季度研发费用为8万元",
        "保密义务在合同终止后继续有效三年",
        "甲方应在合同签署后五个工作日内支付首期款项人民币50万元",
    ]:
        assert check_claim(claim, CHUNK) == [], claim


def test_number_attached_to_the_wrong_attribute_is_rejected():
    """核心场景：两个数字都在证据里，但配错了属性。

    旧实现只查"值是否出现"，这种错误必然漏过。
    """
    issues = check_claim("2025年第三季度毛利率为8万元", CHUNK)
    assert len(issues) == 1
    assert issues[0].attribute == "毛利率"
    assert issues[0].claimed == "8万"
    assert "35%" in issues[0].supported
    assert "毛利率" in issues[0].reason


def test_wrong_chinese_numeral_is_rejected():
    issues = check_claim("保密义务在合同终止后继续有效五年", CHUNK)
    assert len(issues) == 1
    assert issues[0].claimed == "5"
    assert "3" in issues[0].supported


def test_equivalent_units_are_accepted():
    """100万元 与 100万 是同一个值；8元 与 8万元 不是。"""
    assert check_claim("首期款项为50万元", CHUNK) == []
    assert check_claim("首期款项为500万元", CHUNK) != []


def test_value_missing_from_evidence_is_reported():
    issues = check_claim("2025年第三季度毛利率为53%", CHUNK)
    assert len(issues) == 1


def test_bare_number_without_attribute_falls_back_to_existence_check():
    """没有可锚定的属性词时退回存在性检查，避免解析失败就误报。"""
    assert check_claim("共 35%", CHUNK) == []
    assert check_claim("共 77%", CHUNK) != []


def test_attribute_absent_from_chunk_falls_back_to_existence_check():
    """属性词被改写（引用里没有同样的词）时不做强判断，只查值是否存在。"""
    assert check_claim("净资产收益率为35%", CHUNK) == []


def test_claim_without_numbers_is_ignored():
    assert check_claim("合同未约定自动续约期限", CHUNK) == []


def test_multiple_facts_report_each_inconsistency():
    issues = check_claim("毛利率为8万元，研发费用为35%", CHUNK)
    assert len(issues) == 2


def test_same_sentence_with_two_attributes_is_not_cross_matched():
    """一句话里有两个属性时，值不能互相借用（按句子取值的老做法会漏掉这种错）。"""
    chunk = "2025年第三季度营收为100万元，成本为60万元。"
    assert check_claim("2025年第三季度营收为100万元", chunk) == []

    issues = check_claim("2025年第三季度营收为60万元", chunk)
    assert len(issues) == 1
    assert issues[0].claimed == "60万"
    assert "100万" in issues[0].supported
