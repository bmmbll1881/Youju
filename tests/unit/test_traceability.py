"""单元测试：门控、四阶段校验、派生重算、失败归因、受约束生成与降级。"""

from __future__ import annotations

import pytest

from youju.domain.traceability import (
    SYSTEM_PROMPT,
    GateThresholds,
    GenerationError,
    ModelAbstained,
    attribution,
    evaluate_gate,
    extract_constraints,
    extractive_fallback,
    grounded_generate,
    parse_claims,
    render_answer,
    verify_claims,
)
from youju.ports import Claim, Evidence, SourceRef

pytestmark = pytest.mark.unit

REPORT_TEXT = (
    "2025年第三季度营业收入为100万元。2025年第二季度营业收入为90万元。2025年第三季度毛利率为35%。"
)


def evidence(
    citation_id: str = "S1",
    text: str = REPORT_TEXT,
    score: float = 0.90,
    channels: tuple[str, ...] = (),
) -> Evidence:
    return Evidence(
        citation_id=citation_id,
        chunk_id=f"chunk-{citation_id}",
        text=text,
        source=SourceRef(document_id="doc-1", filename="report.md", page_no=3),
        dense_score=score,
        channels=channels,
    )


def thresholds(min_score: float = 0.10, min_margin: float = 0.05) -> GateThresholds:
    return GateThresholds(min_score=min_score, min_margin=min_margin)


class StubChat:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.kwargs: dict[str, str] = {}

    async def complete_json(self, *, system: str, user: str) -> dict:
        self.kwargs = {"system": system, "user": user}
        return self.payload


# ---------------------------------------------------------------- 归因与约束


def test_attribution_known_and_unknown():
    known = attribution("low_score", "0.123 < 0.200")
    assert known["failure_type"] == "low_score"
    assert known["detail"] == "0.123 < 0.200"
    assert known["root_cause"] and known["suggested_strategy"]
    unknown = attribution(None, "")
    assert unknown["failure_type"] == "unknown"
    assert unknown["root_cause"] == "未分类失败"


def test_attribution_covers_every_failure_type():
    from typing import get_args

    from youju.ports import FailureType

    for failure_type in get_args(FailureType):
        info = attribution(failure_type, "x")
        assert info["failure_type"] == failure_type
        assert info["root_cause"] != "未分类失败"


def test_extract_constraints_deduplicates_time_and_model():
    tokens = extract_constraints("AB-12 在 2025 年第三季度的营业收入是多少？AB-12")
    assert "AB-12" in tokens
    assert len(tokens) == len(set(tokens))
    assert any("2025" in token for token in tokens)


# ---------------------------------------------------------------- 门控


def test_gate_no_evidence():
    decision = evaluate_gate([], question="营业收入", thresholds=thresholds())
    assert decision.route == "abstain"
    assert decision.failure_type == "no_evidence"
    assert decision.evidence == ()


def test_gate_low_score():
    decision = evaluate_gate([evidence(score=0.05)], question="营业收入", thresholds=thresholds())
    assert decision.route == "abstain"
    assert decision.failure_type == "low_score"
    assert "0.050" in decision.reason


def test_gate_low_margin_becomes_clarify():
    decision = evaluate_gate(
        [evidence("S1", score=0.90), evidence("S2", score=0.88)],
        question="营业收入",
        thresholds=thresholds(),
    )
    assert decision.route == "clarify"
    assert decision.failure_type == "low_margin"


def test_gate_missing_entity_constraint():
    decision = evaluate_gate(
        [evidence()], question="2024 年营业收入是多少？", thresholds=thresholds()
    )
    assert decision.route == "abstain"
    assert decision.failure_type == "missing_entity"
    assert "2024" in decision.reason


@pytest.mark.parametrize(
    ("question_time", "evidence_time", "expected_route"),
    [
        ("2025 年", "2025年", "answer"),
        ("2025年", "2025\u3000年", "answer"),
        ("2025 年", "2024年", "abstain"),
        ("2025 年第 三 季度", "2025年第三季度", "answer"),
        ("第三季度", "第\u3000三季\n度", "answer"),
        ("2025 年第 三 季度", "2025年第二季度", "abstain"),
        ("Q 3", "q3", "answer"),
        ("Q3", "q 2", "abstain"),
        ("Q30", "Q 30", "abstain"),
        ("Q3１", "Q 3１", "abstain"),
    ],
)
def test_gate_normalizes_time_whitespace(question_time, evidence_time, expected_route):
    decision = evaluate_gate(
        [evidence(text=f"{evidence_time}营业收入为100万元。")],
        question=f"{question_time}营业收入是多少？",
        thresholds=thresholds(),
    )
    assert decision.route == expected_route


def test_gate_keeps_retrieval_order_instead_of_resorting():
    """排序权归检索（RRF + 精排），门控不得按 dense 再排一次。

    词法强命中的片段 dense 可能是 0，一旦按 dense 重排就会被判成低分拒答。
    """
    best = evidence("S1", score=0.40)  # 检索排第一（例如词法强命中），语义分并不最高
    worse = evidence("S2", score=0.95)
    decision = evaluate_gate([best, worse], question="营业收入", thresholds=thresholds())
    assert [item.citation_id for item in decision.evidence] == ["S1", "S2"]
    # 分差为负恰恰证明用的是检索顺序；旧实现会按 dense 重排后直接 answer
    assert decision.failure_type == "low_margin"


def test_gate_uses_rerank_score_when_present():
    """有精排分时按精排分判门控：0.9 的余弦在精排判为不相关时也必须拒答。"""
    item = evidence("S1", score=0.90).with_rerank(0.05)
    decision = evaluate_gate([item], question="营业收入", thresholds=thresholds())
    assert decision.route == "abstain"
    assert decision.failure_type == "low_score"
    assert "rerank" in decision.reason


def test_gate_lexical_high_coverage_passes_independent_threshold():
    item = evidence(text="alpha beta gamma", score=0.0, channels=("bm25",))
    decision = evaluate_gate(
        [item], question="alpha beta gamma", thresholds=GateThresholds(1.1, 0.0)
    )
    assert decision.route == "answer"


def test_gate_lexical_low_coverage_abstains_independent_threshold():
    item = evidence(text="alpha unrelated", score=0.99, channels=("bm25",))
    decision = evaluate_gate(
        [item], question="alpha beta gamma", thresholds=GateThresholds(0.0, 0.0)
    )
    assert decision.route == "abstain"
    assert decision.failure_type == "low_score"
    assert "lexical" in decision.reason
    assert "0.333" in decision.reason
    assert "0.600" in decision.reason


@pytest.mark.parametrize(
    ("text", "rerank", "route"),
    [
        ("alpha beta gamma", 0.0, "abstain"),
        ("unrelated", 0.9, "answer"),
    ],
)
def test_gate_rerank_takes_priority_over_lexical(text, rerank, route):
    item = evidence(text=text, score=0.0, channels=("bm25",)).with_rerank(rerank)
    decision = evaluate_gate(
        [item], question="alpha beta gamma", thresholds=GateThresholds(0.2, 0.0)
    )
    assert decision.route == route
    if route == "abstain":
        assert decision.failure_type == "low_score"
        assert "rerank" in decision.reason
        assert "0.000" in decision.reason
        assert "0.200" in decision.reason


@pytest.mark.parametrize("channels", [(), ("dense",), ("dense", "bm25")])
def test_gate_dense_uses_semantic_threshold(channels):
    item = evidence(text="alpha beta gamma", score=0.1, channels=channels)
    decision = evaluate_gate(
        [item], question="alpha beta gamma", thresholds=GateThresholds(0.2, 0.0, 0.0)
    )
    assert decision.failure_type == "low_score"
    assert "dense" in decision.reason
    assert "0.100" in decision.reason
    assert "0.200" in decision.reason


def test_gate_margin_uses_channel_signals_and_preserves_order():
    first = evidence("S1", "alpha beta gamma", 0.0, ("bm25",))
    second = evidence("S2", "unrelated", 0.9, ("dense",))
    decision = evaluate_gate(
        [first, second], question="alpha beta gamma", thresholds=GateThresholds(0.2, 0.2)
    )
    assert decision.evidence == (first, second)
    assert decision.failure_type == "low_margin"
    assert "0.100" in decision.reason
    assert "0.200" in decision.reason
    assert "lexical, dense" in decision.reason


def test_gate_lexical_without_content_terms_has_zero_overlap():
    decision = evaluate_gate(
        [evidence(channels=("bm25",))], question="123", thresholds=GateThresholds(0.0, 0.0)
    )
    assert decision.failure_type == "low_score"
    assert "lexical" in decision.reason
    assert "0.000" in decision.reason


# ---------------------------------------------------------------- 四阶段校验


@pytest.mark.parametrize(
    ("channels", "rerank", "signal"),
    [
        ((), None, "dense"),
        (("dense", "bm25"), None, "dense"),
        (("bm25",), None, "lexical"),
        (("bm25",), 0.0, "rerank"),
    ],
)
def test_evidence_gate_signal_round_trip(channels, rerank, signal):
    item = evidence(score=0.0, channels=channels)
    if rerank is not None:
        item = item.with_rerank(rerank)
    payload = item.to_dict()
    assert payload["gate_signal"] == signal
    assert payload["gate_score"] == 0.0
    assert Evidence.from_dict(payload) == item


@pytest.mark.parametrize("rerank", [None, 0.0, 0.9])
def test_evidence_missing_gate_signal_falls_back_to_rerank_or_dense(rerank):
    item = evidence(channels=("bm25",))
    if rerank is not None:
        item = item.with_rerank(rerank)
    payload = item.to_dict()
    del payload["gate_signal"]
    restored = Evidence.from_dict(payload)
    expected = "rerank" if rerank is not None else "dense"
    assert restored.gate_signal == expected
    assert restored.to_dict()["gate_signal"] == expected
    assert restored.channels == ("bm25",)


@pytest.mark.parametrize(
    ("text", "source_text"),
    [
        ("2025年第三季度营业收入为100万元。", REPORT_TEXT),
        ("2025年第三季度营业收入为一百万元。", REPORT_TEXT),
        ("二〇二五年第三季度营业收入为一百万元。", REPORT_TEXT),
        ("有效期为三十天。", "有效期为30天。"),
        ("有效期为30天。", "有效期为三十天。"),
        ("营业收入为一亿三千万。", "营业收入为一亿三千万元。"),
        ("合同有效期为30天。", "本合同有效期为30天。"),
        ("报销上限为600元。", "报销上限：600元。"),
        ("退款比例为百分之三十。", "退款比例为30%。"),
    ],
)
def test_verify_claims_accepts_grounded_claim(text, source_text):
    claim = Claim(text, ("S1",))
    report = verify_claims(
        [claim], [evidence(text=source_text)], coverage_threshold=0.50, derived_tolerance=0.02
    )
    assert report.ok, report.failures


def test_verify_claims_rejects_missing_and_out_of_range_citation():
    missing = verify_claims(
        [Claim("营业收入为100万元。", ())],
        [evidence()],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not missing.ok
    assert "缺少 [Sx] 引用" in missing.failures[0]

    out_of_range = verify_claims(
        [Claim("营业收入为100万元。", ("S9",))],
        [evidence()],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not out_of_range.ok
    assert "引用越界" in out_of_range.failures[0]


@pytest.mark.parametrize(
    "text",
    [
        "公司在海外设立全资子公司并开展并购。",
        "2025年公司完成了对子公司的收购。",
        "2025年公司完成了对三家子公司的收购。",
    ],
)
def test_verify_claims_rejects_unsupported_text(text):
    claim = Claim(text, ("S1",))
    source = evidence(text="2025年公司发布年报。")
    report = verify_claims([claim], [source], coverage_threshold=0.50, derived_tolerance=0.02)
    assert not report.ok
    assert "覆盖率不足" in report.failures[0]


def test_unspecified_claim_is_exempt_from_coverage_but_not_from_numbers():
    """「未明确规定」本身就是在说证据里没这句话，不适用覆盖率；夹带数值照样拦。"""
    source = evidence(text="一线城市住宿上限为 600 元。")
    honest = verify_claims(
        [Claim("文档未明确规定住宿费能否报销。", ("S1",))],
        [source],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert honest.ok, honest.failures

    smuggled = verify_claims(
        [Claim("文档未明确规定住宿上限为 800 元。", ("S1",))],
        [source],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not smuggled.ok
    assert "800" in smuggled.failures[0]


def test_deictic_year_words_are_not_treated_as_numeric_quantities():
    """「下一年 / 上一年 / 这一年」不是数量「1 年」，证据没写「一年」也不该误拒。"""
    unspec = verify_claims(
        [Claim("文档未明确规定年假能否结转至下一年。", ("S1",))],
        [evidence(text="员工享有带薪年假。年假当年有效。")],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert unspec.ok, unspec.failures

    grounded = verify_claims(
        [Claim("年假当年有效，不可结转至下一年。", ("S1",))],
        [evidence(text="年假当年有效，不可结转。")],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert grounded.ok, grounded.failures

    real_one_year = verify_claims(
        [Claim("年假有效期为一年。", ("S1",))],
        [evidence(text="年假有效期为两年。")],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not real_one_year.ok
    assert any("数值 一" in failure for failure in real_one_year.failures)


@pytest.mark.parametrize(
    ("text", "source_text", "amount"),
    [
        ("2025年第三季度营业收入为999万元。", REPORT_TEXT, "999"),
        ("有效期为三十天。", "有效期为31天。", "三十"),
        ("营业收入为一亿元。", "营业收入为一亿三千万。", "一亿"),
        ("营业收入为一亿三千万。", "营业收入为一亿元。", "一亿三千万"),
        ("退款比例为百分之三十。", "退款比例为百分之四十。", "三十"),
        ("证书有效期为两年。", "证书有效期为2月。", "两"),
    ],
)
def test_verify_claims_rejects_number_not_in_evidence(text, source_text, amount):
    report = verify_claims(
        [Claim(text, ("S1",))],
        [evidence(text=source_text)],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not report.ok
    assert any(f"数值 {amount}" in failure for failure in report.failures)


@pytest.mark.parametrize(
    ("text", "source_text"),
    [
        ("2025年第三季度毛利率为100万元。", REPORT_TEXT),
        ("营业收入为100万元，研发支出为100万元。", "营业收入为100万元，研发支出为90万元。"),
        ("研发支出为100万元。", "研发支出。100万元。"),
        ("华东区域直营网点补贴金额为100元。", "华南区域直营网点补贴金额为100元。"),
        ("报名期最多30天。", "报名期至少30天。其他事项最多30天。"),
        ("30天为报名期。", "30天为公示期。报名期另行通知。"),
    ],
)
def test_verify_claims_rejects_wrong_attribute_binding(text, source_text):
    """数字都在证据里但配错属性，也必须拦截（联调实测修复过的缺陷）。"""
    claim = Claim(text, ("S1",))
    report = verify_claims(
        [claim], [evidence(text=source_text)], coverage_threshold=0.50, derived_tolerance=0.02
    )
    assert not report.ok
    assert any("属性" in failure for failure in report.failures)


def test_verify_claims_allows_multiple_citations():
    first = evidence("S1", "2025年第三季度营业收入为100万元。", 0.9)
    second = evidence("S2", "2025年第二季度营业收入为90万元。", 0.8)
    claim = Claim("第三季度营业收入为100万元，第二季度营业收入为90万元。", ("S1", "S2"))
    report = verify_claims(
        [claim], [first, second], coverage_threshold=0.40, derived_tolerance=0.02
    )
    assert report.ok, report.failures


# ---------------------------------------------------------------- 派生重算


def derived_claim(text: str, spec: dict) -> Claim:
    return Claim(text, ("S1",), derived=True, derived_spec=spec)


def delta_spec(left: str = "100", right: str = "90") -> dict:
    return {
        "kind": "delta",
        "left_citation": "S1",
        "right_citation": "S1",
        "left_value": left,
        "right_value": right,
    }


def test_derived_delta_recomputed_from_citation_values():
    report = verify_claims(
        [derived_claim("第三季度营业收入较第二季度增长 10 万元。", delta_spec())],
        [evidence()],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert report.ok, report.failures


def test_derived_delta_rejects_fake_number():
    report = verify_claims(
        [derived_claim("第三季度营业收入较第二季度增长 999 万元。", delta_spec())],
        [evidence()],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not report.ok
    assert "重算结果" in report.failures[0]


def test_derived_percentage_and_zero_base():
    spec = {**delta_spec(), "kind": "percentage"}
    ok = verify_claims(
        [derived_claim("营业收入环比增长约 11.11%。", spec)],
        [evidence()],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert ok.ok, ok.failures

    zero = verify_claims(
        [derived_claim("增长 10%。", {**spec, "right_value": "0"})],
        [evidence()],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not zero.ok
    assert "基期为零" in zero.failures[0]


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {**delta_spec(), "kind": "unknown"},
        {**delta_spec(), "left_citation": "S9"},
        {**delta_spec(), "left_value": "777"},
        {**delta_spec(), "left_value": "abc"},
    ],
)
def test_derived_rejects_invalid_specs(spec: dict):
    report = verify_claims(
        [derived_claim("增长 10 万元。", spec)],
        [evidence()],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not report.ok


# ---------------------------------------------------------------- 生成与降级


def test_parse_claims_filters_invalid_rows():
    payload = {
        "claims": [
            {"text": "营业收入为100万元。", "citations": ["S1"]},
            {"text": "", "citations": ["S1"]},
            {"text": "无引用", "citations": []},
            "not-a-dict",
            {
                "text": "增长 10 万元。",
                "citations": ["S1"],
                "derived": True,
                "derived_spec": delta_spec(),
            },
        ]
    }
    claims = parse_claims(payload, {"S1"})
    assert len(claims) == 2
    assert claims[0].citations == ("S1",)
    assert claims[1].derived is True
    assert claims[1].derived_spec["kind"] == "delta"


def test_parse_claims_rejects_non_array():
    with pytest.raises(GenerationError):
        parse_claims({"claims": "oops"}, {"S1"})


async def test_grounded_generate_returns_claims_and_uses_system_prompt():
    chat = StubChat({"claims": [{"text": "营业收入为100万元。", "citations": ["S1"]}]})
    claims = await grounded_generate(chat, question="营业收入？", evidence=[evidence()])
    assert len(claims) == 1
    assert claims[0].citations == ("S1",)
    assert "JSON" in chat.kwargs["system"]
    assert "[S1]" in chat.kwargs["user"]
    assert chat.kwargs["system"] == SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("citations", "error"),
    [(None, ModelAbstained), (["S9"], GenerationError), (["S1", "S9"], GenerationError)],
)
async def test_grounded_generate_distinguishes_abstention_from_bad_citations(citations, error):
    payload = {"claims": [] if citations is None else [{"text": "x", "citations": citations}]}
    with pytest.raises(error, match="S9" if citations else "证据不足") as caught:
        await grounded_generate(StubChat(payload), question="库外问题", evidence=[evidence()])
    assert type(caught.value) is error


def test_extractive_fallback_picks_question_relevant_sentence():
    claims = extractive_fallback([evidence()], question="毛利率是多少？", max_sentences=1)
    assert len(claims) == 1
    assert claims[0].citations == ("S1",)
    assert "毛利率" in claims[0].text
    report = verify_claims(claims, [evidence()], coverage_threshold=0.40, derived_tolerance=0.02)
    assert report.ok, report.failures


def test_render_answer_always_attaches_citations():
    rendered = render_answer(
        [Claim("营业收入为100万元。", ("S1",)), Claim("毛利率为35%。", ("S1", "S2"))]
    )
    assert rendered.count("[S1]") == 2
    assert "[S1][S2]" in rendered
    assert all(line.strip().endswith("]") for line in rendered.splitlines())


def test_extractive_fallback_preserves_decimals_and_passes_verifier():
    source = evidence(text="核心服务月度可用性承诺为 99.9%，未达标的按月度服务费的 10% 赔付。")
    claims = extractive_fallback(
        [source], question="核心服务的月度可用性承诺是多少？", max_sentences=1
    )
    assert len(claims) == 1
    assert "99.9%" in claims[0].text
    report = verify_claims(claims, [source], coverage_threshold=0.50, derived_tolerance=0.02)
    assert report.ok, report.failures


def test_verify_claims_handles_single_token_prose_coverage():
    source = evidence(text="员工入职满一年享有 5 天带薪年假；满三年 10 天；满五年 15 天。")
    ok_report = verify_claims(
        [Claim("满五年 15 天。", ("S1",))],
        [source],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert ok_report.ok, ok_report.failures

    bad_report = verify_claims(
        [Claim("猫五年 15 天。", ("S1",))],
        [source],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not bad_report.ok
    assert any("覆盖率不足" in failure for failure in bad_report.failures)


@pytest.mark.parametrize(
    ("claim_text", "source_text"),
    [
        ("核心服务的月度可用性承诺为 99.9%。", "核心服务月度可用性承诺为 99.9%。"),
        (
            "员工入职满五年享有 15 天带薪年假。",
            "员工入职满一年享有 5 天带薪年假；满三年 10 天；满五年 15 天。",
        ),
        (
            "入职满五年享有 15 天带薪年假。",
            "员工入职满一年享有 5 天带薪年假；满三年 10 天；满五年 15 天。",
        ),
        (
            "一线城市住宿每晚上限 600 元。",
            "# 差旅报销制度\n## 住宿标准\n一线城市每晚上限 600 元。",
        ),
        (
            "P1 故障 15 分钟内响应。",
            "## 故障响应\nP1 故障 15 分钟内响应，P2 故障 2 小时内响应。",
        ),
    ],
)
def test_verify_claims_accepts_particle_and_governing_scope_attributes(claim_text, source_text):
    report = verify_claims(
        [Claim(claim_text, ("S1",))],
        [evidence(text=source_text)],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert report.ok, report.failures


@pytest.mark.parametrize(
    ("claim_text", "source_text"),
    [
        ("华东区域直营网点补贴金额为 100 元。", "直营网点补贴金额为 100 元。"),
        ("华东区域直营网点补贴金额为 100 元。", "华东区域暂停补贴。直营网点补贴金额为 100 元。"),
        (
            "一线城市报销每晚上限 600 元。",
            "# 差旅制度\n## 报销时限\n24 小时内提交。\n## 住宿标准\n一线城市每晚上限 600 元。",
        ),
    ],
)
def test_verify_claims_rejects_ungrounded_or_out_of_scope_attribute_qualifiers(
    claim_text, source_text
):
    report = verify_claims(
        [Claim(claim_text, ("S1",))],
        [evidence(text=source_text)],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not report.ok
    assert any("属性" in failure for failure in report.failures)


@pytest.mark.parametrize(
    "bad_values",
    [
        {"left_value": "", "right_value": "90"},
        {"left_value": None, "right_value": "90"},
        {"left_value": "100", "right_value": ""},
        {"left_value": "100", "right_value": None},
    ],
)
def test_derived_rejects_empty_or_none_values(bad_values):
    spec = {**delta_spec(), **bad_values}
    report = verify_claims(
        [derived_claim("增长 10 万元。", spec)],
        [evidence()],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not report.ok
    assert any("缺少左右取值" in failure for failure in report.failures)


@pytest.mark.parametrize(
    ("claim_text", "source_text", "left", "right"),
    [
        (
            "营业收入增长 1160 万元。",
            "2025 年第三季度营业收入为 1120 万元。2025 年第四季度营业收入为 1280 万元。",
            "1280",
            "120",
        ),
        (
            "营业收入增长 0.6 亿元。",
            "2025 年营业收入为 1.60 亿元。",
            "1.60",
            "1",
        ),
        (
            "时限差 14 分钟。",
            "P1 故障 15 分钟内响应。",
            "15",
            "1",
        ),
    ],
)
def test_derived_rejects_partial_number_substring_bypass(claim_text, source_text, left, right):
    """'120' 虽是 '1120' 的子串、'1' 虽是 '1.60'/'P1' 的子串，但不是原文完整数值，必须拦截。"""
    report = verify_claims(
        [derived_claim(claim_text, delta_spec(left=left, right=right))],
        [evidence(text=source_text)],
        coverage_threshold=0.50,
        derived_tolerance=0.02,
    )
    assert not report.ok
    assert any("不存在于对应引用片段" in failure for failure in report.failures)
