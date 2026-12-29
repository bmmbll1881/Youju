"""5 类真实模型迁移漂移的 Mutation / Fault-Injection 回归门禁。

覆盖切换 ``qwen3.7-flash + text-embedding-v4`` 时实测暴露的 5 处确定性规则缺陷（commit 5d5e88e）：
1. ``decimal_split``：小数点被句号切分（如 ``99.9%`` / ``32.5%``）。
2. ``identifier_quantity``：编号/型号数字被误抽为裸数值（``P1``/``Q3``/``AB-12``/``v2.1``）。
3. ``single_token_coverage``：单 token 短断言在 bigram 覆盖率下退化为 0。
4. ``governing_attribute_scope``：上级标题或同句属性补全不误杀，跨节伪造属性须阻断。
5. ``derived_null_and_boundary``：派生空值（空/None）或数字子串边界绕过（160 撞 1160）。

每类同时验证：
- **正向回归（regression）**：当前 ``traceability.py`` 必须 100% 通过；
- **反向变异注入（mutation）**：注入对应的规则退化变异后，断言套件必须 100% 检出退化。

用法::

    uv run python -m tests.eval.drift_mutations --enforce
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import youju.domain.traceability as tr
from youju.ports import Claim, Evidence, SourceRef


def _ev(cid: str, text: str, *, filename: str = "doc.md") -> Evidence:
    return Evidence(
        citation_id=cid,
        chunk_id=f"chunk-{cid}",
        text=text,
        source=SourceRef(document_id="doc-1", filename=filename, char_start=0, char_end=len(text)),
        dense_score=0.85,
        fused_score=0.02,
        channels=("dense", "bm25"),
    )


@contextmanager
def _patch_attr(target: Any, name: str, value: Any):
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


@dataclass(frozen=True)
class DriftCase:
    id: str
    title: str
    check: Callable[[], bool]
    mutate: Callable[[], Any]


def _check_decimal_split() -> bool:
    evidence = [_ev("S1", "核心服务月度可用性承诺为 99.9%，未达标的按月度服务费的 10% 赔付。")]
    fallback = tr.extractive_fallback(evidence, question="核心服务的月度可用性承诺是多少？")
    if not fallback or "99.9%" not in fallback[0].text:
        return False
    verdict = tr.verify_claims(
        [Claim(text="核心服务月度可用性承诺为 99.9%", citations=("S1",))],
        evidence,
        coverage_threshold=0.5,
        derived_tolerance=0.02,
    )
    return verdict.ok


@contextmanager
def _mutate_decimal_split():
    # 退化：extractive_fallback 句末切分忽略小数点边界，把 99.9% 截断成 99. 与 9%
    naive_split = re.compile(r"(?<=[。！？；!?.])\s*")
    with _patch_attr(tr, "_SENTENCE_SPLIT_RE", naive_split):
        yield


def _check_identifier_quantity() -> bool:
    evidence = [_ev("S1", "P1 故障 15 分钟内响应，P2 故障 2 小时内响应。")]
    verdict = tr.verify_claims(
        [Claim(text="P1 故障 15 分钟内响应", citations=("S1",))],
        evidence,
        coverage_threshold=0.5,
        derived_tolerance=0.02,
    )
    if not verdict.ok:
        return False
    quantities = tr.extract_quantities("P1 故障、Q3 简报、AB-12 型号与 v2.1 版本需在 15 分钟内响应")
    return len(quantities) == 1 and quantities[0].value == 15.0 and quantities[0].unit == "分钟"


@contextmanager
def _mutate_identifier_quantity():
    # 退化：数字正则不排除字母前缀（P1/Q3/v2.1 中的数字会被误抽成裸数值）
    legacy_pattern = tr.QUANTITY_RE.pattern.replace(
        "(?<![A-Za-z0-9.])(?<![A-Za-z]-)", "(?<![0-9.])"
    )
    assert legacy_pattern != tr.QUANTITY_RE.pattern
    with _patch_attr(tr, "QUANTITY_RE", re.compile(legacy_pattern)):
        yield


def _check_single_token_coverage() -> bool:
    evidence = [_ev("S1", "产品 SLA 承诺月度可用性为 99.9%，未达标按月度服务费赔付。")]
    # 单个词元（_words 长度为 1）在旧版 bigram 覆盖率下会因空集合退化为 0.0
    assert len(tr._words("SLA")) == 1
    cov = tr._coverage("SLA", evidence[0].text)
    if cov < 1.0:
        return False
    verdict = tr.verify_claims(
        [Claim(text="SLA", citations=("S1",))],
        evidence,
        coverage_threshold=0.5,
        derived_tolerance=0.02,
    )
    return verdict.ok


@contextmanager
def _mutate_single_token_coverage():
    # 退化：强制 bigram 集合求交，单 token 断言直接得到 0.0 覆盖率
    def legacy_coverage(claim_text: str, cited_text: str) -> float:
        claim_tokens = tr._words(claim_text)
        cited_tokens = tr._words(cited_text)
        claim_grams = set(zip(claim_tokens, claim_tokens[1:], strict=False))
        cited_grams = set(zip(cited_tokens, cited_tokens[1:], strict=False))
        if not claim_grams:
            return 0.0
        return len(claim_grams & cited_grams) / len(claim_grams)

    with _patch_attr(tr, "_coverage", legacy_coverage):
        yield


def _check_governing_attribute_scope() -> bool:
    evidence = [
        _ev(
            "S1",
            "## 餐饮标准\n\n一线城市每日餐饮补贴 100 元。\n\n"
            "## 住宿标准\n\n一线城市每晚上限 600 元，其他城市每晚上限 400 元。",
        )
    ]
    ok_verdict = tr.verify_claims(
        [Claim(text="一线城市住宿每晚上限 600 元", citations=("S1",))],
        evidence,
        coverage_threshold=0.5,
        derived_tolerance=0.02,
    )
    # 跨节借用同文档「餐饮标准」修饰住宿金额必须被拦截
    forged_verdict = tr.verify_claims(
        [Claim(text="一线城市餐饮每晚上限 600 元", citations=("S1",))],
        evidence,
        coverage_threshold=0.5,
        derived_tolerance=0.02,
    )
    return ok_verdict.ok and (not forged_verdict.ok)


@contextmanager
def _mutate_governing_attribute_scope():
    # 退化：忽略上级标题与同句作用域，只做严格字面相等
    def strict_attr_match(claim_attr: str, cited_attr: str, _scope: str) -> bool:
        return bool(cited_attr) and claim_attr == cited_attr

    with _patch_attr(tr, "_attribute_matches", strict_attr_match):
        yield


def _check_derived_null_and_boundary() -> bool:
    evidence = [
        _ev("S1", "2025 年第三季度营业收入为 1120 万元。2025 年第四季度营业收入为 1280 万元。"),
        _ev("S2", "某项历史参考值为 1160 万元，基准值为 100 万元。"),
    ]
    null_spec = tr.verify_claims(
        [
            Claim(
                text="第四季度比第三季度增长 160 万元",
                citations=("S1",),
                derived=True,
                derived_spec={
                    "op": "diff",
                    "left_citation": "S1",
                    "right_citation": "S1",
                    "left_value": None,
                    "right_value": "1120",
                },
            )
        ],
        evidence,
        coverage_threshold=0.5,
        derived_tolerance=0.02,
    )
    # 右值 100 在 S2 中真实存在；左值 160 不可凭子串命中 S2 里的 1160
    substring_bypass = tr.verify_claims(
        [
            Claim(
                text="参考值比基准值多 60 万元",
                citations=("S2",),
                derived=True,
                derived_spec={
                    "op": "diff",
                    "left_citation": "S2",
                    "right_citation": "S2",
                    "left_value": "160",
                    "right_value": "100",
                },
            )
        ],
        evidence,
        coverage_threshold=0.5,
        derived_tolerance=0.02,
    )
    return (not null_spec.ok) and (not substring_bypass.ok)


@contextmanager
def _mutate_derived_null_and_boundary():
    # 退化：跳过派生重算，直接放行所有 derived 结论
    def noop_verify_derived(
        _claim: Claim, _evidence_map: dict[str, Evidence], _tol: float
    ) -> tuple[bool, str]:
        return True, ""

    with _patch_attr(tr, "_verify_derived", noop_verify_derived):
        yield


DRIFT_CASES: tuple[DriftCase, ...] = (
    DriftCase("decimal_split", "小数点不被句号切分", _check_decimal_split, _mutate_decimal_split),
    DriftCase(
        "identifier_quantity",
        "型号/编号数字不误抽为裸数值",
        _check_identifier_quantity,
        _mutate_identifier_quantity,
    ),
    DriftCase(
        "single_token_coverage",
        "单 token 短断言覆盖率不退化为 0",
        _check_single_token_coverage,
        _mutate_single_token_coverage,
    ),
    DriftCase(
        "governing_attribute_scope",
        "上级标题/同句属性作用域允许合法补全且阻断伪造",
        _check_governing_attribute_scope,
        _mutate_governing_attribute_scope,
    ),
    DriftCase(
        "derived_null_and_boundary",
        "派生空值与数字子串边界绕过稳定阻断",
        _check_derived_null_and_boundary,
        _mutate_derived_null_and_boundary,
    ),
)


def run_drift_mutation_suite() -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in DRIFT_CASES:
        regression_passed = bool(case.check())
        with case.mutate():
            mutation_caught = not bool(case.check())
        results.append(
            {
                "id": case.id,
                "title": case.title,
                "regression_passed": regression_passed,
                "mutation_caught": mutation_caught,
            }
        )
    all_regression_ok = all(item["regression_passed"] for item in results)
    all_mutations_caught = all(item["mutation_caught"] for item in results)
    return {
        "case_count": len(results),
        "regression_passed": sum(1 for item in results if item["regression_passed"]),
        "mutations_caught": sum(1 for item in results if item["mutation_caught"]),
        "gate_ok": all_regression_ok and all_mutations_caught,
        "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="有据 2.0 5 类真实漂移 Mutation 回归门禁")
    parser.add_argument("--enforce", action="store_true", help="任一回归或变异检出失败则 exit 1")
    args = parser.parse_args()

    summary = run_drift_mutation_suite()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.enforce and not summary["gate_ok"]:
        print("GATE_BLOCKED: drift mutation suite failed")
        return 1
    if args.enforce:
        print("DRIFT_MUTATION_GATE_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
