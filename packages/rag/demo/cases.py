"""演示与测试数据的单一来源：``demo/cases.json``。

RAG 侧（seed_demo / run_demo / test_demo）与 Agent 侧（联调 Demo / 集成测试）共用同一份，
避免「文档改了但预期答案没改」这种漂移。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from evidence_reflective_rag.scoring import answer_matches, citations_complete, split_answer

CASES_PATH = Path(__file__).resolve().parent / "cases.json"


@lru_cache(maxsize=1)
def load_dataset(path: Path | None = None) -> dict[str, Any]:
    """读取并做基本校验。

    Args:
        path: 可选的自定义路径，默认使用 ``demo/cases.json``

    Returns:
        含 ``documents`` 与 ``cases`` 的字典

    Raises:
        ValueError: 结构不完整、id 重复或别名缺失
    """
    source = Path(path) if path else CASES_PATH
    data = json.loads(source.read_text(encoding="utf-8"))

    documents = data.get("documents") or []
    cases = data.get("cases") or []
    if not documents or not cases:
        raise ValueError(f"{source} 必须同时包含 documents 与 cases")

    aliases = [item["alias"] for item in documents]
    if len(set(aliases)) != len(aliases):
        raise ValueError("documents.alias 必须唯一")
    for item in documents:
        if not item.get("filename") or not item.get("name"):
            raise ValueError(f"document 缺少 name/filename：{item}")

    ids = [item["id"] for item in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("cases.id 必须唯一")
    for case in cases:
        if case["knowledge_base"] not in aliases:
            raise ValueError(f"case {case['id']} 引用了未知知识库 {case['knowledge_base']}")
        if case["expected_route"] not in {"success", "abstain", "clarify", "verification_failed"}:
            raise ValueError(f"case {case['id']} 的 expected_route 非法")
        if case["expected_route"] == "success" and not case.get("expected_answer"):
            raise ValueError(f"case {case['id']} 为 success 但缺少 expected_answer")
        if case["expected_route"] != "success" and case.get("expected_answer"):
            raise ValueError(f"case {case['id']} 非 success 却给了 expected_answer")
        reason = case.get("expected_failure_reason")
        if reason is not None:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"case {case['id']} 的 expected_failure_reason 必须是非空字符串")
            if case["expected_route"] == "success":
                raise ValueError(f"case {case['id']} 是 success，不该有 expected_failure_reason")
        reason = case.get("expected_failure_reason")
        if reason is not None:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"case {case['id']} 的 expected_failure_reason 必须是非空字符串")
            if case["expected_route"] == "success":
                raise ValueError(f"case {case['id']} 是 success，不该有 expected_failure_reason")
        min_top_k = case.get("min_top_k", 1)
        if not isinstance(min_top_k, int) or min_top_k < 1:
            raise ValueError(f"case {case['id']} 的 min_top_k 必须是 >=1 的整数")
        if case["expected_route"] == "success":
            facts, _ = split_answer(case["expected_answer"])
            if len(facts) > 1 and min_top_k < len(facts):
                # 多句答案需要足够的候选片段才能凑齐，否则用例的前提不成立
                raise ValueError(
                    f"case {case['id']} 有 {len(facts)} 句答案，但 min_top_k 只有 {min_top_k}"
                )
    return data


def documents() -> list[dict[str, str]]:
    """返回文档定义列表。"""
    return list(load_dataset()["documents"])


def document_map() -> dict[str, dict[str, str]]:
    """返回 alias -> 文档定义。"""
    return {item["alias"]: item for item in documents()}


def cases() -> list[dict[str, Any]]:
    """返回全部用例。"""
    return list(load_dataset()["cases"])


def case_by_id(case_id: str) -> dict[str, Any]:
    """按 id 取用例。

    Raises:
        KeyError: 用例不存在
    """
    for case in cases():
        if case["id"] == case_id:
            return case
    raise KeyError(f"unknown case id: {case_id}")


# 判分逻辑在包内（evidence_reflective_rag.scoring），这里再导出给 demo/测试使用。
__all__ = [
    "answer_matches",
    "case_by_id",
    "cases",
    "citations_complete",
    "document_map",
    "documents",
    "load_dataset",
    "split_answer",
]
