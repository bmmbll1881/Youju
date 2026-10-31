"""答案判分：把"答案对不对"从字符串相等升级为**事实集合**判定。

评测（``react-agent eval``）与 demo 回归测试共同使用这一套判据，避免"两边各自
写一套比较逻辑、结论不一致"。

为什么不直接比字符串：多句合成的答案行序、引用编号都会随检索排序变化
（同一份数据两种嵌入下可能是 ``[S1]⏎[S2]`` 或 ``[S2]⏎[S1]``），字符串相等会让
评测假失败。但**每条事实仍然要一字不差**——抽取式答案本就是原文整句，
宽松匹配（子串/相似度）会把真正的回归掩盖掉。
"""

from __future__ import annotations

import re

#: 引用标记，如 ``[S1]``
_CITATION = re.compile(r"\[S\d+\]")


def split_answer(answer: str | None) -> tuple[list[str], list[str]]:
    """把答案拆成（去掉引用后的事实列表, 引用列表）。

    ``"毛利率为35%。 [S1]\\n研发费用为8万元。 [S2]"``
    -> ``(["毛利率为35%。", "研发费用为8万元。"], ["S1", "S2"])``
    """
    facts: list[str] = []
    citations: list[str] = []
    for line in (answer or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        citations.extend(item.strip("[]") for item in _CITATION.findall(stripped))
        fact = _CITATION.sub("", stripped).strip()
        if fact:
            facts.append(fact)
    return facts, citations


def rows_of(answer: str | None) -> list[tuple[str, list[str]]]:
    """把答案拆成（事实, 该行引用列表）。

    行级配对是判分与评测指标的共同基础：比较类答案的明细行会引用**多个**片段，
    但"每一行事实都必须有引用"这条底线不能松。
    """
    rows: list[tuple[str, list[str]]] = []
    for line in (answer or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        citations = [item.strip("[]") for item in _CITATION.findall(stripped)]
        fact = _CITATION.sub("", stripped).strip()
        if fact:
            rows.append((fact, citations))
    return rows


def citations_complete(answer: str | None) -> bool:
    """每条事实是否都带了引用（多引用允许：明细行覆盖多个来源）。"""
    rows = rows_of(answer)
    return bool(rows) and all(citations for _, citations in rows)


def answer_matches(actual: str | None, expected: str | None) -> bool:
    """判断答案是否与用例期望一致。

    成立条件：

    1. 事实**多重集**相等（行序不计，每句必须一字不差）；
    2. 每条事实都至少带一个引用（比较类明细行可以引用多个片段，
       但不允许出现无引用的断言）。
    """
    actual_rows = rows_of(actual)
    expected_facts, _ = split_answer(expected)
    if sorted(fact for fact, _ in actual_rows) != sorted(expected_facts):
        return False
    return all(citations for _, citations in actual_rows)
