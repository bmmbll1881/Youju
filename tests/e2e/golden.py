"""可复现 golden set：4 个知识库 × 2 份文档 × 8 条事实 = 64 取值题 + 20 拒答题。

语料与答案全部由模板生成，不写死几十条 JSON；每个数值在全局唯一，
因此「检索是否命中 gold 片段」可以精确判定，指标不会因重复数值而虚高。

拒答题分两类：
* ``out``：完全离题（量子纠缠、火星车），检验检索层能不能不给证据；
* ``unwritten``：同域同期间的措辞、但问的指标语料里没有（例如 finance 库问
  「员工人数」）。检索照样返回高分的相邻指标，检验生成与校验层不会拿相邻指标顶替。
"""

from __future__ import annotations

from typing import Any

PERIODS = (
    "2025 年第一季度",
    "2025 年第二季度",
    "2025 年第三季度",
    "2025 年第四季度",
)

DOMAINS: dict[str, tuple[str, ...]] = {
    "finance": ("营业收入", "毛利率", "净利润", "研发费用"),
    "hr": ("员工人数", "离职率", "培训时长", "招聘成本"),
    "product": ("日活用户", "崩溃率", "发布次数", "工单量"),
    "legal": ("合同数量", "纠纷件数", "审查时长", "合规得分"),
}

DOMAIN_OFFSET = {"finance": 1000, "hr": 2000, "product": 3000, "legal": 4000}

OUT_OF_SCOPE_QUESTIONS = (
    "请解释量子纠缠实验装置的关键细节。",
    "描述火星探测车的动力系统构成。",
    "深海热液喷口的生态系统如何形成？",
    "简述中世纪欧洲锻甲工艺的演变。",
)

# 每个库问一个它没有的指标：措辞、期间与库内文档同构，检索不会空手，
# 但答案确实没写在语料里，只能拒答。
UNWRITTEN_METRIC = {
    "finance": "员工人数",
    "hr": "合规得分",
    "product": "纠纷件数",
    "legal": "崩溃率",
}


def fact_value(domain: str, period_index: int, metric_index: int) -> int:
    return DOMAIN_OFFSET[domain] + period_index * 100 + metric_index * 7 + 1


def build_golden() -> dict[str, Any]:
    knowledge_bases: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []

    for domain, metrics in DOMAINS.items():
        documents: list[dict[str, str]] = []
        for half, period_slice in enumerate(((0, 1), (2, 3))):
            lines = [f"# {domain} 域 {half + 1} 号数据集", "## 指标明细"]
            for period_index in period_slice:
                for metric_index, metric in enumerate(metrics):
                    value = fact_value(domain, period_index, metric_index)
                    lines.append(f"{PERIODS[period_index]}{metric}为 {value}。")
                    cases.append(
                        {
                            "id": f"{domain}-p{period_index}-m{metric_index}",
                            "kb": domain,
                            "kind": "answer",
                            "question": f"{PERIODS[period_index]}{metric}是多少？",
                            "gold_value": str(value),
                            "gold_terms": (PERIODS[period_index], metric, str(value)),
                        }
                    )
            documents.append(
                {"filename": f"{domain}-{half + 1}.md", "content": "\n".join(lines) + "\n"}
            )
        for index, question in enumerate(OUT_OF_SCOPE_QUESTIONS):
            cases.append(
                {
                    "id": f"{domain}-out-{index}",
                    "kb": domain,
                    "kind": "abstain",
                    "question": question,
                    "gold_value": "",
                    "gold_terms": (),
                }
            )
        cases.append(
            {
                "id": f"{domain}-unwritten",
                "kb": domain,
                "kind": "abstain",
                "question": f"{PERIODS[2]}{UNWRITTEN_METRIC[domain]}是多少？",
                "gold_value": "",
                "gold_terms": (),
            }
        )
        knowledge_bases.append({"name": domain, "documents": documents})

    return {"knowledge_bases": knowledge_bases, "cases": cases}


def case_count() -> int:
    return len(build_golden()["cases"])


def kb_count() -> int:
    return len(build_golden()["knowledge_bases"])
