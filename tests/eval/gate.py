"""评测运行器：真实 PG+Redis + 确定性 fake 模型，产出指标并做回归门禁。

用法（CI 与本地一致）::

    python -m tests.eval.gate --update-baseline   # 首次生成基线（须人工 review 后入库）
    python -m tests.eval.gate --enforce           # 指标退化 / 用例缩水 → exit 1
    python -m tests.eval.gate --degrade --enforce # 故意劣化检索，用来证明门禁真的会红
    python -m tests.eval.gate --rewrite --json-out /tmp/rw.json  # 量化 query rewrite 的收益

``--degrade`` 不是改指标数字，而是把查询文本换成无关扰动走完整检索链路，
因此门禁失败来自真实链路退化，而不是自欺欺人的断言。
``--rewrite`` 会把改写开关打开跑一遍，与默认结果对比即可判断「值不值得多一次模型调用」。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from typing import Any

from tests.e2e.golden import build_golden
from tests.eval.metrics import compute_metrics, enforce, load_baseline, save_baseline
from tests.support import (
    FakeEmbedding,
    ScriptedChat,
    make_dependencies,
    make_settings,
    unique,
)
from youju.adapters.postgres import PostgresStore
from youju.adapters.redis_cache import RedisCache
from youju.domain.pipeline import IngestionPipeline, QAPipeline
from youju.domain.traceability import parse_answer_claims, verify_claims

DEGRADED_QUERY = "无关扰动文本 zzz 无意义检索"


async def run_eval(
    *, degrade: bool = False, rewrite: bool = False
) -> tuple[dict[str, float], int, int]:
    settings = make_settings(
        child_target_chars=32,
        parent_target_chars=64,
        chunk_overlap_chars=0,
        retrieve_top_k=5,
        evidence_min_score=0.0,
        evidence_lexical_min_overlap=0.0,
        evidence_min_margin=0.0,
        query_rewrite=rewrite,
    )
    store = PostgresStore(settings)
    cache = RedisCache(settings)
    deps = make_dependencies(
        settings,
        store=store,
        cache=cache,
        embedding=FakeEmbedding(16),
        chat=ScriptedChat(),
    )
    golden = build_golden()
    try:
        tenant = await store.bootstrap(unique("eval"), unique("key"))
        kb_ids: dict[str, str] = {}
        ingestion = IngestionPipeline(deps)
        for spec in golden["knowledge_bases"]:
            kb_id = await store.create_knowledge_base(tenant, unique(spec["name"]))
            for document in spec["documents"]:
                await ingestion.ingest(
                    tenant,
                    kb_id,
                    document["filename"],
                    document["content"].encode("utf-8"),
                )
            kb_ids[spec["name"]] = kb_id

        pipeline = QAPipeline(deps)
        records: list[dict[str, Any]] = []
        for case in golden["cases"]:
            question = DEGRADED_QUERY if degrade else str(case["question"])
            result = await pipeline.answer(
                tenant, question, kb_ids[str(case["kb"])], trace_id=str(case["id"])
            )
            evidence = list(result.evidence)
            if case["kind"] == "answer":
                hit = next(
                    (
                        (position + 1, item)
                        for position, item in enumerate(evidence[:5])
                        if all(term in item.text for term in case["gold_terms"])
                    ),
                    (None, None),
                )
                hit_rank, hit_item = hit
                evidence_text = " ".join(item.text for item in evidence)
                known_citations = {item.citation_id for item in evidence}
                success = result.status == "success"
                citations_valid = bool(result.citations) and all(
                    citation in known_citations for citation in result.citations
                )
                answer_numbers = re.findall(r"\d+", result.answer or "")
                hallucinated = any(number not in evidence_text for number in answer_numbers)
                # 独立复核：只读公开响应里的「结论行 + [Sx]」，不碰运行时中间对象。
                claims = parse_answer_claims(result.answer or "")
                faithful = (
                    success
                    and bool(claims)
                    and verify_claims(
                        claims,
                        evidence,
                        coverage_threshold=settings.verifier_coverage_threshold,
                        derived_tolerance=settings.derived_tolerance,
                    ).ok
                )
                records.append(
                    {
                        "kind": "answer",
                        "hit_rank": hit_rank,
                        "hit_by_lexical": bool(hit_item) and "bm25" in hit_item.channels,
                        "faithful": faithful,
                        "citation_support": success and citations_valid,
                        "hallucinated": success and hallucinated,
                    }
                )
            else:
                records.append({"kind": "abstain", "abstained": result.status != "success"})

        return (
            compute_metrics(records),
            len(golden["cases"]),
            len(golden["knowledge_bases"]),
        )
    finally:
        await deps.models.aclose()
        await cache.aclose()
        await store.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description="有据 2.0 检索/答案质量评测与回归门禁")
    parser.add_argument("--update-baseline", action="store_true", help="把本次指标写入基线")
    parser.add_argument("--enforce", action="store_true", help="与基线比较，退化则 exit 1")
    parser.add_argument("--degrade", action="store_true", help="用无关查询文本劣化检索链路")
    parser.add_argument("--rewrite", action="store_true", help="打开 query rewrite 后再评测")
    parser.add_argument("--json-out", default="", help="额外把结果写到指定 JSON 文件")
    args = parser.parse_args()

    if args.update_baseline and args.degrade:
        parser.error("--update-baseline 不能与 --degrade 同时使用")

    metrics, cases, kbs = asyncio.run(run_eval(degrade=args.degrade, rewrite=args.rewrite))
    payload = {
        "degraded": args.degrade,
        "rewrite": args.rewrite,
        "case_count": cases,
        "kb_count": kbs,
        "metrics": metrics,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.json_out:
        from pathlib import Path

        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if args.update_baseline:
        save_baseline(metrics, case_count=cases, kb_count=kbs)
        print("BASELINE_UPDATED")
        return 0

    if args.enforce:
        baseline = load_baseline()
        problems = enforce(metrics, baseline, case_count=cases, kb_count=kbs)
        if problems:
            print("GATE_BLOCKED:")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print("GATE_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
