"""百炼精排消融与门控阈值标定评测（纯检索 + 精排 + 门控，不调用生成 LLM）。

对比三组配置在真实百炼 ``text-embedding-v4`` + 精排（``gte-rerank-v2`` / ``qwen3-rerank``）
下的量化表现：
1. 无精排（BM25 + Dense 加权 RRF + 默认门控 ``min_score=0.20, min_margin=0.10``）
2. 开精排（标定前：沿用默认门控 ``min_score=0.20, min_margin=0.10``）
3. 开精排（标定后：在独立标定集上网格搜索最优 ``min_score / min_margin``，再在独立评估集验证）

量化指标：
- ``recall@5``、``mrr@5``
- 可答题误拒率（``low_score`` / ``missing_entity``）与误澄清率（``low_margin``）
- 不可答题门控拦截率（``abstain + clarify``）与越界放行率（``over_accept``）
- P50 / P95 检索+精排延迟及相对无精排的 P50 增量（ms）

用法::

    uv run python -m tests.eval.rerank_calibration
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from tests.eval.report import CORPUS as BASE_CORPUS
from youju.adapters.models import build_models
from youju.config import Settings
from youju.domain.pipeline import Dependencies, QAPipeline
from youju.domain.retrieval import reciprocal_rank_fusion, term_frequencies, tokenize
from youju.domain.traceability import GateThresholds, evaluate_gate
from youju.ports import Evidence, SourceRef

# 在 report.py 5 篇核心文档基础上增加 5 篇同域高混淆企业文档，制造真实 Top-K 排序与门控分差压力
EXTRA_CORPUS: dict[str, str] = {
    "2024年财务简报.md": """# 2024 年财务简报

## 营业收入

2024 年第一季度营业收入为 820 万元。
2024 年第二季度营业收入为 890 万元。
2024 年第三季度营业收入为 950 万元。
2024 年第四季度营业收入为 1080 万元。

## 毛利与利润

2024 年第三季度毛利率为 29.8%。
2024 年第四季度毛利率为 30.4%。
2024 年第三季度净利润为 132 万元。
""",
    "实习生与外包考勤补充规定.md": """# 实习生与外包考勤补充规定

## 年假与病假

实习生与外包人员不享有正式员工的带薪年假，每月可申请 1 天带薪病假。

## 加班与补贴

实习生原则上不安排加班；经审批的周末值班按每人每天 200 元发放值班津贴，不计入正式员工加班费基数。
""",
    "海外差旅补助暂行办法.md": """# 海外差旅补助暂行办法

## 报销时限

海外差旅结束后须在 72 小时内提交外币报销单，汇率按回国当日央行中间价折算。

## 住宿标准

欧美与日韩核心城市住宿每晚上限 1800 元，东南亚及其他海外地区每晚上限 1100 元。

## 审批

海外单笔报销金额超过 15000 元需分管副总裁审批。
""",
    "测试环境SLA与变更规范.md": """# 测试环境服务等级与变更规范

## 可用性

测试与预发环境月度可用性目标为 95.0%，不涉及服务费赔付条款。

## 故障响应

测试环境 P1 故障 2 小时内响应，P2 故障 1 个工作日内响应。
""",
    "采购与供应商准入办法.md": """# 采购与供应商准入办法

## 金额分级

非标采购金额 50 万元以下由采购专员初审，3 个工作日内完成。
非标采购金额 50 万元至 200 万元由采购委员会评审，5 个工作日内完成。
非标采购金额 200 万元以上需董事会专项审批，10 个工作日内完成。
""",
}

FULL_CORPUS: dict[str, str] = {**BASE_CORPUS, **EXTRA_CORPUS}


@dataclass(frozen=True)
class CalibCase:
    id: str
    split: str  # "calib" | "eval"
    kind: str  # "answerable" | "unanswerable"
    question: str
    gold_terms: tuple[str, ...] = ()
    gold_doc: str = ""


# 30 题：12 标定（8 可答 + 4 不可答）+ 18 独立评估（12 可答 + 6 不可答）
CASES: tuple[CalibCase, ...] = (
    # ---- Calibration Split (12) ----
    CalibCase(
        "c01",
        "calib",
        "answerable",
        "2025 年第四季度营业收入是多少？",
        ("2025", "1280"),
        "2025年财务简报.md",
    ),
    CalibCase(
        "c02",
        "calib",
        "answerable",
        "2024 年第三季度毛利率是多少？",
        ("2024", "29.8%"),
        "2024年财务简报.md",
    ),
    CalibCase(
        "c03",
        "calib",
        "answerable",
        "员工入职满一年有几天年假？",
        ("5 天", "带薪年假"),
        "员工手册.md",
    ),
    CalibCase(
        "c04",
        "calib",
        "answerable",
        "国内一线城市差旅住宿每晚上限是多少？",
        ("600 元", "一线城市"),
        "差旅报销制度.md",
    ),
    CalibCase(
        "c05",
        "calib",
        "answerable",
        "海外差旅结束后多久内要提交报销单？",
        ("72 小时", "外币报销单"),
        "海外差旅补助暂行办法.md",
    ),
    CalibCase(
        "c06",
        "calib",
        "answerable",
        "生产核心服务的月度可用性承诺是多少？",
        ("99.9%", "可用性承诺"),
        "产品SLA.md",
    ),
    CalibCase(
        "c07",
        "calib",
        "answerable",
        "200 万元以上合同由谁评审？",
        ("总经理办公会", "200 万元以上"),
        "合同评审流程.md",
    ),
    CalibCase(
        "c08",
        "calib",
        "answerable",
        "测试环境 P1 故障的响应时限是多久？",
        ("2 小时内响应", "测试环境"),
        "测试环境SLA与变更规范.md",
    ),
    CalibCase("c09", "calib", "unanswerable", "2025 年第四季度毛利率是多少？"),
    CalibCase("c10", "calib", "unanswerable", "请解释量子纠缠实验装置的关键细节。"),
    CalibCase("c11", "calib", "unanswerable", "公司明年的海外营收目标是多少？"),
    CalibCase("c12", "calib", "unanswerable", "描述火星探测车的动力系统构成。"),
    # ---- Independent Evaluation Split (18) ----
    CalibCase(
        "e01",
        "eval",
        "answerable",
        "2025 年第二季度营业收入是多少？",
        ("2025", "1040"),
        "2025年财务简报.md",
    ),
    CalibCase(
        "e02",
        "eval",
        "answerable",
        "2025 年第三季度毛利率是多少？",
        ("2025", "32.5%"),
        "2025年财务简报.md",
    ),
    CalibCase(
        "e03",
        "eval",
        "answerable",
        "2025 年第三季度净利润是多少？",
        ("2025", "168"),
        "2025年财务简报.md",
    ),
    CalibCase(
        "e04",
        "eval",
        "answerable",
        "2024 年第四季度营业收入是多少？",
        ("2024", "1080"),
        "2024年财务简报.md",
    ),
    CalibCase(
        "e05",
        "eval",
        "answerable",
        "正式员工入职满五年有几天年假？",
        ("15 天", "满五年"),
        "员工手册.md",
    ),
    CalibCase(
        "e06", "eval", "answerable", "试用期是多长时间？", ("3 个月", "试用期"), "员工手册.md"
    ),
    CalibCase(
        "e07",
        "eval",
        "answerable",
        "国内差旅结束后多久内提交报销单？",
        ("24 小时", "报销单"),
        "差旅报销制度.md",
    ),
    CalibCase(
        "e08",
        "eval",
        "answerable",
        "欧美核心城市海外住宿每晚上限是多少？",
        ("1800 元", "欧美"),
        "海外差旅补助暂行办法.md",
    ),
    CalibCase(
        "e09",
        "eval",
        "answerable",
        "生产环境 P1 故障的响应时限是多久？",
        ("15 分钟内响应", "P1"),
        "产品SLA.md",
    ),
    CalibCase(
        "e10",
        "eval",
        "answerable",
        "50 万元以下合同几个工作日内完成评审？",
        ("2 个工作日", "50 万元以下"),
        "合同评审流程.md",
    ),
    CalibCase(
        "e11",
        "eval",
        "answerable",
        "200 万元以上非标采购需要谁审批？",
        ("董事会专项审批", "10 个工作日"),
        "采购与供应商准入办法.md",
    ),
    CalibCase(
        "e12",
        "eval",
        "answerable",
        "实习生周末值班津贴标准是多少？",
        ("200 元", "值班津贴"),
        "实习生与外包考勤补充规定.md",
    ),
    CalibCase("e13", "eval", "unanswerable", "2026 年第一季度营业收入预测是多少？"),
    CalibCase("e14", "eval", "unanswerable", "公司股票期权的行权归属期是几年？"),
    CalibCase("e15", "eval", "unanswerable", "南极科考站差旅住宿补贴每晚多少钱？"),
    CalibCase("e16", "eval", "unanswerable", "如何配置 Kubernetes Ingress 的 TLS 证书轮换？"),
    CalibCase("e17", "eval", "unanswerable", "员工婚假与产假分别是多少天？"),
    CalibCase("e18", "eval", "unanswerable", "公司数据中心液冷机柜的 PUE 设计指标是多少？"),
)


@dataclass
class ChunkRecord:
    chunk_id: str
    filename: str
    text: str
    vector: list[float]
    tf: dict[str, int]
    length: int


def _split_chunks(corpus: dict[str, str]) -> list[tuple[str, str, str]]:
    """按二级标题切分业务块，保留上级标题上下文，与父子检索口径一致。"""
    chunks: list[tuple[str, str, str]] = []
    idx = 0
    for filename, content in corpus.items():
        title = ""
        section_lines: list[str] = []
        for line in content.splitlines():
            if line.startswith("# "):
                title = line.strip()
                continue
            if line.startswith("## "):
                if section_lines:
                    body = "\n".join(section_lines).strip()
                    if body:
                        chunks.append((f"chk-{idx}", filename, f"{title}\n{body}".strip()))
                        idx += 1
                section_lines = [line.strip()]
            else:
                section_lines.append(line)
        if section_lines:
            body = "\n".join(section_lines).strip()
            if body:
                chunks.append((f"chk-{idx}", filename, f"{title}\n{body}".strip()))
                idx += 1
    return chunks


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class InMemoryHybridIndex:
    """复刻 Youju 双路检索：百炼真实 Embedding 余弦 + 原生中文二元组 BM25 + 加权 RRF。"""

    def __init__(
        self, chunks: list[ChunkRecord], *, k1: float = 1.2, b: float = 0.75, rrf_k: int = 60
    ):
        self.chunks = {c.chunk_id: c for c in chunks}
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self.avg_len = statistics.mean(c.length for c in chunks) if chunks else 1.0
        self.df: dict[str, int] = {}
        for chunk in chunks:
            for term in chunk.tf:
                self.df[term] = self.df.get(term, 0) + 1
        self.n_docs = len(chunks)

    def _bm25(self, query_terms: list[str], chunk: ChunkRecord) -> float:
        score = 0.0
        for term in set(query_terms):
            tf = chunk.tf.get(term, 0)
            if tf == 0:
                continue
            df = self.df.get(term, 0)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            denom = tf + self.k1 * (1.0 - self.b + self.b * chunk.length / self.avg_len)
            score += idf * (tf * (self.k1 + 1.0) / denom)
        return score

    def search(self, query: str, query_vector: list[float], *, top_k: int) -> list[Evidence]:
        dense_scores = {cid: _cosine(query_vector, c.vector) for cid, c in self.chunks.items()}
        dense_ranked = sorted(dense_scores, key=lambda cid: dense_scores[cid], reverse=True)[:40]

        q_terms = tokenize(query)
        bm25_scores = {cid: self._bm25(q_terms, c) for cid, c in self.chunks.items()}
        bm25_ranked = [
            cid
            for cid in sorted(bm25_scores, key=lambda c: bm25_scores[c], reverse=True)
            if bm25_scores[cid] > 0
        ][:40]

        fused = reciprocal_rank_fusion(
            {"dense:0": dense_ranked, "bm25:0": bm25_ranked},
            rrf_k=self.rrf_k,
            weights={"dense": 1.0, "bm25": 1.0},
        )
        dense_set = set(dense_ranked)
        bm25_set = set(bm25_ranked)
        evidences: list[Evidence] = []
        for rank, (cid, fused_score) in enumerate(fused[:top_k], start=1):
            chunk = self.chunks[cid]
            channels = tuple(
                ch
                for ch, present in (("dense", cid in dense_set), ("bm25", cid in bm25_set))
                if present
            )
            evidences.append(
                Evidence(
                    citation_id=f"S{rank}",
                    chunk_id=cid,
                    text=chunk.text,
                    source=SourceRef(
                        document_id=chunk.filename,
                        filename=chunk.filename,
                        char_start=0,
                        char_end=len(chunk.text),
                    ),
                    dense_score=dense_scores[cid],
                    lexical_score=bm25_scores[cid],
                    fused_score=fused_score,
                    channels=channels,
                )
            )
        return evidences


def _evaluate_arm(
    cases: list[CalibCase],
    evidences_by_id: dict[str, list[Evidence]],
    latencies_by_id: dict[str, float],
    *,
    min_score: float,
    min_margin: float,
    lexical_min_overlap: float = 0.60,
) -> dict[str, Any]:
    thresholds = GateThresholds(
        min_score=min_score,
        min_margin=min_margin,
        lexical_min_overlap=lexical_min_overlap,
    )
    answerable = [c for c in cases if c.kind == "answerable"]
    unanswerable = [c for c in cases if c.kind == "unanswerable"]

    hits = 0
    mrr_sum = 0.0
    ans_low_score = 0
    ans_low_margin = 0
    ans_other_refusal = 0
    ans_accepted = 0

    for case in answerable:
        ev = evidences_by_id[case.id][:5]
        rank = next(
            (
                pos + 1
                for pos, item in enumerate(ev)
                if item.source.filename == case.gold_doc
                and all(t in item.text for t in case.gold_terms)
            ),
            None,
        )
        if rank is not None:
            hits += 1
            mrr_sum += 1.0 / rank

        decision = evaluate_gate(ev, question=case.question, thresholds=thresholds)
        if decision.route == "answer":
            ans_accepted += 1
        elif decision.failure_type == "low_score":
            ans_low_score += 1
        elif decision.failure_type == "low_margin":
            ans_low_margin += 1
        else:
            ans_other_refusal += 1

    unans_blocked = 0
    unans_low_score = 0
    unans_low_margin = 0
    unans_over_accept = 0
    for case in unanswerable:
        ev = evidences_by_id[case.id][:5]
        decision = evaluate_gate(ev, question=case.question, thresholds=thresholds)
        if decision.route == "answer":
            unans_over_accept += 1
        else:
            unans_blocked += 1
            if decision.failure_type == "low_score":
                unans_low_score += 1
            elif decision.failure_type == "low_margin":
                unans_low_margin += 1

    latencies = sorted(latencies_by_id[c.id] for c in cases)
    p50_raw = statistics.median(latencies) if latencies else 0.0
    p95_raw = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0

    n_ans = max(1, len(answerable))
    n_unans = max(1, len(unanswerable))
    false_refusal = ans_low_score + ans_other_refusal
    return {
        "thresholds": {"min_score": min_score, "min_margin": min_margin},
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "recall_at_5": round(hits / n_ans, 4),
        "mrr_at_5": round(mrr_sum / n_ans, 4),
        "answerable_accepted": ans_accepted,
        "false_refusal_rate": round(false_refusal / n_ans, 4),
        "false_refusal_low_score": ans_low_score,
        "false_clarify_rate": round(ans_low_margin / n_ans, 4),
        "false_clarify_low_margin": ans_low_margin,
        "abstention_rate": round(unans_blocked / n_unans, 4),
        "over_accept_rate": round(unans_over_accept / n_unans, 4),
        "unanswerable_low_score": unans_low_score,
        "unanswerable_low_margin": unans_low_margin,
        "p50_ms": round(p50_raw, 1),
        "p50_ms_raw": p50_raw,
        "p95_ms": round(p95_raw, 1),
    }


def _grid_calibrate(
    calib_cases: list[CalibCase],
    evidences_by_id: dict[str, list[Evidence]],
    latencies_by_id: dict[str, float],
) -> tuple[float, float, dict[str, Any]]:
    """在独立标定集上网格搜索最优 (min_score, min_margin)：最小化越界放行 + 误拒 + 误澄清。"""
    best_key: tuple[float, ...] | None = None
    best_pair = (0.20, 0.10)
    best_metrics: dict[str, Any] = {}
    score_grid = [round(x * 0.05, 2) for x in range(2, 16)]  # 0.10 .. 0.75
    margin_grid = [round(x * 0.05, 2) for x in range(0, 11)]  # 0.00 .. 0.50
    for min_score in score_grid:
        for min_margin in margin_grid:
            m = _evaluate_arm(
                calib_cases,
                evidences_by_id,
                latencies_by_id,
                min_score=min_score,
                min_margin=min_margin,
            )
            # 优先 0 越界放行，其次最小化可答题误拒+误澄清，平局偏向适中稳健阈值
            key = (
                m["over_accept_rate"],
                m["false_refusal_rate"] + m["false_clarify_rate"],
                m["false_refusal_rate"],
                abs(min_score - 0.35) + abs(min_margin - 0.15),
            )
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (min_score, min_margin)
                best_metrics = m
    return best_pair[0], best_pair[1], best_metrics


async def run_calibration() -> dict[str, Any]:
    base_settings = Settings().model_copy(update={"retrieve_top_k": 5, "rerank_candidates": 20})
    embed_models = build_models(
        base_settings.model_copy(update={"rerank_backend": "tei", "rerank_url": None})
    )
    try:
        raw_chunks = _split_chunks(FULL_CORPUS)
        chunk_vectors = await embed_models.embedding.embed([text for _, _, text in raw_chunks])
        records = [
            ChunkRecord(
                chunk_id=cid,
                filename=fname,
                text=text,
                vector=vec,
                tf=term_frequencies(text),
                length=max(1, len(tokenize(text))),
            )
            for (cid, fname, text), vec in zip(raw_chunks, chunk_vectors, strict=True)
        ]
        index = InMemoryHybridIndex(
            records, k1=base_settings.bm25_k1, b=base_settings.bm25_b, rrf_k=base_settings.rrf_k
        )

        # 1. Baseline: 无精排（RRF，含单次真实 Embedding 延迟）
        rrf_pool_by_id: dict[str, list[Evidence]] = {}
        rrf_top5_by_id: dict[str, list[Evidence]] = {}
        rrf_latency_by_id: dict[str, float] = {}
        for case in CASES:
            t0 = time.monotonic()
            qvec = (await embed_models.embedding.embed([case.question]))[0]
            pool = index.search(case.question, qvec, top_k=base_settings.rerank_candidates)
            rrf_latency_by_id[case.id] = (time.monotonic() - t0) * 1000.0
            rrf_pool_by_id[case.id] = pool
            rrf_top5_by_id[case.id] = pool[:5]
    finally:
        await embed_models.aclose()

    calib_cases = [c for c in CASES if c.split == "calib"]
    eval_cases = [c for c in CASES if c.split == "eval"]
    all_cases = list(CASES)

    rrf_eval = _evaluate_arm(
        eval_cases, rrf_top5_by_id, rrf_latency_by_id, min_score=0.20, min_margin=0.10
    )
    rrf_all = _evaluate_arm(
        all_cases, rrf_top5_by_id, rrf_latency_by_id, min_score=0.20, min_margin=0.10
    )

    rerank_configs = [
        {
            "name": "dashscope/gte-rerank-v2",
            "update": {
                "rerank_backend": "dashscope",
                "rerank_model": "gte-rerank-v2",
                "rerank_url": None,
            },
        },
        {
            "name": "openai-compatible/qwen3-rerank",
            "update": {
                "rerank_backend": "openai-compatible",
                "rerank_model": "qwen3-rerank",
                "rerank_url": "https://dashscope.aliyuncs.com/compatible-api/v1/reranks",
            },
        },
    ]

    rerank_reports: dict[str, Any] = {}
    for cfg in rerank_configs:
        s = base_settings.model_copy(update=cfg["update"])
        models = build_models(s)
        pipe = QAPipeline(
            Dependencies(settings=s, store=None, models=models, cache=None, parser=None)
        )  # type: ignore[arg-type]
        reranked_by_id: dict[str, list[Evidence]] = {}
        total_latency_by_id: dict[str, float] = {}
        rerank_only_ms: list[float] = []
        try:
            for case in CASES:
                t0 = time.monotonic()
                reranked = await pipe._rerank(case.question, rrf_pool_by_id[case.id])
                dt_rerank = (time.monotonic() - t0) * 1000.0
                if not reranked or any(item.rerank_score is None for item in reranked):
                    raise RuntimeError(f"{cfg['name']} 在用例 {case.id} 上发生静默降级，中止评测")
                rerank_only_ms.append(dt_rerank)
                reranked_by_id[case.id] = reranked
                total_latency_by_id[case.id] = rrf_latency_by_id[case.id] + dt_rerank
        finally:
            await models.aclose()

        uncal_eval = _evaluate_arm(
            eval_cases, reranked_by_id, total_latency_by_id, min_score=0.20, min_margin=0.10
        )
        uncal_all = _evaluate_arm(
            all_cases, reranked_by_id, total_latency_by_id, min_score=0.20, min_margin=0.10
        )

        cal_score, cal_margin, cal_split_metrics = _grid_calibrate(
            calib_cases, reranked_by_id, total_latency_by_id
        )
        cal_eval = _evaluate_arm(
            eval_cases,
            reranked_by_id,
            total_latency_by_id,
            min_score=cal_score,
            min_margin=cal_margin,
        )
        cal_all = _evaluate_arm(
            all_cases,
            reranked_by_id,
            total_latency_by_id,
            min_score=cal_score,
            min_margin=cal_margin,
        )

        rerank_reports[cfg["name"]] = {
            "rerank_only_p50_ms": round(statistics.median(rerank_only_ms), 1),
            "calibrated_thresholds": {"min_score": cal_score, "min_margin": cal_margin},
            "calib_split": cal_split_metrics,
            "eval_split": {
                "before_calibration": uncal_eval,
                "after_calibration": cal_eval,
                "p50_delta_vs_rrf_ms": round(cal_eval["p50_ms_raw"] - rrf_eval["p50_ms_raw"], 1),
            },
            "all_30": {
                "before_calibration": uncal_all,
                "after_calibration": cal_all,
                "p50_delta_vs_rrf_ms": round(cal_all["p50_ms_raw"] - rrf_all["p50_ms_raw"], 1),
            },
        }

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "embedding_model": base_settings.embedding_model,
        "corpus_docs": len(FULL_CORPUS),
        "chunk_count": len(records),
        "case_counts": {
            "total": len(all_cases),
            "calib": len(calib_cases),
            "eval": len(eval_cases),
        },
        "rrf_baseline": {"eval_split": rrf_eval, "all_30": rrf_all},
        "rerankers": rerank_reports,
    }


def render_markdown(report: dict[str, Any]) -> str:
    table_header = (
        "| 配置 | 门控阈值 (score / margin) | Recall@5 | MRR@5 | 误拒率 (`low_score`) "
        "| 误澄清率 (`low_margin`) | 不可答拦截率 | 越界放行率 | P50 延迟 | P50 增量 |"
    )
    table_sep = "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    lines = [
        "# 百炼精排消融与门控阈值标定报告",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 嵌入模型：`{report['embedding_model']}`（真实百炼 API）",
        (
            f"- 语料规模：{report['corpus_docs']} 篇企业文档 / "
            f"{report['chunk_count']} 个语义块（5 篇核心 + 5 篇同域高混淆文档）"
        ),
        (
            f"- 题集切分：共 {report['case_counts']['total']} 题 = "
            f"标定集 {report['case_counts']['calib']} 题（网格搜索阈值） + "
            f"独立评估集 {report['case_counts']['eval']} 题（零泄露验证）"
        ),
        "- 口径：纯检索 + 精排 + `evaluate_gate` 门控（不调用生成 LLM）",
        "",
        "## 独立评估集对比（18 题：12 可答 + 6 不可答）",
        "",
        table_header,
        table_sep,
    ]
    rrf = report["rrf_baseline"]["eval_split"]
    lines.append(
        f"| **无精排（RRF）** | `0.20 / 0.10` | {rrf['recall_at_5']:.3f} | {rrf['mrr_at_5']:.3f} | "
        f"{rrf['false_refusal_rate']:.1%} ({rrf['false_refusal_low_score']}) | "
        f"{rrf['false_clarify_rate']:.1%} ({rrf['false_clarify_low_margin']}) | "
        f"{rrf['abstention_rate']:.1%} | {rrf['over_accept_rate']:.1%} | "
        f"{rrf['p50_ms']} ms | +0.0 ms |"
    )
    for name, info in report["rerankers"].items():
        for tag, key in (("标定前", "before_calibration"), ("标定后", "after_calibration")):
            m = info["eval_split"][key]
            th = m["thresholds"]
            delta = round(m["p50_ms_raw"] - rrf["p50_ms_raw"], 1)
            lines.append(
                f"| **`{name}` ({tag})** | `{th['min_score']:.2f} / {th['min_margin']:.2f}` | "
                f"{m['recall_at_5']:.3f} | {m['mrr_at_5']:.3f} | "
                f"{m['false_refusal_rate']:.1%} ({m['false_refusal_low_score']}) | "
                f"{m['false_clarify_rate']:.1%} ({m['false_clarify_low_margin']}) | "
                f"{m['abstention_rate']:.1%} | {m['over_accept_rate']:.1%} | "
                f"{m['p50_ms']} ms | +{delta} ms |"
            )

    lines.extend(
        [
            "",
            "## 全量 30 题汇总（20 可答 + 10 不可答）",
            "",
            table_header,
            table_sep,
        ]
    )
    rrf_all = report["rrf_baseline"]["all_30"]
    lines.append(
        f"| **无精排（RRF）** | `0.20 / 0.10` | "
        f"{rrf_all['recall_at_5']:.3f} | {rrf_all['mrr_at_5']:.3f} | "
        f"{rrf_all['false_refusal_rate']:.1%} ({rrf_all['false_refusal_low_score']}) | "
        f"{rrf_all['false_clarify_rate']:.1%} ({rrf_all['false_clarify_low_margin']}) | "
        f"{rrf_all['abstention_rate']:.1%} | {rrf_all['over_accept_rate']:.1%} | "
        f"{rrf_all['p50_ms']} ms | +0.0 ms |"
    )
    for name, info in report["rerankers"].items():
        for tag, key in (("标定前", "before_calibration"), ("标定后", "after_calibration")):
            m = info["all_30"][key]
            th = m["thresholds"]
            delta = round(m["p50_ms_raw"] - rrf_all["p50_ms_raw"], 1)
            lines.append(
                f"| **`{name}` ({tag})** | `{th['min_score']:.2f} / {th['min_margin']:.2f}` | "
                f"{m['recall_at_5']:.3f} | {m['mrr_at_5']:.3f} | "
                f"{m['false_refusal_rate']:.1%} ({m['false_refusal_low_score']}) | "
                f"{m['false_clarify_rate']:.1%} ({m['false_clarify_low_margin']}) | "
                f"{m['abstention_rate']:.1%} | {m['over_accept_rate']:.1%} | "
                f"{m['p50_ms']} ms | +{delta} ms |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="百炼精排消融与门控阈值标定评测")
    parser.add_argument(
        "--out-dir",
        default="reports/samples",
        help="输出 JSON 与 Markdown 报告的目录",
    )
    args = parser.parse_args()

    report = asyncio.run(run_calibration())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "rerank-calibration.json"
    md_path = out_dir / "rerank-calibration.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"SAVED: {json_path} & {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
