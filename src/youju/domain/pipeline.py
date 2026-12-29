"""编排层：摄取 / 检索 / 问答，把端口串成一条可观测、可审计的链路。

这里没有框架魔法：一层就是一个显式函数，方便联调时逐段打桩与重放。
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

from youju.adapters.models import ModelBundle, ModelError
from youju.adapters.parsers import chunk_blocks
from youju.config import Settings
from youju.domain.retrieval import expand_queries
from youju.domain.traceability import (
    SYSTEM_PROMPT,
    GateThresholds,
    GenerationError,
    ModelAbstained,
    attribution,
    check_answer_shape,
    check_request_coverage,
    evaluate_gate,
    extractive_fallback,
    grounded_generate,
    render_answer,
    verify_claims,
)
from youju.observability import (
    ABSTENTIONS,
    QUERY_LATENCY,
    QUERY_REWRITES,
    RERANK_SCORE,
    RETRIEVAL_CHANNELS,
    RETRIEVAL_HITS,
    VERIFICATION_FAILURES,
    get_tracer,
    log,
)
from youju.ports import (
    Cache,
    ChunkDraft,
    Claim,
    DimensionMismatch,
    DocumentParser,
    Evidence,
    FailureType,
    ModelIdentityMismatch,
    QueryResult,
    QuerySpec,
    Route,
    RunRecord,
    SearchOptions,
    Store,
    TenantContext,
    UpstreamError,
)


def answer_fingerprint(settings: Settings) -> str:
    """回答相关的**全部**配置的指纹，用作缓存键的一部分。

    少一项就是一个坑：只带嵌入模型和 top_k 时，把校验阈值调高、换 chat 模型、
    开关精排或改写，旧缓存仍会直接命中「成功」，还会被记成新模型的产出。

    提示词也进指纹（直接取 ``SYSTEM_PROMPT`` 的摘要）：改提示词却忘了清缓存，
    等于用旧行为解释新配置，这在排障时最难查。
    """
    rerank_key_secret = (
        settings.rerank_api_key or settings.openai_api_key
        if settings.rerank_backend != "tei"
        else None
    )
    rerank_key_digest = (
        hashlib.sha256(rerank_key_secret.get_secret_value().encode("utf-8")).hexdigest()[:8]
        if rerank_key_secret and rerank_key_secret.get_secret_value()
        else ""
    )
    payload = {
        "backend": settings.model_backend,
        "embedding": settings.embedding_model,
        "chat": settings.chat_model,
        "top_k": settings.retrieve_top_k,
        "candidates": settings.retrieve_candidates,
        "hnsw_ef_search": settings.hnsw_ef_search,
        "rrf_k": settings.rrf_k,
        "w_dense": settings.rrf_weight_dense,
        "w_lexical": settings.rrf_weight_lexical,
        "bm25": [settings.bm25_k1, settings.bm25_b],
        "rerank_candidates": settings.rerank_candidates,
        "rerank": (
            [
                settings.rerank_backend,
                settings.rerank_model or "",
                settings.rerank_url or "",
                rerank_key_digest,
            ]
            if settings.rerank_enabled
            else False
        ),
        "rewrite": [settings.query_rewrite, settings.query_rewrite_max_queries],
        "gate": [
            settings.evidence_min_score,
            settings.evidence_min_margin,
            settings.evidence_lexical_min_overlap,
        ],
        "verifier": settings.verifier_coverage_threshold,
        "derived_tolerance": settings.derived_tolerance,
        "prompt": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class RateLimited(RuntimeError):
    """租户配额超限。"""


@dataclass(frozen=True)
class Dependencies:
    settings: Settings
    store: Store
    models: ModelBundle
    cache: Cache
    parser: DocumentParser


class IngestionPipeline:
    """摄取拆成两段：``save_document``（快速落原件）与 ``index_document``（同步准备并发布）。

    索引策略是**增量优先**：激活索引的嵌入模型与实际维度都一致时，只 upsert 这一份文档的块，
    其他文档原样保留；首次导入、换模型或维度变化时才做版本化全量重建（自动落到新分表）。
    ``ingest`` 是两者串联的同步入口，供 API、批处理与测试使用。
    """

    def __init__(self, deps: Dependencies) -> None:
        self.deps = deps

    async def save_document(
        self, tenant: TenantContext, kb_id: str, filename: str, content: bytes
    ) -> dict[str, Any]:
        """只写原件与文档元数据（同一事务、内容哈希去重、RLS 隔离），不碰索引。"""
        if len(content) > self.deps.settings.max_upload_bytes:
            raise ValueError("文件超过上传上限")
        saved = await self.deps.store.save_document(tenant, kb_id, filename, content, page_count=0)
        return {**saved, "filename": filename}

    async def _embed_drafts(
        self, drafts: Sequence[ChunkDraft]
    ) -> tuple[list[list[float] | None], int]:
        leaves = [draft for draft in drafts if draft.level != "parent"]
        if not leaves:
            raise ValueError("文档没有可嵌入的非父块")
        vectors = await self.deps.models.embedding.embed([draft.text for draft in leaves])
        if len(vectors) != len(leaves):
            raise ValueError("嵌入服务返回的向量数量与非父块数量不一致")
        actual_dim = len(vectors[0]) if vectors else 0
        if actual_dim <= 0 or any(len(vector) != actual_dim for vector in vectors):
            raise ValueError("嵌入服务返回的维度为空或不一致")
        leaf_vectors = iter(vectors)
        aligned = [None if draft.level == "parent" else next(leaf_vectors) for draft in drafts]
        return aligned, actual_dim

    async def _prepare(
        self, document_id: str, filename: str, content: bytes
    ) -> tuple[list[ChunkDraft], list[list[float] | None], int]:
        """解析 + 切块 + 嵌入，纯准备阶段：不碰已有索引。"""
        blocks = await self.deps.parser.parse(content, filename)
        drafts = chunk_blocks(
            blocks,
            document_id=document_id,
            filename=filename,
            target_chars=self.deps.settings.child_target_chars,
            overlap_chars=self.deps.settings.chunk_overlap_chars,
            parent_chars=self.deps.settings.parent_target_chars,
        )
        if not drafts:
            raise ValueError("文档没有可索引的块")
        vectors, actual_dim = await self._embed_drafts(drafts)
        return drafts, vectors, actual_dim

    async def index_document(
        self,
        tenant: TenantContext,
        kb_id: str,
        document_id: str,
        filename: str,
        content: bytes,
    ) -> dict[str, Any]:
        """把一份文档写进激活索引：同向量空间走增量，否则版本化全量重建。

        顺序是刻意的：**先解析、先嵌入，全部成功后才在数据库里让旧版本让位**。
        解析失败 / 模型超时 → 旧索引原样服务、内容代数不动（缓存也继续有效），
        本次待发布文档标为 ``failed``，不会出现「旧的删了、新的没进来、历史证据回取不到原件」。
        """
        tracer = get_tracer()
        with tracer.start_as_current_span("index_document") as span:
            span.set_attribute("youju.kb_id", kb_id)
            span.set_attribute("youju.filename", filename)
            try:
                current_drafts, current_vectors, actual_dim = await self._prepare(
                    document_id, filename, content
                )
            except Exception as error:
                # 准备失败：把 pending 标成 failed，避免它以后被误当成待发布版本。
                # 此时旧索引、旧文档、内容代数一律没动，旧版本继续服务。
                await self.deps.store.fail_document(tenant, document_id)
                if isinstance(error, (ModelError, OSError)):
                    raise UpstreamError(f"解析或嵌入失败，旧版本仍在服务：{error}") from error
                raise
            model_tag = f"{self.deps.settings.model_backend}:{self.deps.settings.embedding_model}"
            active = await self.deps.store.active_index_version(tenant, kb_id)
            same_space = (
                active is not None
                and str(active["embedding_model"]) == model_tag
                and int(active["embedding_dim"]) == actual_dim
            )

            if active is not None and same_space:
                index_id = str(active["id"])
                count = await self.deps.store.publish_document_chunks(
                    tenant,
                    index_id,
                    document_id,
                    filename,
                    list(zip(current_drafts, current_vectors, strict=True)),
                )
                mode = "incremental"
            else:
                # 向量空间变了：所有 ready 文档都按新模型重新嵌入，否则门控阈值会失准。
                # 同名旧版本会在激活时降级，同内容改名时本次文档也只写一次。
                reusable = [
                    document
                    for document in await self.deps.store.list_documents(tenant, kb_id)
                    if str(document["filename"]) != filename and str(document["id"]) != document_id
                ]
                pairs: list[tuple[ChunkDraft, list[float] | None]] = []
                try:
                    for document in reusable:
                        raw = await self.deps.store.get_document_bytes(
                            tenant, str(document["content_sha256"])
                        )
                        drafts, vectors, other_dim = await self._prepare(
                            str(document["id"]), str(document["filename"]), raw
                        )
                        if other_dim != actual_dim:
                            raise ValueError("全量重建时嵌入维度不一致")
                        pairs.extend(zip(drafts, vectors, strict=True))
                except Exception as error:
                    await self.deps.store.fail_document(tenant, document_id)
                    if isinstance(error, (ModelError, OSError)):
                        raise UpstreamError(f"解析或嵌入失败，旧版本仍在服务：{error}") from error
                    raise
                pairs.extend(zip(current_drafts, current_vectors, strict=True))
                index_id = await self.deps.store.create_index_version(
                    tenant, kb_id, model_tag, actual_dim
                )
                count = await self.deps.store.replace_chunks(tenant, index_id, pairs)
                # 激活与「本次文档晋升 + 旧同名版本让位」同事务
                await self.deps.store.activate_index(
                    tenant,
                    index_id,
                    kb_id,
                    promote_document_id=document_id,
                    filename=filename,
                )
                mode = "rebuild"
            documents = await self.deps.store.list_documents(tenant, kb_id)

            await self.deps.store.audit(
                tenant, tenant.key_label, "ingest", f"{kb_id}/{filename}", tenant.trace_id
            )
            log.info(
                "index_complete",
                tenant_id=tenant.tenant_id,
                kb_id=kb_id,
                document_id=document_id,
                index_version_id=index_id,
                chunks=count,
                documents=len(documents),
                embedding_dim=actual_dim,
                mode=mode,
            )
            return {
                "document_id": document_id,
                "index_version_id": index_id,
                "chunk_count": count,
                "document_count": len(documents),
                "mode": mode,
            }

    async def ingest(
        self, tenant: TenantContext, kb_id: str, filename: str, content: bytes
    ) -> dict[str, Any]:
        """同步便捷入口：保存原件 + 立即索引（API / 批处理 / 测试使用）。"""
        saved = await self.save_document(tenant, kb_id, filename, content)
        result = await self.index_document(
            tenant,
            kb_id,
            str(saved["document_id"]),
            str(saved["filename"]),
            content,
        )
        return {
            **result,
            "content_sha256": str(saved["content_sha256"]),
            "stored_bytes": int(saved["size_bytes"]),
        }


class QAPipeline:
    def __init__(self, deps: Dependencies) -> None:
        self.deps = deps

    async def answer(
        self,
        tenant: TenantContext,
        question: str,
        kb_id: str,
        *,
        trace_id: str = "",
    ) -> QueryResult:
        started = time.monotonic()
        settings = self.deps.settings
        if not await self.deps.cache.allow(tenant.tenant_id, settings.rate_limit_per_minute):
            raise RateLimited("租户请求配额超限")

        cache_key = await self._cache_key(tenant, question, kb_id)
        cached = await self.deps.cache.get_json(cache_key) if cache_key else None
        if cached and cached.get("status") == "success":
            # 命中缓存也要走一遍落库：这次请求有自己的 trace_id 与 run_id，
            # 并且证据快照随响应返回——「有答案没证据」等于把可溯源降到「请相信我」。
            evidence = [Evidence.from_dict(item) for item in cached.get("evidence", [])]
            QUERY_LATENCY.observe(time.monotonic() - started)
            return await self._finish(
                tenant,
                question,
                kb_id,
                trace_id,
                started,
                "answer",
                str(cached["answer"]),
                tuple(cached.get("citations", [])),
                evidence,
                None,
                None,
                None,
                usage={"cache": "hit", "model": settings.chat_model},
            )

        tracer = get_tracer()
        with tracer.start_as_current_span("query") as span:
            span.set_attribute("youju.kb_id", kb_id)
            span.set_attribute("youju.trace_id", trace_id)
            try:
                queries = await self._queries(question)
                vectors = await self.deps.models.embedding.embed(queries)
                fetch_top_k = (
                    max(settings.retrieve_top_k, settings.rerank_candidates)
                    if self.deps.models.rerank is not None
                    else settings.retrieve_top_k
                )
                evidence = await self.deps.store.hybrid_search(
                    tenant,
                    kb_id,
                    [
                        QuerySpec(text=text, vector=vector)
                        for text, vector in zip(queries, vectors, strict=True)
                    ],
                    SearchOptions(
                        top_k=fetch_top_k,
                        candidates_per_channel=settings.retrieve_candidates,
                        rrf_k=settings.rrf_k,
                        weight_dense=settings.rrf_weight_dense,
                        weight_lexical=settings.rrf_weight_lexical,
                        bm25_k1=settings.bm25_k1,
                        bm25_b=settings.bm25_b,
                        embedding_model=f"{settings.model_backend}:{settings.embedding_model}",
                    ),
                )
            except ModelIdentityMismatch as error:
                return await self._finish(
                    tenant,
                    question,
                    kb_id,
                    trace_id,
                    started,
                    "abstain",
                    None,
                    (),
                    [],
                    str(error),
                    "model_mismatch",
                    str(error),
                )
            except DimensionMismatch as error:
                return await self._finish(
                    tenant,
                    question,
                    kb_id,
                    trace_id,
                    started,
                    "abstain",
                    None,
                    (),
                    [],
                    str(error),
                    "dimension_mismatch",
                    str(error),
                )
            except (ModelError, OSError) as error:
                return await self._finish(
                    tenant,
                    question,
                    kb_id,
                    trace_id,
                    started,
                    "abstain",
                    None,
                    (),
                    [],
                    "模型或存储不可用",
                    "upstream_error",
                    str(error),
                )
            RETRIEVAL_HITS.observe(len(evidence))
            for item in evidence:
                for channel in item.channels or ("none",):
                    RETRIEVAL_CHANNELS.labels(channel=channel).inc()

            evidence = await self._rerank(question, evidence)

            decision = evaluate_gate(
                evidence,
                question=question,
                thresholds=GateThresholds(
                    min_score=settings.evidence_min_score,
                    lexical_min_overlap=settings.evidence_lexical_min_overlap,
                    min_margin=settings.evidence_min_margin,
                ),
            )
            if decision.route != "answer":
                ABSTENTIONS.labels(failure_type=decision.failure_type or "unknown").inc()
                return await self._finish(
                    tenant,
                    question,
                    kb_id,
                    trace_id,
                    started,
                    decision.route,
                    None,
                    (),
                    list(decision.evidence),
                    decision.reason,
                    decision.failure_type,
                    decision.reason,
                )

            try:
                claims, generation, degraded_reason = await self._generate(
                    question, decision.evidence
                )
            except ModelAbstained as error:
                return await self._finish(
                    tenant,
                    question,
                    kb_id,
                    trace_id,
                    started,
                    "abstain",
                    None,
                    (),
                    list(decision.evidence),
                    str(error),
                    "no_value",
                    str(error),
                )
            report = verify_claims(
                claims,
                decision.evidence,
                coverage_threshold=settings.verifier_coverage_threshold,
                derived_tolerance=settings.derived_tolerance,
            )
            if not report.ok:
                VERIFICATION_FAILURES.labels(stage="generation").inc()
                log.warning("verification_failed", failures=list(report.failures))
                # 校验失败后改用抽取式：生成方式必须跟着改，否则报告会把「抄原文」
                # 记成 grounded，grounded-only 统计就失真了。
                generation = "extractive"
                degraded_reason = "verification_failed: " + "；".join(report.failures[:3])
                claims = extractive_fallback(decision.evidence, question=question)
                report = verify_claims(
                    claims,
                    decision.evidence,
                    coverage_threshold=settings.verifier_coverage_threshold,
                    derived_tolerance=settings.derived_tolerance,
                )
            if not report.ok or not claims:
                VERIFICATION_FAILURES.labels(stage="fallback").inc()
                return await self._finish(
                    tenant,
                    question,
                    kb_id,
                    trace_id,
                    started,
                    "abstain",
                    None,
                    (),
                    list(decision.evidence),
                    "生成内容未通过引用/数值校验：" + "；".join(report.failures[:3]),
                    "verification_failed",
                    "；".join(report.failures),
                )

            # 通过引用校验 ≠ 回答了问题：问「增长多少」只交两句原文，每句都被引用支撑，
            # 但用户没拿到那个数。这一步把「答非所问」挡在 success 之外。
            covered, coverage_reason = check_request_coverage(
                question,
                claims,
                decision.evidence,
                tolerance=settings.derived_tolerance,
            )
            if not covered:
                VERIFICATION_FAILURES.labels(stage="request_coverage").inc()
                return await self._finish(
                    tenant,
                    question,
                    kb_id,
                    trace_id,
                    started,
                    "abstain",
                    None,
                    (),
                    list(decision.evidence),
                    coverage_reason,
                    "incomplete_answer",
                    coverage_reason,
                )

            # 问题形态 ↔ 断言形态：是非题必须给出判定，整段答案不能完全跑题。
            # 与上一步分开调用，是因为失败原因不同（「没算」vs「没判」），归因要能区分。
            shaped, shape_reason = check_answer_shape(question, claims, decision.evidence)
            if not shaped:
                VERIFICATION_FAILURES.labels(stage="answer_shape").inc()
                # 对外只说「证据不足」，具体是形态判死还是主题跑偏留在日志里，
                # 否则事实题里的「未明确规定」会带着契约话术出现在响应中。
                log.info(
                    "answer_shape_rejected",
                    reason=shape_reason,
                    claims=[claim.text for claim in claims][:3],
                )
                return await self._finish(
                    tenant,
                    question,
                    kb_id,
                    trace_id,
                    started,
                    "abstain",
                    None,
                    (),
                    list(decision.evidence),
                    shape_reason,
                    "incomplete_answer",
                    shape_reason,
                )

            answer = render_answer(claims)
            citations = tuple(dict.fromkeys(cid for claim in claims for cid in claim.citations))
            result = await self._finish(
                tenant,
                question,
                kb_id,
                trace_id,
                started,
                "answer",
                answer,
                citations,
                list(decision.evidence),
                None,
                None,
                None,
                usage={
                    "model": settings.chat_model,
                    "claims": len(claims),
                    # 生成方式：grounded=模型按契约作答，extractive=调用/格式失败后的降级。
                    # 评测报告必须能区分这两者，否则「抽取式抄原文」会被算成模型成绩。
                    "generation": generation,
                    "degraded_reason": degraded_reason,
                },
            )
            if result.status == "success":
                await self.deps.cache.set_json(
                    cache_key,
                    {
                        "status": "success",
                        "answer": answer,
                        "citations": list(citations),
                        # 存完整证据快照：命中时必须能逐条显示引用，而不是只给一句话。
                        "evidence": [item.to_dict() for item in decision.evidence],
                    },
                    settings.cache_ttl_seconds,
                )
            QUERY_LATENCY.observe(time.monotonic() - started)
            return result

    async def _cache_key(self, tenant: TenantContext, question: str, kb_id: str) -> str:
        """缓存键 = 租户 + 知识库 + **内容指纹** + 模型与检索参数 + 问题摘要。

        内容指纹与模型指纹缺一不可：
        * 不指内容 → 文档更新后旧答案继续命中（增量导入不换索引版本，必须靠内容代数）；
        * 不指模型/参数 → 换嵌入模型或调 ``top_k`` 之后，仍在返回按旧参数算出的答案。
        """
        token = await self.deps.store.cache_token(tenant, kb_id)
        if not token:
            return ""
        settings = self.deps.settings
        question_digest = hashlib.sha256(question.encode("utf-8")).hexdigest()
        return (
            f"youju:query:{tenant.tenant_id}:{kb_id}:{token}:"
            f"{answer_fingerprint(settings)}:{question_digest}"
        )

    async def _queries(self, question: str) -> list[str]:
        """原问句 + 可选改写；改写失败只记日志，不阻断问答。"""
        settings = self.deps.settings
        if not settings.query_rewrite:
            return [question]
        queries = await expand_queries(
            self.deps.models.chat, question, limit=settings.query_rewrite_max_queries
        )
        if len(queries) > 1:
            QUERY_REWRITES.observe(len(queries))
        return queries

    async def _rerank(self, question: str, evidence: list[Evidence]) -> list[Evidence]:
        """精排：只对融合后的前 N 条重排，避免把 reranker 当第二遍全量检索用。"""
        settings = self.deps.settings
        top_k = settings.retrieve_top_k
        if not evidence:
            return []
        if self.deps.models.rerank is None:
            return evidence[:top_k]
        pool = evidence[: settings.rerank_candidates]
        try:
            scores = await self.deps.models.rerank.rerank(question, [item.text for item in pool])
        except ModelError as error:
            log.warning("rerank_skipped", error=str(error))
            return evidence[:top_k]
        if len(scores) != len(pool):
            log.warning("rerank_size_mismatch", received=len(scores), expected=len(pool))
            return evidence[:top_k]
        reranked = [
            item.with_rerank(float(score)) for item, score in zip(pool, scores, strict=True)
        ]
        reranked.sort(key=lambda item: item.gate_score, reverse=True)
        RERANK_SCORE.observe(reranked[0].gate_score if reranked else 0.0)
        return [
            replace(item, citation_id=f"S{index}")
            for index, item in enumerate(reranked[:top_k], start=1)
        ]

    async def _generate(
        self, question: str, evidence: Sequence[Evidence]
    ) -> tuple[list[Claim], str, str | None]:
        """返回 (断言, 生成方式, 降级原因)。生成方式要能对外说清楚。"""
        try:
            claims = await grounded_generate(
                self.deps.models.chat, question=question, evidence=evidence
            )
            return claims, "grounded", None
        except (GenerationError, ModelError) as error:
            # ModelAbstained 是 GenerationError 的子类但语义不同：模型明确说证据不足，
            # 不能降级抄原文；这里只处理「调用失败 / 输出格式不合法」。
            if isinstance(error, ModelAbstained):
                raise
            log.warning("grounded_generation_fallback", error=str(error))
            return extractive_fallback(evidence, question=question), "extractive", str(error)

    async def _finish(
        self,
        tenant: TenantContext,
        question: str,
        kb_id: str,
        trace_id: str,
        started: float,
        route: str,
        answer: str | None,
        citations: tuple[str, ...],
        evidence: list[Evidence],
        reason: str | None,
        failure_type: str | None,
        detail: str | None,
        usage: dict[str, Any] | None = None,
    ) -> QueryResult:
        latency_ms = int((time.monotonic() - started) * 1000)
        record = RunRecord(
            question=question,
            route=route,
            answer=answer,
            citations=list(citations),
            evidence=[item.to_dict() for item in evidence],
            failure_type=failure_type,
            reason=reason,
            trace_id=trace_id,
            latency_ms=latency_ms,
            usage=usage or {},
            kb_id=kb_id,
        )
        run_id = await self.deps.store.save_run(tenant, record)
        await self.deps.store.audit(
            tenant, tenant.key_label, "query", f"{kb_id}/{run_id}", trace_id
        )
        if route == "answer" and answer:
            status_value = "success"
        elif route == "clarify":
            status_value = "clarify"
        else:
            status_value = "abstain"
        status = cast(
            Literal["success", "clarify", "abstain", "verification_failed", "error"],
            status_value,
        )
        info = attribution(failure_type, detail or reason or "")
        log.info(
            "query_complete",
            tenant_id=tenant.tenant_id,
            run_id=run_id,
            trace_id=trace_id,
            route=route,
            failure_type=failure_type,
            root_cause=info["root_cause"],
            latency_ms=latency_ms,
        )
        return QueryResult(
            status=status,
            answer=answer,
            citations=citations,
            evidence=tuple(evidence),
            route=cast(Route, route),
            reason=reason,
            failure_type=cast(FailureType | None, failure_type),
            run_id=run_id,
            trace_id=trace_id,
            usage=usage or {},
        )
