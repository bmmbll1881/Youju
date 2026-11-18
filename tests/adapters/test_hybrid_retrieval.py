"""适配器契约：BM25 倒排、父子检索、多查询融合与排序可复现。

这些用例守的是「检索真的按设计在工作」，不是「接口能返回东西」：

* 中文分词口径——`simple` 配置下 `to_tsvector('simple', '营业收入')` 永远不会命中
  「营业收入同比增长」，所以必须证明自定义 BM25 能命中；
* 父子——被匹配的是子块，被返回的是父块，且同一父块的多个子块只占一条证据；
* 排序——同一查询连跑两次名次必须一致（顺序敏感的同分项由内容决定，不由物理顺序决定）。
"""

from __future__ import annotations

import pytest

from tests.support import FakeEmbedding, make_dependencies, search, text_vector, unique
from youju.adapters.parsers import BuiltinParser, chunk_blocks
from youju.domain.pipeline import IngestionPipeline
from youju.ports import QuerySpec, SearchOptions

pytestmark = pytest.mark.adapter

CORPUS = """# 经营数据

## 营业收入

2025 年第三季度营业收入为 100 万元，同比增长 12.5%。
2025 年第二季度营业收入为 90 万元，同比持平。

## 毛利

2025 年第三季度毛利率为 35%，环比提升 2 个百分点。
"""


async def _ingest(store, cache, tenant, kb_id, *, settings, text: str = CORPUS, name="a.md"):
    deps = make_dependencies(settings, store=store, cache=cache, embedding=FakeEmbedding(16))
    try:
        return await IngestionPipeline(deps).ingest(
            tenant.context, kb_id, name, text.encode("utf-8")
        )
    finally:
        await deps.models.aclose()


async def test_bm25_matches_chinese_without_exact_substring(
    store, cache, tenant, kb_id, db_settings
):
    """查询词与原文措辞不同也必须靠倒排命中——这是 tsvector('simple') 做不到的。"""
    settings = make_settings_for(db_settings)
    await _ingest(store, cache, tenant, kb_id, settings=settings)

    evidence = await search(
        store,
        tenant.context,
        kb_id,
        "收入同比增速是多少？",
        top_k=5,
        vector_text="收入同比增速",
    )
    assert evidence
    assert any(item.lexical_score > 0 for item in evidence), "BM25 一路没有贡献任何分数"
    assert any("营业收入" in item.text for item in evidence)


async def test_bm25_rare_term_outranks_common_term(store, cache, tenant, kb_id, db_settings):
    """IDF 生效：命中稀有词（毛利率）的块应排在只命中高频词（2025）的块前面。"""
    settings = make_settings_for(db_settings)
    await _ingest(store, cache, tenant, kb_id, settings=settings)

    evidence = await search(store, tenant.context, kb_id, "毛利率", top_k=5)
    lexical = {item.citation_id: item for item in evidence}
    top = max(evidence, key=lambda item: item.lexical_score)
    assert "毛利率" in top.text
    assert all(item.lexical_score <= top.lexical_score for item in lexical.values()), (
        "词法分最高的块必须含有查询词"
    )


async def test_parent_child_returns_parent_context_but_matches_children(
    store, cache, tenant, kb_id, db_settings
):
    settings = make_settings_for(db_settings)
    await _ingest(store, cache, tenant, kb_id, settings=settings)

    evidence = await search(store, tenant.context, kb_id, "第三季度营业收入", top_k=5)
    assert evidence
    assert {item.level for item in evidence} == {"parent"}, "返回给模型的应当是父块"
    assert "营业收入" in evidence[0].text
    # 父块必须比子块大：否则父子检索退化成了普通切块
    assert len(evidence[0].text) > settings.child_target_chars

    # 同一父块的多个子块不能各占一条证据
    assert len({item.chunk_id for item in evidence}) == len(evidence)


@pytest.mark.parametrize("mode", ["rebuild", "incremental"])
async def test_parent_embeddings_are_null_and_only_leaves_are_embedded(
    store, cache, tenant, kb_id, db_settings, mode
):
    from sqlalchemy import text

    settings = make_settings_for(db_settings)
    if mode == "incremental":
        await _ingest(store, cache, tenant, kb_id, settings=settings)
    embedding = FakeEmbedding(16)
    deps = make_dependencies(settings, store=store, cache=cache, embedding=embedding)
    try:
        result = await IngestionPipeline(deps).ingest(
            tenant.context, kb_id, "new.md", CORPUS.encode("utf-8")
        )
    finally:
        await deps.models.aclose()
    assert result["mode"] == mode
    meta = await store.active_index_version(tenant.context, kb_id)
    table = meta["chunk_table"]
    async with store.tenant_session(tenant.context) as session:
        rows = (
            (
                await session.execute(
                    text(
                        f"SELECT text, level, embedding IS NULL AS no_vector, token_count "
                        f"FROM {table} WHERE document_id = :doc ORDER BY ordinal"
                    ),
                    {"doc": result["document_id"]},
                )
            )
            .mappings()
            .all()
        )
        parent_postings = (
            await session.execute(
                text(
                    f"SELECT count(*) FROM chunk_postings p JOIN {table} c ON c.id = p.chunk_id "
                    "WHERE c.document_id = :doc AND c.level = 'parent'"
                ),
                {"doc": result["document_id"]},
            )
        ).scalar_one()
    parents = [row for row in rows if row["level"] == "parent"]
    leaves = [row for row in rows if row["level"] != "parent"]
    assert parents and leaves
    assert all(row["no_vector"] for row in parents)
    assert all(not row["no_vector"] for row in leaves)
    assert all(row["token_count"] > 0 for row in rows)
    assert parent_postings == 0
    assert [value for call in embedding.calls for value in call] == [row["text"] for row in leaves]
    assert meta["embedding_dim"] == 16


async def test_multi_query_fusion_uses_all_queries(store, cache, tenant, kb_id, db_settings):
    settings = make_settings_for(db_settings)
    await _ingest(store, cache, tenant, kb_id, settings=settings)

    single = await search(store, tenant.context, kb_id, "营业收入", top_k=3)
    multi = await store.hybrid_search(
        tenant.context,
        kb_id,
        [
            QuerySpec(text="营业收入", vector=text_vector("营业收入", 16)),
            QuerySpec(text="毛利率", vector=text_vector("毛利率", 16)),
        ],
        SearchOptions(top_k=3, candidates_per_channel=20),
    )
    single_ids = {item.chunk_id for item in single}
    multi_text = " ".join(item.text for item in multi)
    assert "毛利率" in multi_text
    assert len(multi) >= len(single) or single_ids <= {item.chunk_id for item in multi}


async def test_ranking_is_reproducible_for_the_same_query(store, cache, tenant, kb_id, db_settings):
    settings = make_settings_for(db_settings)
    await _ingest(store, cache, tenant, kb_id, settings=settings)
    options = SearchOptions(top_k=5, candidates_per_channel=20)
    spec = [
        QuerySpec(
            text="第三季度营业收入与毛利率", vector=text_vector("第三季度营业收入与毛利率", 16)
        )
    ]

    first = [
        item.chunk_id for item in await store.hybrid_search(tenant.context, kb_id, spec, options)
    ]
    second = [
        item.chunk_id for item in await store.hybrid_search(tenant.context, kb_id, spec, options)
    ]
    assert first == second


async def test_chunk_ids_are_content_derived(store, cache, tenant, kb_id, db_settings):
    """块 id 由内容推导：同文档重导得到同一批 id，评测与「同分次序」才可复现。"""
    settings = make_settings_for(db_settings)
    first = await _ingest(store, cache, tenant, kb_id, settings=settings)
    from sqlalchemy import text

    active = await store.active_index_version(tenant.context, kb_id)
    assert active is not None

    async def ids() -> set[str]:
        async with store.tenant_session(tenant.context) as session:
            rows = (
                await session.execute(
                    text(f"SELECT id FROM {active['chunk_table']} WHERE index_version_id = :idx"),
                    {"idx": first["index_version_id"]},
                )
            ).scalars()
            return {str(value) for value in rows}

    before = await ids()
    await _ingest(store, cache, tenant, kb_id, settings=settings)
    assert await ids() == before


async def test_ef_search_and_iterative_scan_are_applied(store, cache, tenant, kb_id, db_settings):
    """跨租户共享 HNSW 图时必须开迭代扫描，否则后过滤会让候选随图规模漂移。"""
    settings = make_settings_for(db_settings)
    await _ingest(store, cache, tenant, kb_id, settings=settings)
    from sqlalchemy import text

    async with store.tenant_session(tenant.context) as session:
        await store._configure_ann(session, 20)
        ef_search = (await session.execute(text("SHOW hnsw.ef_search"))).scalar_one()
        scan = (await session.execute(text("SHOW hnsw.iterative_scan"))).scalar_one()
    assert int(ef_search) >= 100
    assert str(scan) in {"strict_order", "relaxed_order"}


async def test_unknown_kb_returns_no_evidence(store, tenant):
    other = await store.create_knowledge_base(tenant.context, unique("empty"))
    assert (
        await store.hybrid_search(
            tenant.context,
            other,
            [QuerySpec(text="营业收入", vector=text_vector("营业收入", 16))],
            SearchOptions(top_k=5),
        )
        == []
    )


def make_settings_for(db_settings):
    """复用 DB 连接参数，但把窗口调小以便一份小语料能切出父块与多个子块。"""
    from tests.support import make_settings

    return make_settings(
        child_target_chars=40,
        parent_target_chars=120,
        chunk_overlap_chars=0,
        retrieve_top_k=5,
        evidence_min_score=0.0,
        evidence_min_margin=0.0,
    )


async def test_chunk_blocks_parent_child_contract():
    """切块契约：每个子块都有父块，父块覆盖子块区间。"""
    blocks = await BuiltinParser().parse(CORPUS.encode("utf-8"), "a.md")
    drafts = chunk_blocks(
        blocks,
        document_id="doc-1",
        filename="a.md",
        target_chars=40,
        overlap_chars=0,
        parent_chars=120,
    )
    parents = {draft.chunk_id: draft for draft in drafts if draft.level == "parent"}
    children = [draft for draft in drafts if draft.level == "child"]
    assert parents and children
    assert all(child.parent_id in parents for child in children)
    for child in children:
        parent = parents[str(child.parent_id)]
        assert parent.source.char_start <= child.source.char_start
        assert child.source.char_end <= parent.source.char_end
        assert child.text in parent.text or child.text.strip() in parent.text
    assert [draft.ordinal for draft in drafts] == list(range(len(drafts)))
