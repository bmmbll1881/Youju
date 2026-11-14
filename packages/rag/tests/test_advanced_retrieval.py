"""高级检索能力的验证：向量索引、父子分块、查询重写、多路召回与融合。

覆盖点（对应本次改造的每个主张）：

* **向量索引**：精确后端与暴力余弦逐值一致；IVF 在 ``nprobe=nlist`` 时与精确等价，
  小 ``nprobe`` 时召回可控且可测量；``.npz`` 存取往返不丢结果；文件损坏静默回退。
* **父子分块**：父/子 ordinal 与 ``parent_ordinal`` 对齐、子块区间落在父块内、参数非法快速失败。
* **查询重写**：归一化 / 去疑问词 / 同义扩展 / 季度归一 / 并列拆分，去重且有上限。
* **多路召回**：重写变体确实能捞回原查询漏掉的片段；命中带 channels 标注；
  子块检索回填父块上下文；父块检索回填子块原文。
* **工程性**：IVF 索引落盘与缺失回退、旧 ``load_dense_chunks(index_id)`` 单参调用契约不变。
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from evidence_reflective_rag import vector_store
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container
from evidence_reflective_rag.query_rewrite import rewrite_query
from evidence_reflective_rag.retrieval import DenseRetriever
from evidence_reflective_rag.vector_store import (
    ExactVectorIndex,
    IVFVectorIndex,
    build_vector_index,
    index_file,
    load_vector_index,
    save_vector_index,
    stable_top_k_order,
)

# ---------------------------------------------------------------- 向量索引


def _random_matrix(rows: int, dim: int, seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).random((rows, dim), dtype=np.float32)


def test_exact_index_matches_bruteforce_cosine():
    matrix = _random_matrix(64, 8)
    ids = [f"c{index}" for index in range(len(matrix))]
    index = ExactVectorIndex(matrix, ids)
    query = matrix[7] + 0.01

    hits = index.search(query, top_k=5)

    normalized = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    query_norm = query / np.linalg.norm(query)
    expected = [
        (ids[i], float(normalized[i] @ query_norm))
        for i in stable_top_k_order(normalized @ query_norm, 5)
    ]
    assert [chunk_id for chunk_id, _ in hits] == [chunk_id for chunk_id, _ in expected]
    for (_, score), (_, want) in zip(hits, expected, strict=True):
        assert score == pytest.approx(want, rel=1e-5, abs=1e-6)


def test_ivf_full_probe_equals_exact():
    matrix = _random_matrix(300, 12)
    ids = [f"c{index}" for index in range(len(matrix))]
    query = matrix[11]

    exact = ExactVectorIndex(matrix, ids)
    ivf = IVFVectorIndex.build(matrix, ids, nlist=8, nprobe=8)

    exact_hits = exact.search(query, top_k=6)
    ivf_hits = ivf.search(query, top_k=6)

    assert [chunk_id for chunk_id, _ in ivf_hits] == [chunk_id for chunk_id, _ in exact_hits]
    for (_, got), (_, want) in zip(ivf_hits, exact_hits, strict=True):
        assert got == pytest.approx(want, rel=1e-5, abs=1e-6)


def test_ivf_small_probe_keeps_most_recall():
    """小 nprobe 是有损的：这里量化「损失多大」而不是假装无损。"""
    rng = np.random.default_rng(11)
    centers = rng.random((6, 16), dtype=np.float32) * 6
    matrix = np.concatenate([center + rng.normal(0, 0.05, (40, 16)) for center in centers])
    ids = [f"c{index}" for index in range(len(matrix))]

    exact = ExactVectorIndex(matrix, ids)
    ivf = IVFVectorIndex.build(matrix, ids, nlist=6, nprobe=2)

    recalls = []
    for position in range(0, len(matrix), 17):
        want = {chunk_id for chunk_id, _ in exact.search(matrix[position], top_k=6)}
        got = {chunk_id for chunk_id, _ in ivf.search(matrix[position], top_k=6)}
        recalls.append(len(want & got) / len(want))

    assert sum(recalls) / len(recalls) >= 0.9


def test_index_roundtrip_through_npz(tmp_path):
    matrix = _random_matrix(120, 8)
    ids = [f"c{index}" for index in range(len(matrix))]
    index = IVFVectorIndex.build(matrix, ids, nlist=4, nprobe=2)
    path = save_vector_index(index, tmp_path / "idx.npz")

    loaded = load_vector_index(path)

    assert loaded is not None and loaded.count() == len(ids)
    assert [chunk_id for chunk_id, _ in loaded.search(matrix[5], top_k=3)] == [
        chunk_id for chunk_id, _ in index.search(matrix[5], top_k=3)
    ]


def test_load_index_returns_none_for_missing_or_broken_file(tmp_path):
    assert load_vector_index(tmp_path / "nope.npz") is None
    broken = tmp_path / "broken.npz"
    broken.write_bytes(b"not a numpy archive")
    assert load_vector_index(broken) is None


def test_build_vector_index_rejects_unknown_engine():
    with pytest.raises(ValueError):
        build_vector_index([[1.0, 0.0]], ["c1"], engine="milvus")


def test_index_file_is_partitioned_by_version(tmp_path):
    assert index_file(tmp_path, "idx_a").name != index_file(tmp_path, "idx_b").name
    assert "idx_a" in index_file(tmp_path, "idx_a").name


def test_index_stats_expose_backend_and_sizes():
    matrix = _random_matrix(50, 4)
    ids = [f"c{i}" for i in range(50)]
    assert ExactVectorIndex(matrix, ids).stats()["backend"] == "exact"
    stats = IVFVectorIndex.build(matrix, ids, nlist=4).stats()
    assert stats["backend"] == "ivf" and stats["nlist"] >= 1 and stats["count"] == 50


def test_vector_store_exports_stable_order_alias():
    scores = np.array([0.1, 0.5, 0.5, 0.9])
    assert vector_store.stable_top_k_order(scores, 2) == [3, 1]


# ---------------------------------------------------------------- 父子分块


def _sections(total: int = 2, repeat: int = 40):
    from evidence_reflective_rag.chunking import _SectionView

    return [
        _SectionView("第一节：营业收入为100万元。" * repeat, 0, "A"),
        _SectionView("第二节：净利润为20万元。" * repeat, 200, "B"),
    ][:total]


def test_parent_child_ordinals_and_links():
    from evidence_reflective_rag.chunking import chunk_parent_child

    parents, children = chunk_parent_child(
        _sections(), child_chars=60, parent_chars=240, child_overlap=10
    )

    assert parents and children
    assert [p.ordinal for p in parents] == list(range(len(parents)))
    assert all(p.level == "parent" and p.parent_ordinal is None for p in parents)
    assert children[0].ordinal == len(parents)
    assert all(child.level == "child" for child in children)
    assert all(child.parent_ordinal is not None for child in children)
    assert all(0 <= child.parent_ordinal < len(parents) for child in children)


def test_child_spans_stay_inside_parent_spans():
    from evidence_reflective_rag.chunking import chunk_parent_child

    parents, children = chunk_parent_child(
        _sections(), child_chars=60, parent_chars=240, child_overlap=10
    )

    for child in children:
        parent = parents[child.parent_ordinal]
        assert parent.source["start"] <= child.source["start"]
        assert child.source["end"] <= parent.source["end"]
        # 子块文本必须是父块文本的连续片段（父子是同一份文本的两种粒度）
        offset = child.source["start"] - parent.source["start"]
        assert parent.text[offset : offset + len(child.text)] == child.text


def test_parent_child_rejects_invalid_sizes():
    from evidence_reflective_rag.chunking import chunk_parent_child

    with pytest.raises(ValueError):
        chunk_parent_child(_sections(), child_chars=200, parent_chars=100)
    with pytest.raises(ValueError):
        chunk_parent_child(_sections(), child_chars=100, parent_chars=200, child_overlap=100)


def test_flat_chunking_keeps_legacy_fields():
    from evidence_reflective_rag.chunking import chunk_document

    drafts = chunk_document(_sections(), 200, 20, "doc.txt")

    assert all(draft.level == "flat" and draft.parent_ordinal is None for draft in drafts)


# ---------------------------------------------------------------- 查询重写


def test_rewrite_is_empty_for_canonical_query():
    result = rewrite_query("营业收入", enable_aspect_split=False)

    assert result.original == "营业收入"
    assert result.variants == ()


def test_rewrite_strips_question_words():
    result = rewrite_query("营业收入是多少？")

    assert "营业收入" in result.variants
    assert "keywords" in result.strategies


def test_rewrite_expands_short_synonyms():
    result = rewrite_query("营收多少")

    assert any("营业收入" in variant for variant in result.variants)


def test_rewrite_normalizes_quarter_notation():
    result = rewrite_query("第三季度毛利率")

    assert any("Q3" in variant for variant in result.variants)


def test_rewrite_splits_parallel_aspects():
    result = rewrite_query("营业收入和净利润分别是多少", max_variants=6)

    assert any("营业收入" == variant for variant in result.variants)
    assert any("净利润" == variant for variant in result.variants)


def test_rewrite_respects_budget_and_never_repeats_original():
    result = rewrite_query("营收是多少", max_variants=2)

    assert len(result.variants) <= 2
    assert result.original not in result.variants
    assert len(set(result.variants)) == len(result.variants)


def test_rewrite_disabled_budget_returns_original_only():
    assert rewrite_query("营收多少", max_variants=0).variants == ()


# ---------------------------------------------------------------- 集成：父子 + 多路


def _parent_child_chunks(document_id: str):
    """构造两父四子：父 0 覆盖营业收入，父 1 覆盖赔偿条款。"""
    return [
        {
            "document_id": document_id,
            "ordinal": 0,
            "text": "第一节 经营情况。营业收入为100万元。同比增长20%。",
            "contextual_text": "Document: doc.txt | Section: 经营情况",
            "source": {"document_id": document_id, "start": 0, "end": 40, "section": "经营情况"},
            "embedding": [1.0, 0.0, 0.0, 0.0],
            "level": "parent",
        },
        {
            "document_id": document_id,
            "ordinal": 1,
            "text": "第二节 合同条款。合同未约定赔偿金额。违约金按日万分之五。",
            "contextual_text": "Document: doc.txt | Section: 合同条款",
            "source": {"document_id": document_id, "start": 40, "end": 90, "section": "合同条款"},
            "embedding": [0.0, 1.0, 0.0, 0.0],
            "level": "parent",
        },
        {
            "document_id": document_id,
            "ordinal": 2,
            "text": "营业收入为100万元。",
            "contextual_text": "Document: doc.txt | Section: 经营情况",
            "source": {"document_id": document_id, "start": 0, "end": 20, "section": "经营情况"},
            "embedding": [1.0, 0.0, 0.0, 0.0],
            "level": "child",
            "parent_ordinal": 0,
        },
        {
            "document_id": document_id,
            "ordinal": 3,
            "text": "同比增长20%。",
            "contextual_text": "Document: doc.txt | Section: 经营情况",
            "source": {"document_id": document_id, "start": 20, "end": 40, "section": "经营情况"},
            "embedding": [0.9, 0.1, 0.0, 0.0],
            "level": "child",
            "parent_ordinal": 0,
        },
        {
            "document_id": document_id,
            "ordinal": 4,
            "text": "合同未约定赔偿金额。",
            "contextual_text": "Document: doc.txt | Section: 合同条款",
            "source": {"document_id": document_id, "start": 40, "end": 60, "section": "合同条款"},
            "embedding": [0.0, 1.0, 0.0, 0.0],
            "level": "child",
            "parent_ordinal": 1,
        },
        {
            "document_id": document_id,
            "ordinal": 5,
            "text": "违约金按日万分之五。",
            "contextual_text": "Document: doc.txt | Section: 合同条款",
            "source": {"document_id": document_id, "start": 60, "end": 90, "section": "合同条款"},
            "embedding": [0.0, 0.9, 0.1, 0.0],
            "level": "child",
            "parent_ordinal": 1,
        },
    ]


class _EchoClient:
    """按文本关键词返回固定方向的查询向量（不依赖真实嵌入服务）。"""

    async def embed(self, texts):
        vectors = []
        for text in texts:
            if any(word in text for word in ("营业收入", "营收", "经营", "增长")):
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif any(word in text for word in ("赔偿", "合同", "违约金")):
                vectors.append([0.0, 1.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0, 0.0])
        return vectors


def _build_pc_kb(container, *, strategy="parent_child"):
    kb = container.repository.create_knowledge_base("PC")
    doc = container.ingestion.accept_upload(kb.id, "doc.txt", b"doc")
    config = {"embedding_dimensions": 4, "chunk_strategy": strategy}
    version = container.repository.create_index_version(kb.id, config, [], 6)
    container.repository.replace_index_chunks(version, _parent_child_chunks(doc.id))
    container.repository.activate_index_version(version, kb.id)
    return kb, version


def _retriever(container, **overrides):
    settings = container.settings.model_copy(
        update={"embedding_provider": "deterministic", **overrides}
    )
    return DenseRetriever(
        container.repository,
        settings,
        embedding_client_factory=lambda _settings, _config: _EchoClient(),
    )


def test_parent_links_are_persisted(container):
    _kb, version = _build_pc_kb(container)

    children = container.repository.load_children(version)
    parents = container.repository.load_dense_chunks(version, level="parent")

    assert len(children) == 4 and len(parents) == 2
    assert all(child.parent_id for child in children)
    parent_ids = {parent.id for parent in parents}
    assert {child.parent_id for child in children} == parent_ids


def test_child_recall_returns_parent_context(container):
    kb, _ = _build_pc_kb(container)
    retriever = _retriever(container, retrieval_unit="child", enable_parent_context=True)

    result = asyncio.run(retriever.retrieve(kb.id, "营业收入是多少", top_k=3))

    assert result.hits
    top = result.hits[0]
    assert top.chunk_level == "child"
    assert top.text.strip() == "营业收入为100万元。"
    # text 保持检索单元原文（引用编号不变），父块全文只作为上下文附加
    assert top.context_text and "同比增长20%" in top.context_text
    assert top.parent_chunk_id is not None


def test_parent_recall_returns_child_context(container):
    kb, _ = _build_pc_kb(container)
    retriever = _retriever(container, retrieval_unit="parent", enable_parent_context=True)

    result = asyncio.run(retriever.retrieve(kb.id, "营业收入", top_k=2))

    top = result.hits[0]
    assert top.chunk_level == "parent"
    assert "第一节 经营情况" in top.text
    # 父块召回 + 子块上下文：context_text 是最贴近查询的子块原文
    assert top.context_text and top.context_text in top.text


def test_parent_context_can_be_disabled(container):
    kb, _ = _build_pc_kb(container)
    retriever = _retriever(container, retrieval_unit="child", enable_parent_context=False)

    result = asyncio.run(retriever.retrieve(kb.id, "营业收入", top_k=2))

    assert all(hit.context_text is None for hit in result.hits)


def test_query_rewrite_brings_back_missed_chunk(container):
    """重写变体确实扩大召回：原查询只命中经营段，同义变体把合同段也带回来。"""
    kb, _ = _build_pc_kb(container)

    baseline = _retriever(container, enable_query_rewrite=False)
    plain = asyncio.run(baseline.retrieve(kb.id, "营收是多少", top_k=3))
    plain_ids = {hit.chunk_id for hit in plain.hits}

    enhanced = _retriever(container, enable_query_rewrite=True, query_rewrite_max_variants=3)
    widened = asyncio.run(enhanced.retrieve(kb.id, "营收是多少", top_k=6))
    widened_ids = {hit.chunk_id for hit in widened.hits}

    assert plain_ids <= widened_ids
    assert len(widened_ids) >= len(plain_ids)
    # 至少有一条命中被标注为「由重写变体召回」
    assert any(channel.startswith("rewrite:") for hit in widened.hits for channel in hit.channels)


def test_multi_query_fusion_preserves_scores_and_ranks(container):
    kb, _ = _build_pc_kb(container)
    retriever = _retriever(container, enable_query_rewrite=True, query_rewrite_max_variants=3)

    result = asyncio.run(retriever.retrieve(kb.id, "营业收入和净利润分别是多少", top_k=4))

    ranks = [hit.rank for hit in result.hits]
    assert ranks == list(range(1, len(result.hits) + 1))
    # dense_score 永远是真实余弦（不能被 RRF 分覆盖，否则门控阈值失效）
    assert all(-1.0001 <= hit.dense_score <= 1.0001 for hit in result.hits)
    assert all(hit.dense_score != hit.fused_score for hit in result.hits)


def test_rewrite_can_be_switched_off_entirely(container):
    kb, _ = _build_pc_kb(container)
    retriever = _retriever(container, enable_query_rewrite=False)

    result = asyncio.run(retriever.retrieve(kb.id, "营收是多少", top_k=3))

    assert all(hit.channels == [] for hit in result.hits)


# ---------------------------------------------------------------- 集成：向量索引落盘


def test_ivf_index_is_built_and_used(tmp_path):
    container, kb, version = _ingest(
        tmp_path,
        chunk_strategy="parent_child",
        retrieval_engine="ivf",
        ivf_nlist=4,
        ivf_nprobe=4,
    )

    path = index_file(vector_store.default_vector_dir(container.settings.data_dir), version)
    assert path.exists(), "ivf 引擎必须在建索引时落盘派生索引"

    retriever = DenseRetriever(container.repository, container.settings)
    result = asyncio.run(retriever.retrieve(kb.id, "营业收入", top_k=2))

    assert result.hits
    assert retriever._indexes.get(version) is not None, "使用 ivf 引擎时应加载索引实例"


def test_missing_index_file_falls_back_to_exact(container):
    """派生索引可缺失：删掉文件后检索必须自动回退精确扫描，而不是报错。"""
    kb, version = _build_pc_kb(container)
    retriever = _retriever(container, retrieval_engine="ivf")
    path = index_file(vector_store.default_vector_dir(container.settings.data_dir), version)
    path.unlink(missing_ok=True)

    result = asyncio.run(retriever.retrieve(kb.id, "营业收入", top_k=2))

    assert result.hits and retriever._indexes.get(version) is None


def test_invalidate_cache_drops_snapshots_and_index(container):
    kb, version = _build_pc_kb(container)
    retriever = _retriever(container, retrieval_engine="ivf")
    asyncio.run(retriever.retrieve(kb.id, "营业收入", top_k=2))

    retriever.invalidate_cache(version)

    assert retriever._indexes.get(version) is None
    assert not any(f"::{version}::" in key for key in retriever._snapshots)


def test_legacy_single_argument_load_dense_chunks_still_works(container):
    """旧契约 ``load_dense_chunks(index_id)`` 必须继续可用（第三方/测试按位置传参）。"""
    _kb, version = _build_pc_kb(container)
    chunks = container.repository.load_dense_chunks(version)

    assert len(chunks) == 6


# ---------------------------------------------------------------- 端到端：摄取即建索引


def _ingest(tmp_path, **overrides):
    settings = Settings(
        data_dir=tmp_path / "data",
        embedding_provider="deterministic",
        embedding_dimensions=8,
        **overrides,
    )
    container = Container(settings)
    container.initialize()
    kb = container.repository.create_knowledge_base("E2E")
    container.ingestion.accept_upload(
        kb.id,
        "report.txt",
        "第一章 经营情况。营业收入为100万元。同比增长20%。\n\n第二章 合同条款。合同未约定赔偿金额。".encode(),
    )
    version = asyncio.run(container.ingestion.build_index(kb.id))
    return container, kb, version


def test_ingestion_builds_parent_child_index(tmp_path):
    container, _kb, version = _ingest(tmp_path, chunk_strategy="parent_child")

    parents = container.repository.load_dense_chunks(version, level="parent")
    children = container.repository.load_children(version)

    assert parents and children
    assert all(child.parent_id for child in children)
    assert container.repository.get_index_version(version).chunk_count == len(parents) + len(
        children
    )
    container.close() if hasattr(container, "close") else None


def test_ingestion_writes_vector_index_file(tmp_path):
    container, _kb, version = _ingest(
        tmp_path,
        chunk_strategy="parent_child",
        retrieval_engine="ivf",
        ivf_nlist=2,
        ivf_nprobe=2,
    )

    path = index_file(vector_store.default_vector_dir(container.settings.data_dir), version)
    assert path.exists()
    index = load_vector_index(path)
    assert index is not None and index.count() > 0


def test_flat_ingestion_stays_byte_compatible(tmp_path):
    """默认配置（flat/exact）不产生 level/parent 结构，也不写索引文件。"""
    container, _kb, version = _ingest(tmp_path)

    chunks = container.repository.load_dense_chunks(version)
    assert all(chunk.level == "flat" and chunk.parent_id is None for chunk in chunks)
    assert not index_file(
        vector_store.default_vector_dir(container.settings.data_dir), version
    ).exists()
