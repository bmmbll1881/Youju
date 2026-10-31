"""知识库管理：统计与删除的知识库生命周期接口。

删除是破坏性操作，必须验证：级联真的生效、共享对象不被误删、统计口径（活跃片段 vs 历史累计）。
"""

import asyncio

from evidence_reflective_rag.schemas import DocumentStatus


def _upload(container, kb_id: str, filename: str, content: bytes) -> None:
    container.ingestion.accept_upload(kb_id, filename, content)


def _build(container, kb_id: str) -> str:
    return asyncio.run(container.ingestion.build_index(kb_id, activate=True))


def test_stats_separate_active_chunks_from_history(container):
    kb = container.repository.create_knowledge_base("统计库")
    _upload(container, kb.id, "a.md", b"# A\n\n2025 revenue is 100.\n")
    _build(container, kb.id)
    # 再建一版索引：旧版本仍在库里，但"活跃片段"只算当前版本
    _build(container, kb.id)

    stats = container.repository.knowledge_base_stats(kb.id)
    assert stats["documents"] == 1
    assert stats["index_versions"] == 2
    assert stats["active_chunks"] > 0
    assert stats["chunks"] == stats["active_chunks"] * 2


def test_delete_removes_knowledge_base_and_cascades(container):
    kb = container.repository.create_knowledge_base("待删库")
    _upload(container, kb.id, "a.md", b"# A\n\ncontent\n")
    _build(container, kb.id)
    run = container.repository.create_run(kb.id, "问题")

    result = container.repository.delete_knowledge_base(kb.id)

    assert result is not None
    assert result["documents"] == 1
    assert container.repository.get_knowledge_base(kb.id) is None
    assert container.repository.list_documents(kb.id) == []
    assert container.repository.list_index_versions(kb.id) == []
    assert container.repository.get_run(run.id) is None, "问答记录必须随知识库一起删除"


def test_delete_reports_orphan_objects_only(container):
    """内容相同但属于不同知识库的文档共用同一个对象文件，不能报成可回收。"""
    first = container.repository.create_knowledge_base("库一")
    second = container.repository.create_knowledge_base("库二")
    shared = b"# same\n\nshared content\n"
    _upload(container, first.id, "same.md", shared)
    _upload(container, second.id, "same.md", shared)

    result = container.repository.delete_knowledge_base(first.id)

    assert result is not None
    assert result["object_shas"] == [], "另一个知识库仍在引用同一个对象"

    # 删掉第二个后，该对象才成为孤儿
    result = container.repository.delete_knowledge_base(second.id)
    assert result is not None
    assert len(result["object_shas"]) == 1


def test_delete_missing_knowledge_base_returns_none(container):
    assert container.repository.delete_knowledge_base("kb_not_exists") is None


def test_delete_only_touches_the_target_knowledge_base(container):
    keep = container.repository.create_knowledge_base("保留库")
    drop = container.repository.create_knowledge_base("删除库")
    _upload(container, keep.id, "keep.md", b"# keep\n\nkeep content\n")
    _upload(container, drop.id, "drop.md", b"# drop\n\ndrop content\n")
    _build(container, keep.id)
    _build(container, drop.id)

    container.repository.delete_knowledge_base(drop.id)

    assert container.repository.get_knowledge_base(keep.id) is not None
    ready = container.repository.get_ready_documents(keep.id)
    assert [d.filename for d in ready] == ["keep.md"]
    assert ready[0].status is DocumentStatus.READY
