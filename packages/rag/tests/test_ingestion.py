"""摄入层：切分、文档状态、索引构建、增量复用、知识库管理。

核心不变量：

- 切分按"标题 > 段落 > 列表 > 句子 > 子句"寻找边界，不越过长度上限；
- 索引只收录 ready 文档；重建时按"文本哈希 + 向量空间一致"复用旧向量；
- 删除知识库只删孤儿对象（被共享 sha 的对象保留），并同步运行时清单。
"""

import asyncio
import hashlib

import pytest

from evidence_reflective_rag.chunking import (
    _RE_CLAUSE,
    _RE_HEADING,
    _RE_LIST_ITEM,
    _RE_SENTENCE,
    _split_boundary,
    chunk_document,
)
from evidence_reflective_rag.documents import (
    DocumentError,
    ParsedSection,
    parse_document,
    safe_filename,
    validate_extension,
)
from evidence_reflective_rag.ingestion import IngestionService
from evidence_reflective_rag.models import DeterministicEmbeddingClient, EmbeddingBackend
from evidence_reflective_rag.schemas import DocumentStatus, IndexStatus


def test_chunks_do_not_exceed_target_length():
    chunks = chunk_document(
        [ParsedSection(text="abcdefghijk", start=0, end=11)], target_chars=5, overlap_chars=0
    )
    assert chunks
    assert all(len(chunk.text) <= 5 for chunk in chunks)


def test_adjacent_chunks_preserve_requested_overlap():
    chunks = chunk_document(
        [ParsedSection(text="abcdefghij", start=0, end=10)], target_chars=6, overlap_chars=2
    )
    assert [chunk.text for chunk in chunks] == ["abcdef", "efghij"]


def test_chunk_source_locations_are_preserved():
    chunks = chunk_document(
        [ParsedSection(title="Setup", text="abcdefgh", start=20, end=28)],
        target_chars=5,
        overlap_chars=0,
        document_name="guide.md",
    )
    assert [
        (chunk.source["start"], chunk.source["end"], chunk.source["section"]) for chunk in chunks
    ] == [(20, 25, "Setup"), (25, 28, "Setup")]
    assert chunks[0].contextual_text == "Document: guide.md | Section: Setup"


def test_chunks_never_cross_section_boundaries():
    sections = [
        ParsedSection(title="First", text="AAAA", start=0, end=4),
        ParsedSection(title="Second", text="BBBB", start=4, end=8),
    ]
    chunks = chunk_document(sections, target_chars=6, overlap_chars=1)
    assert [chunk.text for chunk in chunks] == ["AAAA", "BBBB"]
    assert [chunk.source["section"] for chunk in chunks] == ["First", "Second"]


def test_re_heading_matches_hashed_lines_with_newline_prefix():
    text = "intro\n# Title\nbody\n### Sub Section"
    matches = [match.group(0) for match in _RE_HEADING.finditer(text)]
    assert matches == ["\n# Title", "\n### Sub Section"]


def test_re_heading_requires_whitespace_after_hashes():
    assert _RE_HEADING.search("\n#NotATitle") is None
    assert _RE_HEADING.search("\n#### valid") is not None


def test_re_list_item_matches_bullet_and_ordered_markers():
    text = "list:\n- one\n* two\n1. three\n2) four\n  - nested"
    matches = [match.group(0) for match in _RE_LIST_ITEM.finditer(text)]
    assert matches == ["\n- ", "\n* ", "\n1. ", "\n2) ", "\n  - "]


def test_re_list_item_requires_whitespace_after_marker():
    assert _RE_LIST_ITEM.search("\n-item") is None
    assert _RE_LIST_ITEM.search("\n1.item") is None


def test_re_sentence_matches_english_terminators_before_space_or_end():
    text = "One. Two! Three?"
    matches = [match.group(0) for match in _RE_SENTENCE.finditer(text)]
    assert matches == [". ", "! ", "?"]
    assert _RE_SENTENCE.search("version 3.14") is None


def test_re_sentence_matches_chinese_terminators_without_spaces():
    text = "第一句。第二句！第三句？"
    matches = [match.group(0) for match in _RE_SENTENCE.finditer(text)]
    assert matches == ["。", "！", "？"]


def test_re_clause_matches_english_and_chinese_separators():
    english = [match.group(0) for match in _RE_CLAUSE.finditer("alpha, beta; gamma")]
    assert english == [", ", "; "]
    chinese = [match.group(0) for match in _RE_CLAUSE.finditer("甲，乙；丙")]
    assert chinese == ["，", "；"]


def test_split_boundary_prefers_chinese_sentence_end():
    text = "甲" * 48 + "。" + "乙" * 51
    assert _split_boundary(text, 0, 50) == 49


def test_split_boundary_falls_back_to_chinese_clause_end():
    text = "甲" * 48 + "，" + "乙" * 51
    assert _split_boundary(text, 0, 50) == 49


def test_non_utf8_document_is_rejected():
    with pytest.raises(DocumentError, match="UTF-8"):
        parse_document(b"\xff\xfe", "report.txt")


def test_invalid_extension_is_rejected():
    with pytest.raises(DocumentError, match="unsupported"):
        validate_extension("photo.png")


def test_path_traversal_filename_is_sanitized():
    assert safe_filename("../private/report.md") == "report.md"


def test_markdown_headings_are_preserved_as_sections():
    parsed = parse_document(b"intro\n# Revenue\n100\n## Q3\n120", "report.md")
    assert [section.title for section in parsed.sections] == [None, "Revenue", "Q3"]
    assert parsed.sections[1].start < parsed.sections[1].end


def test_plain_text_suffixes_are_accepted_and_kept_whole():
    for name, expected in (
        ("script.py", ".py"),
        ("data.json", ".json"),
        ("config.yml", ".yml"),
        ("settings.yaml", ".yaml"),
        ("app.env.example", ".example"),
    ):
        assert validate_extension(name) == expected

    parsed = parse_document(b"# comment\nprint('hi')\n", "script.py")
    assert len(parsed.sections) == 1
    assert parsed.sections[0].title is None
    assert parsed.sections[0].text == "# comment\nprint('hi')\n"


def test_yaml_comment_is_not_treated_as_heading():
    parsed = parse_document(b"revenue: 100\n# note\n", "settings.yaml")
    assert len(parsed.sections) == 1
    assert "revenue: 100" in parsed.sections[0].text


def test_unsupported_binary_formats_are_still_rejected():
    for name in ("legacy.doc", "book.xls", "photo.png"):
        with pytest.raises(DocumentError, match="unsupported"):
            validate_extension(name)


def _make_docx(*lines: str) -> bytes:
    """用 python-docx 生成真实 docx 样本。"""
    import io

    from docx import Document

    document = Document()
    for line in lines:
        document.add_paragraph(line)
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def _make_pdf(text: str | None) -> bytes:
    """构造最小 PDF；text=None 表示无可抽取文本（模拟扫描件）。"""
    import io

    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    if text is not None:
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        fonts = DictionaryObject({NameObject("/F1"): writer._add_object(font)})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_docx_paragraphs_are_extracted_without_losing_original_bytes():
    content = _make_docx("Revenue 100", "Second")
    parsed = parse_document(content, "report.docx")
    assert len(parsed.sections) == 1
    assert parsed.sections[0].text == "Revenue 100\nSecond"
    assert parsed.filename == "report.docx"
    assert parsed.size_bytes == len(content)
    assert parsed.content_sha256 == hashlib.sha256(content).hexdigest()


def test_docx_tables_are_extracted_row_by_row():
    import io

    from docx import Document

    document = Document()
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "季度"
    table.cell(0, 1).text = "毛利率"
    table.cell(1, 0).text = "Q3"
    table.cell(1, 1).text = "35%"
    out = io.BytesIO()
    document.save(out)
    parsed = parse_document(out.getvalue(), "table.docx")
    text = parsed.sections[0].text
    assert "季度 | 毛利率" in text and "Q3 | 35%" in text


def test_html_visible_text_is_extracted_without_markup():
    content = (
        "<html><head><style>.x{}</style></head><body><h1>Revenue</h1>"
        "<p>100 <b>万元</b></p><script>bad()</script></body></html>"
    ).encode()
    parsed = parse_document(content, "page.html")
    text = parsed.sections[0].text
    assert "Revenue" in text and "100 万元" in text
    assert "bad()" not in text and ".x{}" not in text
    assert len(parsed.sections) == 1


def test_pdf_text_is_extracted_and_original_bytes_are_preserved():
    content = _make_pdf("Revenue 100")
    parsed = parse_document(content, "report.pdf")
    assert "Revenue 100" in parsed.sections[0].text
    assert parsed.size_bytes == len(content)
    assert parsed.content_sha256 == hashlib.sha256(content).hexdigest()


def test_scanned_pdf_without_text_is_rejected():
    with pytest.raises(DocumentError, match="no extractable text"):
        parse_document(_make_pdf(None), "scan.pdf")


def test_object_store_reuses_content_and_round_trips_bytes(container):
    content = b"same content"
    first_path, first_hash = container.object_store.put(content)
    second_path, second_hash = container.object_store.put(content)
    assert first_path == second_path
    assert first_hash == second_hash == hashlib.sha256(content).hexdigest()
    assert container.object_store.read(first_hash) == content


def test_upload_parses_document_and_persists_artifact(container):
    kb = container.repository.create_knowledge_base("Manuals")
    document = container.ingestion.accept_upload(
        kb.id, "guide.md", b"# Setup\nInstall the package."
    )
    artifact = container.object_store.artifact_path(document.id)
    assert document.status is DocumentStatus.READY
    assert container.repository.get_document(document.id).status is DocumentStatus.READY
    assert artifact.exists()
    assert '"title": "Setup"' in artifact.read_text(encoding="utf-8")


def _chunk(document_id: str, text: str) -> dict:
    return {
        "document_id": document_id,
        "ordinal": 0,
        "text": text,
        "contextual_text": "Document: test.md | Section: Untitled",
        "source": {"document_id": document_id, "start": 0, "end": len(text), "section": None},
        "embedding": [0.1, 0.2],
    }


def test_index_version_round_trips_manifest_and_inactive_status(container):
    kb = container.repository.create_knowledge_base("Index")
    version_id = container.repository.create_index_version(
        kb.id, {"embedding_dimensions": 2}, [{"document_id": "doc_1", "chunk_count": 1}], 1
    )
    container.repository.update_index_status(version_id, IndexStatus.INACTIVE)
    version = container.repository.get_index_version(version_id)
    assert version.status is IndexStatus.INACTIVE
    assert version.document_manifest == [{"document_id": "doc_1", "chunk_count": 1}]


def test_replace_index_chunks_replaces_existing_rows(container):
    kb = container.repository.create_knowledge_base("Index")
    document = container.ingestion.accept_upload(kb.id, "test.md", b"one")
    version_id = container.repository.create_index_version(
        kb.id, {"embedding_dimensions": 2}, [], 0
    )
    container.repository.replace_index_chunks(version_id, [_chunk(document.id, "old")])
    container.repository.replace_index_chunks(version_id, [_chunk(document.id, "new")])
    assert [chunk.text for chunk in container.repository.load_dense_chunks(version_id)] == ["new"]


def test_active_index_chunks_are_immutable(container):
    kb = container.repository.create_knowledge_base("Immutable")
    document = container.ingestion.accept_upload(kb.id, "test.md", b"one")
    version_id = container.repository.create_index_version(
        kb.id, {"embedding_dimensions": 2}, [], 0
    )
    container.repository.replace_index_chunks(version_id, [_chunk(document.id, "original")])
    container.repository.activate_index_version(version_id, kb.id)
    with pytest.raises(ValueError, match="only building"):
        container.repository.replace_index_chunks(version_id, [_chunk(document.id, "changed")])
    assert [chunk.text for chunk in container.repository.load_dense_chunks(version_id)] == [
        "original"
    ]


def test_replace_index_chunks_rejects_wrong_dimension_and_document_ownership(container):
    first = container.repository.create_knowledge_base("First")
    second = container.repository.create_knowledge_base("Second")
    first_doc = container.ingestion.accept_upload(first.id, "first.md", b"one")
    second_doc = container.ingestion.accept_upload(second.id, "second.md", b"two")
    version_id = container.repository.create_index_version(
        first.id, {"embedding_dimensions": 2}, [], 0
    )
    wrong_dimension = _chunk(first_doc.id, "bad") | {"embedding": [0.1]}
    with pytest.raises(ValueError, match="dimension"):
        container.repository.replace_index_chunks(version_id, [wrong_dimension])
    with pytest.raises(ValueError, match="does not belong"):
        container.repository.replace_index_chunks(version_id, [_chunk(second_doc.id, "wrong KB")])
    assert container.repository.load_dense_chunks(version_id) == []


def test_activation_rejects_version_from_another_knowledge_base(container):
    first = container.repository.create_knowledge_base("First")
    second = container.repository.create_knowledge_base("Second")
    version_id = container.repository.create_index_version(first.id, {}, [], 0)
    with pytest.raises(ValueError, match="does not belong"):
        container.repository.activate_index_version(version_id, second.id)
    assert container.repository.resolve_active_index(second.id) is None
    assert container.repository.get_index_version(version_id).status is IndexStatus.BUILDING


def test_v1_v2_activation_keeps_old_version_queryable(container):
    kb = container.repository.create_knowledge_base("Versions")
    container.ingestion.accept_upload(kb.id, "first.md", b"# One\nfirst content")
    v1 = asyncio.run(container.ingestion.build_index(kb.id))
    v1_chunks = container.repository.load_dense_chunks(v1)

    container.ingestion.accept_upload(kb.id, "second.md", b"# Two\nsecond content")
    v2 = asyncio.run(container.ingestion.build_index(kb.id))

    assert container.repository.resolve_active_index(kb.id) == v2
    assert container.repository.get_index_version(v1).status is IndexStatus.INACTIVE
    assert container.repository.get_index_version(v2).status is IndexStatus.ACTIVE
    assert [chunk.text for chunk in container.repository.load_dense_chunks(v1)] == [
        chunk.text for chunk in v1_chunks
    ]
    assert len(container.repository.load_dense_chunks(v2)) > len(v1_chunks)


def test_index_build_api_builds_and_activates_index(client, container):
    kb = container.repository.create_knowledge_base("API")
    container.ingestion.accept_upload(kb.id, "api.md", b"# API\nindex content")
    response = client.post(f"/v1/knowledge-bases/{kb.id}/index-builds")
    assert response.status_code == 200
    version_id = response.json()["index_version_id"]
    assert container.repository.resolve_active_index(kb.id) == version_id
    assert container.repository.get_index_version(version_id).status is IndexStatus.ACTIVE


def test_index_build_records_effective_embedding_backend(container):
    kb = container.repository.create_knowledge_base("Provenance")
    container.ingestion.accept_upload(kb.id, "source.md", b"# Source\ncontent")
    version_id = asyncio.run(container.ingestion.build_index(kb.id))
    config = container.repository.get_index_version(version_id).config
    assert config["embedding_backend"] == "deterministic"
    assert config["embedding_dimensions"] == container.settings.embedding_dimensions
    assert config["embedding_model"] == container.settings.embedding_model
    assert config["embedding_base_url"] == container.settings.embedding_base_url.rstrip("/")
    assert config["embedding_algorithm"] == "char-ngram-v1"


class _CountingClient:
    """代理真实确定性客户端，记录调用次数与条数。"""

    backend = EmbeddingBackend.DETERMINISTIC

    def __init__(self):
        self.inner = DeterministicEmbeddingClient(384)
        self.calls = 0
        self.texts = 0

    @property
    def last_backend(self):
        return self.inner.last_backend

    @property
    def fallback(self):
        return self.inner

    @property
    def algorithm(self):
        return self.inner.algorithm

    async def embed(self, texts):
        if texts:
            self.calls += 1
            self.texts += len(texts)
        return await self.inner.embed(texts)


@pytest.fixture
def counter(monkeypatch):
    state = _CountingClient()
    monkeypatch.setattr(
        "evidence_reflective_rag.ingestion.embedding_client_for_build",
        lambda settings: state,
    )
    return state


def _kb_with_doc(container, name, content, filename="doc.md"):
    kb = container.repository.create_knowledge_base(name)
    container.ingestion.accept_upload(kb.id, filename, content.encode("utf-8"))
    return kb


INCREMENTAL_CONTENT = (
    "# 财务\n\n2025年第三季度营业收入为100万元。\n\n# 合同\n\n合同未约定自动续约期限。\n"
)


def test_second_build_reuses_all_vectors(container, counter):
    kb = _kb_with_doc(container, "Reuse", INCREMENTAL_CONTENT)

    first_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    first_calls = counter.texts
    assert first_calls > 0

    second_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    version = container.repository.get_index_version(second_id)

    assert first_id != second_id
    assert counter.texts == first_calls, "内容未变却重新算了向量"
    assert version.config["reused_chunks"] == version.chunk_count
    assert version.config["embedded_chunks"] == 0


def test_only_new_document_chunks_are_embedded(container, counter):
    kb = _kb_with_doc(container, "Incremental", INCREMENTAL_CONTENT)
    asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    before = counter.texts

    container.ingestion.accept_upload(
        kb.id,
        "extra.md",
        "# 补充\n\n2024年年度营业收入为320万元。\n".encode(),
    )
    version_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    version = container.repository.get_index_version(version_id)

    assert counter.texts > before
    assert version.config["embedded_chunks"] == counter.texts - before
    assert version.config["reused_chunks"] > 0
    assert (
        version.config["reused_chunks"] + version.config["embedded_chunks"] == version.chunk_count
    )


def test_switching_embedding_space_recomputes_everything(container, counter, monkeypatch):
    kb = _kb_with_doc(container, "Switch", INCREMENTAL_CONTENT)
    asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    first_total = counter.texts

    # 模拟换了嵌入模型：旧向量不能再复用
    switched = container.settings.model_copy(update={"embedding_model": "other-model"})
    container.ingestion.settings = switched
    version_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    version = container.repository.get_index_version(version_id)

    assert counter.texts == first_total + version.chunk_count
    assert version.config["reused_chunks"] == 0
    assert version.config["embedded_chunks"] == version.chunk_count
    assert version.config["embedding_model"] == "other-model"


def test_ingestion_service_is_used_by_repository_flow(container):
    """冒烟：增量逻辑不改变对外契约（仍返回新的版本 id，旧版本可查）。"""
    kb = _kb_with_doc(container, "Contract", INCREMENTAL_CONTENT)
    first = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
    second = asyncio.run(container.ingestion.build_index(kb.id, activate=True))

    assert isinstance(container.ingestion, IngestionService)
    assert container.repository.get_index_version(first) is not None
    assert container.repository.get_index_version(second) is not None
    assert container.repository.resolve_active_index(kb.id) == second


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
