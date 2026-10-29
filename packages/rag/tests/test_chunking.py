from evidence_reflective_rag.chunking import (
    _RE_CLAUSE,
    _RE_HEADING,
    _RE_LIST_ITEM,
    _RE_SENTENCE,
    _split_boundary,
    chunk_document,
)
from evidence_reflective_rag.documents import ParsedSection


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
