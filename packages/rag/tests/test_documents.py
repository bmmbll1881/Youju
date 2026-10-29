import pytest

from evidence_reflective_rag.documents import (
    DocumentError,
    parse_document,
    safe_filename,
    validate_extension,
)


def test_non_utf8_document_is_rejected():
    with pytest.raises(DocumentError, match="UTF-8"):
        parse_document(b"\xff\xfe", "report.txt")


def test_invalid_extension_is_rejected():
    with pytest.raises(DocumentError, match="unsupported"):
        validate_extension("report.pdf")


def test_path_traversal_filename_is_sanitized():
    assert safe_filename("../private/report.md") == "report.md"


def test_markdown_headings_are_preserved_as_sections():
    parsed = parse_document(b"intro\n# Revenue\n100\n## Q3\n120", "report.md")
    assert [section.title for section in parsed.sections] == [None, "Revenue", "Q3"]
    assert parsed.sections[1].start < parsed.sections[1].end
