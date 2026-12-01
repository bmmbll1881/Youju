"""单元测试：解析、切块区间与页码映射、版面服务适配器。"""

from __future__ import annotations

from io import BytesIO

import httpx
import pytest

from tests.support import make_settings
from youju.adapters.parsers import (
    BuiltinParser,
    RemoteLayoutParser,
    _blocks_from_text,
    build_parser,
    chunk_blocks,
)
from youju.ports import ParsedBlock

pytestmark = pytest.mark.unit


async def test_builtin_parser_text_keeps_heading_and_offsets():
    text = "# 经营数据\n2025年第三季度营业收入为100万元。\n\n毛利率为35%。\n"
    blocks = await BuiltinParser().parse(text.encode("utf-8"), "report.md")
    assert len(blocks) == 3
    assert all(block.heading_path == "经营数据" for block in blocks)
    assert blocks[0].text == "# 经营数据"
    assert blocks[0].char_start == 0
    assert blocks[1].char_start == len("# 经营数据") + 1
    assert blocks[1].char_end > blocks[1].char_start


async def test_builtin_parser_rejects_unknown_suffix():
    with pytest.raises(ValueError, match="不支持的文件类型"):
        await BuiltinParser().parse(b"binary", "report.exe")


async def test_builtin_parser_html_strips_script_and_style():
    html = (
        b"<html><head><title>t</title></head>"
        b"<body><script>bad()</script><p>good text</p></body></html>"
    )
    blocks = await BuiltinParser().parse(html, "page.html")
    joined = " ".join(block.text for block in blocks)
    assert "good text" in joined
    assert "bad()" not in joined


async def test_builtin_parser_pdf_scanned_page_points_to_layout_service():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(ValueError, match="版面解析服务"):
        await BuiltinParser().parse(buffer.getvalue(), "scanned.pdf")


def test_blocks_from_text_empty_lines_do_not_break_offsets():
    blocks = _blocks_from_text("甲行\n\n乙行")
    assert [block.text for block in blocks] == ["甲行", "乙行"]
    assert blocks[1].char_start > blocks[0].char_end


def test_chunk_blocks_preserves_locators_and_creates_overlap():
    blocks = [
        ParsedBlock(
            text=f"第{i}行营业收入数据为{i}00万元。",
            page_no=i,
            char_start=i * 30,
            char_end=i * 30 + 20,
        )
        for i in range(1, 5)
    ]
    drafts = chunk_blocks(
        blocks,
        document_id="doc-1",
        filename="report.md",
        target_chars=24,
        overlap_chars=8,
    )
    assert len(drafts) >= 2
    assert [draft.ordinal for draft in drafts] == list(range(len(drafts)))
    assert all(draft.source.document_id == "doc-1" for draft in drafts)
    assert all(draft.source.filename == "report.md" for draft in drafts)
    assert all(0 <= draft.source.char_start < draft.source.char_end for draft in drafts)
    assert drafts[0].source.page_no == 1
    assert drafts[1].source.char_start < drafts[0].source.char_end  # overlap 生效


def test_chunk_blocks_empty_and_too_short():
    assert chunk_blocks([], document_id="d", filename="f", target_chars=50, overlap_chars=0) == []
    short = [ParsedBlock(text="短")]
    assert (
        chunk_blocks(short, document_id="d", filename="f", target_chars=50, overlap_chars=0) == []
    )


async def test_remote_layout_parser_maps_bbox_and_page(monkeypatch):
    payload = {
        "blocks": [
            {
                "text": "表格内容",
                "heading_path": "附表",
                "page_no": 7,
                "char_start": 10,
                "char_end": 14,
                "bbox": {"x": 1.0, "y": 2.0},
                "kind": "table",
            },
            {"text": "   "},
        ]
    }
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["payload"] = request.read().decode("utf-8")
        return httpx.Response(200, json=payload)

    parser = RemoteLayoutParser("http://layout.internal/parse")
    await parser.client.aclose()
    parser.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        blocks = await parser.parse(b"pdf-bytes", "report.pdf")
    finally:
        await parser.aclose()
        monkeypatch.undo()
    assert len(blocks) == 1
    assert blocks[0].page_no == 7
    assert blocks[0].bbox == {"x": 1.0, "y": 2.0}
    assert blocks[0].kind == "table"
    assert "content_base64" in str(captured["payload"])
    assert captured["url"] == "http://layout.internal/parse"


def test_build_parser_switches_by_config():
    assert isinstance(build_parser(make_settings()), BuiltinParser)
    remote = build_parser(make_settings(parser_url="http://layout.internal/parse"))
    assert isinstance(remote, RemoteLayoutParser)


async def test_chunk_blocks_parent_child_contract():
    """切块契约：每个子块都有父块，父块覆盖子块区间。"""
    corpus = (
        "# 经营数据\n\n## 营业收入\n\n"
        "2025 年第三季度营业收入为 100 万元，同比增长 12.5%。\n"
        "2025 年第二季度营业收入为 90 万元，同比持平。\n\n"
        "## 毛利\n\n2025 年第三季度毛利率为 35%，环比提升 2 个百分点。\n"
    )
    blocks = await BuiltinParser().parse(corpus.encode("utf-8"), "a.md")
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
