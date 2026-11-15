"""文档解析与切块：保留页码、字符区间、标题路径，供引用回查。

内置解析器覆盖纯文本 / PDF / DOCX / HTML；企业里真正难的是扫描件与复杂表格，
因此提供 ``RemoteLayoutParser`` 端口接 Docling / MinerU 等版面解析服务，
配置 ``YOUJU_PARSER_URL`` 即可切换，不改任何上层代码。
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import httpx

from youju.config import Settings
from youju.ports import ChunkDraft, DocumentParser, ParsedBlock, SourceRef

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".py", ".json", ".yml", ".yaml", ".csv", ".log"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".docx", ".html", ".htm"}


def _blocks_from_text(text: str) -> list[ParsedBlock]:
    blocks: list[ParsedBlock] = []
    heading = ""
    offset = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            offset += 1
            continue
        if line.startswith("#") and len(line) < 120:
            heading = line.lstrip("# ").strip()
        blocks.append(
            ParsedBlock(
                text=line,
                heading_path=heading,
                char_start=offset,
                char_end=offset + len(line),
            )
        )
        offset += len(raw) + 1
    return blocks


class BuiltinParser:
    async def parse(self, content: bytes, filename: str) -> list[ParsedBlock]:
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"不支持的文件类型：{suffix}")
        if suffix == ".pdf":
            return await asyncio.to_thread(self._pdf, content)
        if suffix == ".docx":
            return await asyncio.to_thread(self._docx, content)
        if suffix in {".html", ".htm"}:
            return await asyncio.to_thread(self._html, content)
        return _blocks_from_text(content.decode("utf-8"))

    @staticmethod
    def _pdf(content: bytes) -> list[ParsedBlock]:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content))
        if len(reader.pages) > 500:
            raise ValueError("PDF 页数超过 500 页上限")
        blocks: list[ParsedBlock] = []
        offset = 0
        heading = ""
        for page_no, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            if not raw.strip():
                continue
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#") and len(line) < 120:
                    heading = line.lstrip("# ").strip()
                blocks.append(
                    ParsedBlock(
                        text=line,
                        heading_path=heading,
                        page_no=page_no,
                        char_start=offset,
                        char_end=offset + len(line),
                    )
                )
                offset += len(line) + 1
        if not blocks:
            raise ValueError("PDF 无可抽取文本（扫描件请接版面解析服务）")
        return blocks

    @staticmethod
    def _docx(content: bytes) -> list[ParsedBlock]:
        from docx import Document

        document = Document(BytesIO(content))
        lines: list[str] = []
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                lines.append(paragraph.text.strip())
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                lines.append(" | ".join(cells))
        return _blocks_from_text("\n".join(lines))

    @staticmethod
    def _html(content: bytes) -> list[ParsedBlock]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(content.decode("utf-8", errors="replace"), "html.parser")
        for tag in soup(["script", "style", "head"]):
            tag.decompose()
        return _blocks_from_text(soup.get_text("\n"))


class RemoteLayoutParser:
    """版面解析服务（Docling / MinerU）；返回带 bbox 与页码的结构化块。"""

    def __init__(self, url: str, timeout: float = 120.0) -> None:
        self.url = url
        self.client = httpx.AsyncClient(timeout=timeout)

    async def parse(self, content: bytes, filename: str) -> list[ParsedBlock]:
        response = await self.client.post(
            self.url,
            json={
                "filename": filename,
                "content_base64": base64.b64encode(content).decode("ascii"),
            },
        )
        response.raise_for_status()
        payload = response.json()
        return [
            ParsedBlock(
                text=str(item.get("text", "")),
                heading_path=str(item.get("heading_path", "")),
                page_no=item.get("page_no"),
                char_start=int(item.get("char_start", 0)),
                char_end=int(item.get("char_end", 0)),
                bbox=item.get("bbox"),
                kind=item.get("kind", "text"),
            )
            for item in payload.get("blocks", [])
            if item.get("text", "").strip()
        ]

    async def aclose(self) -> None:
        await self.client.aclose()


def build_parser(settings: Settings) -> DocumentParser:
    if settings.parser_url:
        return RemoteLayoutParser(settings.parser_url, settings.model_timeout_seconds)
    return BuiltinParser()


def _windows(joined: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """按字符窗口切分，边界优先落在换行 / 句号 / 分号。"""
    if size <= 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(joined):
        end = min(start + size, len(joined))
        if end < len(joined):
            lower = start + size // 2
            boundary = max(
                joined.rfind("\n", lower, end),
                joined.rfind("。", lower, end),
                joined.rfind("；", lower, end),
            )
            if boundary > start:
                end = boundary + 1
        spans.append((start, end))
        if end >= len(joined):
            break
        start = max(end - overlap, start + 1)
    return spans


def _locate(
    spans: Sequence[tuple[int, int, ParsedBlock]], start: int, end: int, fallback: ParsedBlock
) -> ParsedBlock:
    """取与区间相交的第一个块，用于继承页码 / 标题路径 / bbox。"""
    for block_start, block_end, block in spans:
        if block_end > start and block_start < end:
            return block
    return fallback


def chunk_blocks(
    blocks: Sequence[ParsedBlock],
    *,
    document_id: str,
    filename: str,
    target_chars: int,
    overlap_chars: int,
    parent_chars: int = 0,
) -> list[ChunkDraft]:
    """切块：``parent_chars=0`` 出单级块；>0 出「父块 + 子块」两级。

    父子检索的分工是刻意的：**子块负责被匹配**（短、主题集中，向量与 BM25 都更准），
    **父块负责被引用**（上下文完整，模型不至于只看到半句话就下结论）。
    ``ordinal`` 在全文档内连续，父子关系用 ``parent_id`` 表达。
    """
    if not blocks:
        return []
    joined = "\n".join(block.text for block in blocks)
    spans: list[tuple[int, int, ParsedBlock]] = []
    cursor = 0
    for block in blocks:
        spans.append((cursor, cursor + len(block.text), block))
        cursor += len(block.text) + 1

    drafts: list[ChunkDraft] = []
    ordinal = 0

    def make(start: int, end: int, level: str, parent_id: str | None) -> ChunkDraft | None:
        nonlocal ordinal
        text = joined[start:end].strip()
        if len(text) < 12:
            return None
        first = _locate(spans, start, end, blocks[0])
        draft = ChunkDraft(
            text=text,
            ordinal=ordinal,
            document_id=document_id,
            level=level,
            parent_id=parent_id,
            source=SourceRef(
                document_id=document_id,
                filename=filename,
                page_no=first.page_no,
                char_start=start,
                char_end=end,
                heading_path=first.heading_path,
                bbox=first.bbox,
            ),
        )
        ordinal += 1
        return draft

    if parent_chars <= 0:
        for start, end in _windows(joined, target_chars, overlap_chars):
            draft = make(start, end, "flat", None)
            if draft:
                drafts.append(draft)
        return drafts

    for parent_start, parent_end in _windows(joined, parent_chars, 0):
        parent = make(parent_start, parent_end, "parent", None)
        if parent is None:
            continue
        drafts.append(parent)
        parent_len = parent_end - parent_start
        # 子块取「不超过目标长度、且能把父块切成 2–4 段」的窗口；父块本身很小时就只有一个子块。
        child_chars = min(target_chars, max(parent_len // 3, 60))
        if child_chars >= parent_len:
            child = make(parent_start, parent_end, "child", parent.chunk_id)
            if child:
                drafts.append(child)
            continue
        for child_start, child_end in _windows(
            joined[parent_start:parent_end], child_chars, overlap_chars
        ):
            child = make(
                parent_start + child_start, parent_start + child_end, "child", parent.chunk_id
            )
            if child:
                drafts.append(child)
    return drafts
