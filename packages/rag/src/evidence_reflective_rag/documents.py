"""文档解析：原始字节内容寻址入库，按需在内存抽成纯文本后切分章节。

解决问题
--------
改造前只按扩展名白名单放行，缺少大小上限、magic bytes 校验、页数上限与 Unicode
清洗（可被超大文件 OOM、改后缀绕过、零宽/bidi 字符做提示注入）。本模块在解析入口
接入 ``security.py`` 的三道校验，并用领域异常统一拒绝。

知识点：Content-Addressable Storage（内容 SHA256 作为对象键）、流式大小上限、
magic bytes 内容嗅探、Unicode bidi/零宽注入防护。
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import PurePath

from pydantic import BaseModel, Field

# 从统一异常体系导入并对外重导出，保持 ``documents.DocumentError`` 的历史导入路径。
from .errors import DocumentError
from .security import (
    DEFAULT_MAX_PDF_PAGES,
    DEFAULT_MAX_UPLOAD_BYTES,
    sanitize_text,
    sniff_suffix,
    validate_upload_bytes,
)

#: 知识库导入支持的后缀，CLI 收集层与引擎校验层共用这一处定义。
SUPPORTED_DOC_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".py",
        ".json",
        ".yml",
        ".yaml",
        ".example",
        ".pdf",
        ".docx",
        ".html",
        ".htm",
    }
)

_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})

#: HTML 中需要换行分隔的块级标签，避免相邻段落粘成一串。
_HTML_BLOCKS = ["p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "td", "th"]


class ParsedSection(BaseModel):
    title: str | None = None
    text: str
    start: int
    end: int


class ParsedDocument(BaseModel):
    filename: str
    content_sha256: str
    sections: list[ParsedSection] = Field(default_factory=list)
    size_bytes: int = 0


def safe_filename(filename: str) -> str:
    """安全化文件名"""
    name = PurePath(filename or "upload.txt").name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    if not name:
        raise DocumentError("invalid filename")
    return name


def content_sha256(content: bytes) -> str:
    """计算 SHA256"""
    return hashlib.sha256(content).hexdigest()


def validate_extension(filename: str) -> str:
    """验证扩展名"""
    suffix = PurePath(filename).suffix.lower()
    if suffix not in SUPPORTED_DOC_SUFFIXES:
        raise DocumentError(f"unsupported file extension: {suffix}")
    return suffix


def _html_text(content: bytes, *, max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES) -> str:
    """用 BeautifulSoup 抽可见文本：去掉脚本与样式，块级标签补换行。"""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(content.decode("utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "noscript", "head"]):
        tag.decompose()
    for tag in soup.find_all(_HTML_BLOCKS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    return "\n".join(line.strip() for line in soup.get_text().splitlines() if line.strip())


def _docx_text(content: bytes, *, max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES) -> str:
    """用 python-docx 抽正文段落与表格（表格按行保留单元格）。"""
    from docx import Document

    document = Document(io.BytesIO(content))
    lines = [para.text.strip() for para in document.paragraphs if para.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            line = " | ".join(cell for cell in cells if cell)
            if line:
                lines.append(line)
    return "\n".join(lines)


def _pdf_text(content: bytes, *, max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES) -> str:
    """抽取 PDF 文本；页数超上限直接拒绝，避免超大 PDF 把 pypdf 跑爆内存。"""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    if len(reader.pages) > max_pdf_pages:
        raise DocumentError(f"PDF page count {len(reader.pages)} exceeds limit {max_pdf_pages}")
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(line.strip() for line in "\n".join(pages).splitlines() if line.strip())


_TEXT_EXTRACTORS = {
    ".pdf": _pdf_text,
    ".docx": _docx_text,
    ".html": _html_text,
    ".htm": _html_text,
}


def extract_text(
    content: bytes,
    suffix: str,
    *,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> str:
    """把文件内容转成纯文本并做 Unicode 清洗；二进制/标记格式在内存抽取，不落盘。

    ``content`` 始终是原始字节，文件名与内容哈希不受抽取影响；抽取出的文本只用于
    建索引，因此引用回查到该文本，不保留原始页码与版式。
    """
    extractor = _TEXT_EXTRACTORS.get(suffix)
    if extractor is None:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentError("document must be UTF-8 encoded") from exc
    else:
        try:
            text = extractor(content, max_pdf_pages=max_pdf_pages)
        except DocumentError:
            raise
        except Exception as exc:
            raise DocumentError(f"failed to extract text from {suffix}: {exc}") from exc
    # 知识点：入库前统一清洗控制字符/零宽/bidi 注入，保证 chunk 文本与 prompt 安全。
    text = sanitize_text(text)
    if not text.strip():
        raise DocumentError("no extractable text (scanned image PDF or empty document)")
    return text


def parse_document(
    content: bytes,
    filename: str,
    *,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> ParsedDocument:
    """解析文档内容：大小/格式校验 → 抽取清洗文本 → 切分章节。"""
    if not content:
        raise DocumentError("empty file")

    # 三道安全闸：累计大小上限、magic bytes 内容嗅探、PDF 页数上限在 extract_text 内。
    validate_upload_bytes(content, max_bytes=max_bytes)
    safe_name = safe_filename(filename)
    suffix = validate_extension(safe_name)
    sniff_suffix(content, suffix)
    sha256 = content_sha256(content)
    text = extract_text(content, suffix, max_pdf_pages=max_pdf_pages)

    # 只有 Markdown 按标题切分；其余按整段处理，否则代码里的 ``# 注释``
    # 会被标题正则误认成章节。
    if suffix in _MARKDOWN_SUFFIXES:
        sections = _parse_markdown(text)
    else:
        sections = [ParsedSection(text=text, start=0, end=len(text))]

    return ParsedDocument(
        filename=safe_name,
        content_sha256=sha256,
        sections=sections,
        size_bytes=len(content),
    )


def _parse_markdown(text: str) -> list[ParsedSection]:
    """Markdown 章节解析（私有函数）"""
    # 匹配标准 Markdown 标题（# 开头）
    pattern = r"(?m)^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?\s*$"
    matches = list(re.finditer(pattern, text))

    sections = []

    if not matches:
        # 无标题：整个内容为一个段落
        return [ParsedSection(text=text, start=0, end=len(text))]

    # 处理前置内容（标题前的文本）
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        sections.append(
            ParsedSection(text=text[: matches[0].start()], start=0, end=matches[0].start())
        )

    # 处理每个标题及其内容
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.start() : end].strip()
        sections.append(
            ParsedSection(title=m.group(2).strip(), text=body, start=m.start(), end=end)
        )

    return sections
