import hashlib
import io
import re
import zipfile
from html.parser import HTMLParser
from pathlib import PurePath
from xml.etree import ElementTree

from pydantic import BaseModel, Field


class DocumentError(ValueError):
    pass


#: 知识库导入支持的后缀，CLI 收集层与引擎校验层共用这一处定义。
#: 纯文本类按 UTF-8 解码；``.pdf`` / ``.docx`` / ``.html`` 先在内存抽成文本。
#: 仅 ``.md`` / ``.markdown`` 按标题切分，其余按整段文本解析；
#: ``.example`` 覆盖 ``.env.example`` 一类文件（PurePath.suffix 只取最后一段）。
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


class _HTMLTextExtractor(HTMLParser):
    """抽取 HTML 可见文本：跳过脚本与样式，块级标签补换行。"""

    _BLOCKS = frozenset(
        {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "td", "th"}
    )
    _SKIPPED = frozenset({"script", "style", "head", "noscript"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIPPED:
            self._skip_depth += 1
        elif tag in self._BLOCKS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIPPED:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self._BLOCKS:
            self._parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def _html_text(content: bytes) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(content.decode("utf-8", errors="replace"))
    parser.close()
    return parser.text()


def _docx_text(content: bytes) -> str:
    """从 docx 的 ``word/document.xml`` 抽段落文本（含表格单元格内的段落）。"""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        xml = archive.read("word/document.xml")
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    root = ElementTree.fromstring(xml)
    lines = []
    for para in root.iter(f"{ns}p"):
        text = "".join(node.text or "" for node in para.iter(f"{ns}t"))
        if text.strip():
            lines.append(text.strip())
    return "\n".join(lines)


def _pdf_text(content: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(line.strip() for line in "\n".join(pages).splitlines() if line.strip())


_TEXT_EXTRACTORS = {
    ".pdf": _pdf_text,
    ".docx": _docx_text,
    ".html": _html_text,
    ".htm": _html_text,
}


def extract_text(content: bytes, suffix: str) -> str:
    """把文件内容转成纯文本；二进制/标记格式在内存中抽取，不落盘。

    ``content`` 始终是原始字节，文件名与内容哈希不受抽取影响；抽取出的文本只用于
    建索引，因此引用回查到该文本，不保留原始页码与版式。
    """
    extractor = _TEXT_EXTRACTORS.get(suffix)
    if extractor is None:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentError("document must be UTF-8 encoded") from exc
    try:
        text = extractor(content)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"failed to extract text from {suffix}: {exc}") from exc
    if not text.strip():
        raise DocumentError("no extractable text (scanned image PDF or empty document)")
    return text


def parse_document(content: bytes, filename: str) -> ParsedDocument:
    """解析文档内容：原始字节入库，按需在内存抽成文本后切分章节。"""
    if not content:
        raise DocumentError("empty file")

    safe_name = safe_filename(filename)
    suffix = validate_extension(safe_name)
    sha256 = content_sha256(content)
    text = extract_text(content, suffix)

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
