import hashlib
import re
from pathlib import PurePath

from pydantic import BaseModel, Field


class DocumentError(ValueError):
    pass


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
    if suffix not in {".txt", ".md", ".markdown"}:
        raise DocumentError(f"unsupported file extension: {suffix}")
    return suffix


def parse_document(content: bytes, filename: str) -> ParsedDocument:
    """解析文档内容"""
    if not content:
        raise DocumentError("empty file")

    # 1. 安全化文件名
    safe_name = safe_filename(filename)

    # 2. 验证扩展名
    validate_extension(safe_name)

    # 3. 计算 SHA256
    sha256 = content_sha256(content)

    # 4. 解码文本
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentError("document must be UTF-8 encoded") from exc

    # 5. 解析章节
    suffix = PurePath(safe_name).suffix.lower()

    if suffix == ".txt":
        sections = [ParsedSection(text=text, start=0, end=len(text))]
    else:
        # Markdown 解析
        sections = _parse_markdown(text)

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
