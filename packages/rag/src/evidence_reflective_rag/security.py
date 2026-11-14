"""上传与文本输入的安全边界：大小上限、magic bytes、Unicode 注入清洗。

解决问题
--------
改造前 ``api.py`` 直接 ``await file.read()``（无上限，可被超大文件打爆内存/OOM），
``documents.py`` 只按扩展名白名单校验，攻击者可以把任意二进制改后缀为 ``.txt``
塞进来，或利用 Unicode 双向覆盖字符 / 零宽字符做 Trojan Source 与提示注入
（视觉上是一段文本，模型/日志里是另一段）。

设计要点（面试知识点）
----------------------
- **流式分块 + 累计上限**：读取时累计字节数，越过 ``max_bytes`` 立即 413，
  不把整个文件读进内存（知识点：DoS / OOM 防护、背压）。
- **magic bytes 校验**：扩展名不可信，用文件头签名二次确认（PDF ``%PDF-``、
  DOCX/ZIP ``PK\\x03\\x04``），不匹配抛领域异常（知识点：Content Sniffing）。
- **Unicode 清洗**：去除 C0/C1 控制字符、零宽字符（U+200B-200D/U+FEFF）、
  bidi 覆盖字符（U+202A-202E/U+2066-2069 等），折叠异常空白
  （知识点：Trojan Source / 提示注入防护）。
- **领域异常**：统一用 ``errors.py`` 的 ``UploadRejected`` / ``DocumentError``，
  带稳定错误码，不回吐内部细节。
"""

from __future__ import annotations

import re

from .errors import DocumentError, UploadRejected

#: 与 ``Settings`` 默认一致；单独测试/CLI 直接调用 parse_document 时用这些宽松上限。
DEFAULT_MAX_UPLOAD_BYTES = 20_971_520  # 20 MiB
DEFAULT_MAX_PDF_PAGES = 500
#: 流式读取单块大小（64 KiB），避免一次分配过大缓冲。
UPLOAD_CHUNK_SIZE = 65_536

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"
_TEXT_SUFFIXES = frozenset(
    {".txt", ".md", ".markdown", ".py", ".json", ".yml", ".yaml", ".example"}
)

# 需要直接删除的危险码点：
# - C0 控制字符（保留 \n=0x0A、\t=0x09）、DEL(0x7F)、C1(0x80-0x9F)
# - 零宽字符 U+200B/200C/200D/FEFF
# - Unicode bidi 覆盖/隔离字符（Trojan Source）
_DANGEROUS_CHARS = (
    "".join(chr(code) for code in list(range(0x09)) + [0x0B, 0x0C] + list(range(0x0E, 0x20)))
    + "".join(chr(code) for code in range(0x7F, 0xA0))
    + "\u200b\u200c\u200d\ufeff"
    + "\u061c\u200e\u200f"
    + "".join(chr(code) for code in range(0x202A, 0x202F))
    + "".join(chr(code) for code in range(0x2066, 0x206A))
)
_STRIP_TABLE = {ord(char): None for char in _DANGEROUS_CHARS}

# 异常空白归一：行分隔符 -> \n；各类 Unicode 空格 -> 普通空格。
_WS_TRANSLATION = {ord(char): "\n" for char in "\u0085\u2028\u2029"}
_WS_TRANSLATION.update({ord(char): " " for char in "\u00a0\u1680\u202f\u205f\u3000"})
_WS_TRANSLATION.update({ord(char): " " for char in (chr(code) for code in range(0x2000, 0x200B))})

#: 折叠 2 个及以上水平空白为单个空格；保留换行，避免把段落结构抹平。
_HORIZONTAL_WS_RUN = re.compile(r"[^\S\n]{2,}")


def validate_upload_bytes(content: bytes, *, max_bytes: int) -> int:
    """校验字节总量不超过上限，返回长度；超限抛 :class:`UploadRejected`。

    知识点：这是 DoS/OOM 的第一道闸——调用方（流式读取）每累计一块就调用一次，
    越过上限立即拒绝，而不是等 ``read()`` 把整个文件吃进内存。
    """
    if max_bytes <= 0:
        raise UploadRejected("max_bytes must be positive", public_message="上传大小上限配置错误")
    size = len(content)
    if size > max_bytes:
        raise UploadRejected(
            f"upload exceeds limit: {size} > {max_bytes} bytes",
            public_message=f"上传内容超过 {max_bytes} 字节上限",
        )
    return size


def sniff_suffix(content: bytes, suffix: str) -> str:
    """按文件头签名校验扩展名真实性，返回 ``suffix``；不匹配抛领域异常。

    - ``.pdf`` 必须以 ``%PDF-`` 开头；
    - ``.docx`` 必须以 ``PK\\x03\\x04``（ZIP）开头；
    - 纯文本后缀必须可严格 UTF-8 解码（HTML 抽取器自带容错，不在此强校验）。

    知识点：扩展名是用户可控输入，不能作为格式判据；magic bytes 是文件内容层面的
    二次确认（Content Sniffing），能挡住「改后缀绕过白名单」。
    """
    normalized = suffix.lower()
    if normalized == ".pdf" and not content.startswith(_PDF_MAGIC):
        raise DocumentError("PDF magic bytes mismatch: expected %PDF- header")
    if normalized == ".docx" and not content.startswith(_ZIP_MAGIC):
        raise DocumentError("DOCX magic bytes mismatch: expected PK zip header")
    if normalized in _TEXT_SUFFIXES:
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentError("document must be UTF-8 encoded") from exc
    return normalized


def sanitize_text(text: str) -> str:
    """清洗不可信文本：去控制/零宽/bidi 字符、归一异常空白、折叠多余空白。

    保留 ``\\n`` 与 ``\\t`` 之外的可见字符与换行结构；对纯 ASCII/中文正常语料是
    近似恒等变换，因此不会改变既有索引向量。知识点：Trojan Source（bidi 覆盖）
    与零宽字符常被用来在 prompt / 日志里藏指令，入库前统一清洗。
    """
    if not text:
        return text
    cleaned = text.translate(_STRIP_TABLE)
    cleaned = cleaned.translate(_WS_TRANSLATION)
    # 单个 \t 也归为普通空格，避免下游分词/正则把它当结构差异
    cleaned = cleaned.replace("\t", " ")
    cleaned = _HORIZONTAL_WS_RUN.sub(" ", cleaned)
    return cleaned


__all__ = [
    "DEFAULT_MAX_PDF_PAGES",
    "DEFAULT_MAX_UPLOAD_BYTES",
    "UPLOAD_CHUNK_SIZE",
    "sanitize_text",
    "sniff_suffix",
    "validate_upload_bytes",
]
