import re
from dataclasses import dataclass


@dataclass
class ChunkDraft:
    """
    表示文档切分后的一个文本块草稿。
    ordinal: 块在全局输出序列中的序号（从0开始）
    text: 块的实际文本内容
    contextual_text: 用于提供上下文的描述性文本（例如文档名和章节名）
    source: 存储块来源信息的字典，包含 document_id, start, end, section
    """

    ordinal: int
    text: str
    contextual_text: str
    source: dict


def _build_contextual_text(section, document_name="Unknown"):
    """
    根据当前章节和文档名构造上下文字符串。
    格式：'Document: {文档名} | Section: {章节标题或"Untitled"}'
    """
    return f"Document: {document_name} | Section: {section.title or 'Untitled'}"


# 预编译正则，避免重复编译开销
_RE_HEADING = re.compile(r"\n(#{1,6}\s+.+)")
_RE_PARAGRAPH = re.compile(r"\n\s*\n")
_RE_LIST_ITEM = re.compile(r"\n(\s*[-*+]|\s*\d+[.)])\s+")
# 中文标点后通常直接接文字而无空白；英文标点仍要求后接空白或结尾，避免误切小数点、缩写等
_RE_SENTENCE = re.compile(r"[。！？]|[.!?](?:\s+|$)")
_RE_CLAUSE = re.compile(r"[，；]|[;,](?:\s+|$)")


def _split_boundary(text, start, limit):
    """
    在 [start, limit) 范围内寻找最佳切分点。
    优先级：标题 > 段落 > 列表项 > 句子 > 子句 > 硬截断
    """
    limit = min(limit, len(text))

    window = text[start:limit]

    best_pos = -1
    best_priority = -1

    def _update(pos: int, priority: int):
        """更新最佳切分点和优先级"""
        nonlocal best_pos, best_priority
        if pos > start and (
            priority > best_priority or (priority == best_priority and pos > best_pos)
        ):
            best_pos = pos
            best_priority = priority

    # 1. Markdown 标题（优先级最高，切分点在标题 \n 之前）
    headings = list(_RE_HEADING.finditer(window))
    if headings:
        _update(start + headings[-1].start(), 100)

    # 2. 段落边界
    paragraphs = list(_RE_PARAGRAPH.finditer(window))
    if paragraphs:
        _update(start + paragraphs[-1].end(), 80)

    # 3. 列表项边界（切分点在列表标记 \n 之前）
    list_items = list(_RE_LIST_ITEM.finditer(window))
    if list_items:
        last_item_start = start + list_items[-1].start()
        _update(last_item_start, 60)

    # 4. 句子边界
    sentences = list(_RE_SENTENCE.finditer(window))
    if sentences:
        _update(start + sentences[-1].end(), 40)

    # 5. 子句边界（逗号/分号兜底）
    clauses = list(_RE_CLAUSE.finditer(window))
    if clauses:
        _update(start + clauses[-1].end(), 20)

    # 有自然断点则返回最优
    if best_pos > start:
        return best_pos

    # 硬截断兜底 + 上限保护
    max_allowed = start + int((limit - start) * 1.5)
    safe_end = min(limit, max_allowed, len(text))

    return safe_end if safe_end > start else limit


def chunk_document(sections, target_chars=800, overlap_chars=100, document_name="Unknown"):
    """
    将文档的各个章节（sections）按目标字符数切分为多个文本块，支持块间重叠。

    参数:
        sections: 章节对象列表，每个对象应包含 text（文本）、start（在文档中的起始偏移）、title（标题）
        target_chars: 目标块大小（字符数），默认800
        overlap_chars: 相邻块之间的重叠字符数，必须小于 target_chars，默认100
        document_name: 文档名称，用于上下文描述
    返回:
        ChunkDraft 对象列表，每个元素代表一个切分后的块
    异常:
        ValueError: 如果 target_chars <= 0 或 overlap_chars < 0 或 overlap_chars >= target_chars
    """
    # 参数合法性检查
    if target_chars < 1 or overlap_chars < 0 or overlap_chars >= target_chars:
        raise ValueError("target_chars must be positive and overlap_chars must be smaller")

    out = []  # 存储所有块
    ordinal = 0  # 全局块序号

    for section in sections:
        text = section.text or ""  # 章节文本，若为 None 则视为空字符串
        start = 0  # 当前章节内的起始下标

        while start < len(text):
            # 计算本次窗口的理论上限（不超过文本末尾）
            limit = min(start + target_chars, len(text))

            # 如果已经到达文本末尾，则 end 就是 limit；否则尝试调整边界
            end = limit if limit == len(text) else _split_boundary(text, start, limit)

            # 如果调整后结束位置没有前进（例如窗口内全是空白），则强制设为 limit
            if end <= start:
                end = limit

            # 如果块非空，则生成 ChunkDraft 并加入结果
            if text[start:end]:
                out.append(
                    ChunkDraft(
                        ordinal=ordinal,
                        text=text[start:end],
                        contextual_text=_build_contextual_text(section, document_name),
                        source={
                            "document_id": None,  # 这里暂时未赋值，实际使用时可由外部填充
                            "start": section.start + start,  # 块在文档中的全局起始偏移
                            "end": section.start + end,  # 块在文档中的全局结束偏移
                            "section": section.title,  # 所属章节标题
                        },
                    )
                )
                ordinal += 1

            # 如果已经处理到文本末尾，退出循环
            if end >= len(text):
                break

            # 计算下一个块的起始位置：当前结束位置减去重叠字符数，但至少前进1个字符
            start = max(end - overlap_chars, start + 1)

    return out
