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
    level: ``flat``（普通块）/ ``parent``（父块，用于给上下文）/ ``child``（子块，用于检索）
    parent_ordinal: 子块所属父块的 ordinal（父块为 None），用于入库时建立 parent_id
    """

    ordinal: int
    text: str
    contextual_text: str
    source: dict
    level: str = "flat"
    parent_ordinal: int | None = None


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


class _SectionView:
    """``chunk_document`` 只需要 text/start/title 三个属性；用轻量视图避免构造 DTO。"""

    __slots__ = ("start", "text", "title")

    def __init__(self, text: str, start: int, title: str | None) -> None:
        self.text = text
        self.start = start
        self.title = title


def chunk_parent_child(
    sections,
    *,
    child_chars: int = 400,
    parent_chars: int = 2400,
    child_overlap: int = 60,
    parent_overlap: int = 0,
    document_name: str = "Unknown",
) -> tuple[list[ChunkDraft], list[ChunkDraft]]:
    """父子分块：父块给上下文，子块给检索（small-to-big 的标准做法）。

    为什么这样切
    ------------
    * **检索质量看子块**：块越小，向量越"聚焦"，同一段长文本里只有一句话相关时，
      小子块不会被无关内容稀释，命中率更高；
    * **答案质量看父块**：命中子块后只把它那一两百字交给模型，常常缺主语、缺表格标题、
      缺上下文，抽取式答案容易断章取义——所以返回时用父块补齐；
    * 父子是**同一份文本的两种粒度**，因此父块与子块的字符区间必须可对齐
      （``source.start/end`` 都换算成文档全局偏移，子块区间 ⊂ 父块区间）。

    实现上复用 :func:`chunk_document` 的边界寻找逻辑（标题 > 段落 > 列表 > 句子 > 子句），
    先按 ``parent_chars`` 切父块，再把每个父块当"章节"按 ``child_chars`` 切成子块——
    这样两级的切分偏好一致，不会出现"父块在段落中间断、子块却在句子中断"的错位。

    Args:
        sections: 章节对象列表（需含 ``text`` / ``start`` / ``title``）
        child_chars: 子块目标字符数（检索单元）
        parent_chars: 父块目标字符数（上下文单元），必须大于 ``child_chars``
        child_overlap: 子块间重叠字符数
        parent_overlap: 父块间重叠字符数（默认 0：父块负责"覆盖"，重叠交给子块）
        document_name: 文档名，用于 contextual_text

    Returns:
        ``(parents, children)``。父块 ordinal 依次为 0..P-1；子块 ordinal 从 P 开始，
        并通过 ``parent_ordinal`` 指向父块——入库时据此把 ``parent_id`` 一次填好。

    Raises:
        ValueError: ``parent_chars <= child_chars`` 或切块参数非法
    """
    if parent_chars <= child_chars:
        raise ValueError("parent_chars must be greater than child_chars")
    if child_chars < 1 or child_overlap < 0 or child_overlap >= child_chars:
        raise ValueError("child_chars must be positive and child_overlap must be smaller")

    parents: list[ChunkDraft] = []
    for source_parent in chunk_document(sections, parent_chars, parent_overlap, document_name):
        source_parent.ordinal = len(parents)
        source_parent.level = "parent"
        source_parent.parent_ordinal = None
        parents.append(source_parent)

    children: list[ChunkDraft] = []
    offset = len(parents)
    for parent in parents:
        view = _SectionView(
            text=parent.text,
            # 换算成文档全局偏移，保证子块区间落在父块区间内
            start=int(parent.source.get("start") or 0),
            title=parent.source.get("section"),
        )
        for draft in chunk_document([view], child_chars, child_overlap, document_name):
            draft.ordinal = offset + len(children)
            draft.level = "child"
            draft.parent_ordinal = parent.ordinal
            draft.source["document_id"] = parent.source.get("document_id")
            # 子块继承父块的位置语义：section 取父块的章节，start/end 已是全局偏移
            children.append(draft)

    return parents, children
