"""工作目录内受限的文件读写工具。

注册表分两层：
- ``LOCAL_TOOL_REGISTRY``：本地同步工具，带可执行 ``func``；
- ``MCP_TOOL_SPECS``：MCP 工具，只有入参模型与描述，执行走 ``tool_dispatch``。
``TOOL_REGISTRY`` 是两者的合并视图，仅供入参校验与提示词生成使用。

知识点：文件读缓存用 TTL + LRU 双策略。``lru_cache`` 没有 TTL，外部改写文件后
会一直读到旧内容；这里缓存 key 带 ``(path, mtime_ns, size)`` 指纹，并给指纹本身
也加 TTL——在 TTL 窗口内服务缓存（有界 stale），窗口到期后重新 stat，指纹变化即
自然失效。写操作只删对应文件的 key，不再全量 ``cache_clear()``。
"""

import os
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from text_react_agent.cache import TTLCache
from text_react_agent.config import (
    ALLOWED_SUFFIXES,
    FILE_CACHE_TTL_SECONDS,
    MAX_READ_CHARS,
    MAX_WRITE_CHARS,
    WORKSPACE,
)
from text_react_agent.logger import log_event

WORK_SPACE = WORKSPACE

#: 指纹快照（path -> (mtime_ns, size)），带 TTL：避免窗口内反复 stat，也保证最终一致性。
_STAT_SNAPSHOTS: TTLCache[str, tuple[int, int]] = TTLCache(
    maxsize=64, ttl_seconds=FILE_CACHE_TTL_SECONDS
)
#: 内容缓存，key 含 (path, mtime_ns, size)，LRU + TTL 双淘汰。
_FILE_CACHE: TTLCache[tuple[str, int, int], str] = TTLCache(
    maxsize=32, ttl_seconds=FILE_CACHE_TTL_SECONDS
)


class ReadFileInput(BaseModel):
    """读取文件内容的输入参数。"""

    path: str = Field(..., description="相对文件路径")
    model_config = ConfigDict(extra="forbid")


class WriteFileInput(BaseModel):
    """写入文件内容的输入参数。"""

    path: str = Field(..., description="相对文件路径")
    content: str = Field(..., description="要写入的内容")
    mode: Literal["w", "a"] = Field("w", description="w 覆盖，a 追加")
    model_config = ConfigDict(extra="forbid")


class KnowledgeSearchInput(BaseModel):
    """知识库查询的输入参数。

    ``knowledge_base`` 不枚举具体取值：别名由 RAG 侧配置（RAG_KB_ALIASES）决定，
    写死在 Agent 里会在换知识库时失效。传错时服务端会报错并列出可用知识库。
    """

    question: str = Field(..., min_length=1, description="需要从知识库回答的问题")
    knowledge_base: str | None = Field(
        None, description="知识库别名、名称或 ID；缺省使用服务端默认知识库"
    )
    model_config = ConfigDict(extra="forbid")


def safe_path(relative_path: str) -> Path:
    """解析相对路径，并拒绝工作目录外的访问。"""
    norm_path = os.path.normpath(relative_path)
    windows_path = PureWindowsPath(relative_path)
    if os.path.isabs(norm_path) or windows_path.is_absolute() or windows_path.drive:
        raise ValueError("不能使用绝对路径")

    path = (WORK_SPACE / norm_path).resolve()

    if not path.is_relative_to(WORK_SPACE):
        raise ValueError("路径越界：只能操作工作目录中的文件")
    if path.exists() and path.is_dir():
        raise ValueError("目标路径是目录，不允许操作")
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(f"不支持该文件类型{path.suffix}")

    return path


def _file_fingerprint(path: Path) -> tuple[int, int]:
    """返回带 TTL 缓存的文件指纹 ``(mtime_ns, size)``。"""
    cached = _STAT_SNAPSHOTS.get(str(path))
    if cached is not None:
        return cached
    stat = path.stat()
    fingerprint = (stat.st_mtime_ns, stat.st_size)
    _STAT_SNAPSHOTS.set(str(path), fingerprint)
    return fingerprint


def _read_file_cached(path: Path, fingerprint: tuple[int, int]) -> str:
    """按 ``(path, mtime_ns, size)`` 命中内容缓存；未命中则读盘并写入。"""
    key = (str(path), fingerprint[0], fingerprint[1])
    cached = _FILE_CACHE.get(key)
    if cached is not None:
        return cached
    content = path.read_text(encoding="utf-8")
    _FILE_CACHE.set(key, content)
    return content


def _invalidate_file_cache(path: Path) -> None:
    """写操作后只失效该文件的指纹与内容缓存，不影响其它文件。

    用 ``TTLCache.delete_where`` 一次原子清掉该路径的全部版本（内容缓存的 key 是
    ``(path, mtime_ns, size)``，同一文件可能有多个历史版本），而不是「快照 + 逐个删」。
    """
    key = str(path)
    _STAT_SNAPSHOTS.delete(key)
    _FILE_CACHE.delete_where(lambda cached_key: cached_key[0] == key)


def _read_file(inp: ReadFileInput) -> str:
    """读取白名单文件；内容超过 MAX_READ_CHARS（默认 100000）字符时截断。"""
    path = safe_path(inp.path)
    if not path.exists():
        raise FileNotFoundError(f"未找到文件：{inp.path}")

    content = _read_file_cached(path, _file_fingerprint(path))
    if len(content) > MAX_READ_CHARS:
        log_event(
            "tool_content_truncated",
            "tool",
            tool="read_file",
            path=inp.path,
            original_length=len(content),
            limit=MAX_READ_CHARS,
        )
        return content[:MAX_READ_CHARS] + f"\n文件内容过长，仅返回前 {MAX_READ_CHARS} 个字符"
    return content


def _write_file(inp: WriteFileInput) -> str:
    """以覆盖或追加模式写入白名单文件。"""
    path = safe_path(inp.path)
    content = inp.content
    mode = inp.mode

    if len(content) > MAX_WRITE_CHARS:
        log_event(
            "tool_content_truncated",
            "tool",
            tool="write_file",
            path=inp.path,
            original_length=len(content),
            limit=MAX_WRITE_CHARS,
        )
        content = content[:MAX_WRITE_CHARS]

    # 自动创建父目录，保证嵌套相对路径可以直接使用。
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode=mode, encoding="utf-8") as file:
        file.write(content)

    _invalidate_file_cache(path)  # 只失效本文件，不再全量清空
    return f"已向 {path.relative_to(WORK_SPACE)} 写入 {len(content)} 个字符"


LOCAL_TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "read_file": {
        "model": ReadFileInput,
        "func": _read_file,
        "description": "读取工作目录内的文本文件，返回文件内容（过长时截断）",
        "input_schema": ReadFileInput.model_json_schema(),
    },
    "write_file": {
        "model": WriteFileInput,
        "func": _write_file,
        "description": "将文本内容写入工作目录内的文件，支持覆盖(w)或追加(a)",
        "input_schema": WriteFileInput.model_json_schema(),
    },
}

#: MCP 工具只描述契约，不在这里执行（异步客户端由 tool_dispatch 负责）。
MCP_TOOL_SPECS: dict[str, dict[str, Any]] = {
    "knowledge_search": {
        "model": KnowledgeSearchInput,
        "description": (
            "查询已配置的 RAG 知识库并返回带 [S1] 引用的证据化答案；"
            "status 非 success 时不得自行作答"
        ),
        "input_schema": KnowledgeSearchInput.model_json_schema(),
    },
}

#: 合并视图：Agent 校验入参、生成提示词时必须看到全部工具。
TOOL_REGISTRY: dict[str, dict[str, Any]] = {**LOCAL_TOOL_REGISTRY, **MCP_TOOL_SPECS}


def available_tools() -> str:
    """返回逗号分隔的工具名，用于错误提示。"""
    return ", ".join(TOOL_REGISTRY.keys())


def execute_tool(tool_name: str, validated_input: BaseModel) -> str:
    """执行本地同步工具。

    Args:
        tool_name: 工具名称，必须存在于 ``LOCAL_TOOL_REGISTRY``
        validated_input: 已通过对应 Pydantic 模型校验的入参

    Returns:
        工具输出文本

    Raises:
        ValueError: 工具不存在，或该工具是 MCP 工具（必须走 execute_tool_async）
        TypeError: 入参模型与注册表声明不一致
    """
    tool = LOCAL_TOOL_REGISTRY.get(tool_name)
    if tool is None:
        if tool_name in MCP_TOOL_SPECS:
            raise ValueError(f"{tool_name} 是 MCP 工具，必须通过 execute_tool_async 调用")
        raise ValueError(f"未知工具：{tool_name}；可用工具：{available_tools()}")
    if not isinstance(validated_input, tool["model"]):
        raise TypeError(f"输入类型错误：{type(validated_input)} 不是 {tool['model']}")
    func = tool["func"]
    return func(validated_input)  # type: ignore


def execute_tool_from_dict(tool_name: str, raw: dict) -> str:
    """按工具名与原始字典校验入参后执行本地工具。"""
    if tool_name not in TOOL_REGISTRY:
        raise ValueError(f"未知工具：{tool_name}；可用工具：{available_tools()}")
    model_cls = TOOL_REGISTRY[tool_name]["model"]
    validated = model_cls.model_validate(raw)  # Pydantic v2
    return execute_tool(tool_name, validated)
