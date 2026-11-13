from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from text_react_agent.defaults import (
    DEFAULT_ALLOWED_SUFFIXES,
    DEFAULT_KB,
    DEFAULT_KB_ALIASES,
)

# 加载 .env 文件中的环境变量
load_dotenv()


def _required_url(name: str) -> str:
    """获取必需的 URL 配置项。
    参数：
        name: 环境变量名称
    返回：
        去除首尾空格后的 URL 字符串
    异常：
        ValueError: 当环境变量不存在或为空时抛出
    """
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"{name} 是必需的配置项")
    return value


def _int_env(name: str, default: int, *, minimum: int | None = None, positive: bool = False) -> int:
    """从环境变量读取整数配置。
    参数：
        name: 环境变量名称
        default: 默认值
        minimum: 最小值限制（可选）
        positive: 是否必须为正数
    返回：
        解析后的整数值
    异常：
        ValueError: 当值不是整数、小于最小值或不为正数时抛出
    """
    raw = os.getenv(name)
    try:
        value = default if raw is None or not raw.strip() else int(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是整数") from error

    if positive and value <= 0:
        raise ValueError(f"{name} 必须大于 0")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} 必须至少为 {minimum}")
    return value


def _float_env(name: str, default: float, *, positive: bool = False) -> float:
    """从环境变量读取浮点数配置。
    参数：
        name: 环境变量名称
        default: 默认值
        positive: 是否必须为正数
    返回：
        解析后的浮点数值
    异常：
        ValueError: 当值不是数字或不为正数时抛出
    """
    raw = os.getenv(name)
    try:
        value = default if raw is None or not raw.strip() else float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是数字") from error

    if positive and value <= 0:
        raise ValueError(f"{name} 必须大于 0")
    return value


def _bool_env(name: str, default: bool) -> bool:
    """读取布尔环境变量 / Read a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _optional_path(name: str) -> Path | None:
    """读取可选路径配置，空值返回 None。

    Args:
        name: 环境变量名称

    Returns:
        展开用户目录后的 Path，未配置时返回 None
    """
    raw = (os.getenv(name) or "").strip()
    return Path(raw).expanduser() if raw else None


# ---------------------------------------------------------------- 路径自动推导
# 问答服务与知识库引擎共用同一个 venv，路径按仓库结构推导；
# 显式环境变量优先（便于对接外部知识库引擎）。


def _find_repo_root() -> Path:
    """定位工作区根目录（包含 ``packages/rag/src/evidence_reflective_rag`` 的目录）。

    从本文件位置与当前工作目录两个起点向上搜索；都找不到时回退到本文件的上四级
    （``src/text_react_agent`` -> ``src`` -> ``packages/agent`` -> ``packages`` -> 仓库根）。
    这样无论可编辑安装还是从任意 cwd 启动，都能稳定定位。
    """
    marker = Path("packages") / "rag" / "src" / "evidence_reflective_rag"
    seen: set[Path] = set()
    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in (start, *start.parents):
            if parent in seen:
                continue
            seen.add(parent)
            if (parent / marker).is_dir():
                return parent
    return Path(__file__).resolve().parents[4]


def _default_rag_python() -> Path:
    """RAG 子进程解释器：与 Agent 共用当前 workspace venv 的解释器。"""
    return Path(sys.executable)


def _default_rag_project() -> Path:
    """RAG 子进程项目根目录。"""
    return _find_repo_root() / "packages" / "rag"


def _default_data_dir() -> Path:
    """RAG 数据目录（SQLite + 索引），首跑时由 serve 自动 seed。"""
    return _find_repo_root() / "data" / "rag"


def _validate_rag_mcp(
    enabled: bool,
    python: Path | None,
    project: Path | None,
    data_dir: Path | None,
) -> None:
    """校验 MCP 配置；启用但解释器/项目不可用时立刻失败。

    数据目录若不存在会自动创建（首跑 seed 需要），不再作为致命错误。
    """
    if not enabled:
        return
    missing = [
        name
        for name, value in (
            ("RAG_MCP_PYTHON", python),
            ("RAG_MCP_PROJECT", project),
        )
        if value is None
    ]
    if missing:
        raise ValueError(f"启用 RAG_MCP 时必须配置：{', '.join(missing)}")
    for name, value in (
        ("RAG_MCP_PYTHON", python),
        ("RAG_MCP_PROJECT", project),
    ):
        if value is not None and not value.exists():
            raise ValueError(f"{name} 指向的路径不存在：{value}")
    if data_dir is not None:
        data_dir.mkdir(parents=True, exist_ok=True)


def _workspace() -> Path:
    """获取工作空间路径。
    WORKSPACE 是标准写法；WORK_SPACE 保持支持。
    未显式配置时默认落在工作区根的 ``workspace/``，避免 cwd 漂移。
    返回：
        解析后的绝对路径
    异常：
        ValueError: 当路径为空时抛出
    """
    raw = os.getenv("WORKSPACE") or os.getenv("WORK_SPACE") or str(_find_repo_root() / "workspace")
    if not raw.strip():
        raise ValueError("WORKSPACE 不能为空")
    return Path(raw).expanduser().resolve()


def _suffixes() -> frozenset[str]:
    """获取文件工具（read_file / write_file）允许读写的后缀集合。

    这是 workspace 沙箱内的读写白名单，**不是**知识库导入格式；后者由 RAG 侧的
    ``SUPPORTED_DOC_SUFFIXES`` 单独定义，包含 PDF / DOCX / HTML 等二进制或标记格式。
    默认值来自 ``defaults.DEFAULT_ALLOWED_SUFFIXES``，约定它是导入格式的子集，
    由测试钉住，避免两份白名单各自演变。

    从 ALLOWED_SUFFIXES 环境变量解析，用逗号分隔。
    返回：
        不可变的文件后缀集合（如 {'.txt', '.md', '.py'}）
    异常：
        ValueError: 当没有有效后缀或后缀不以 '.' 开头时抛出
    """
    raw = os.getenv("ALLOWED_SUFFIXES", DEFAULT_ALLOWED_SUFFIXES)
    values = frozenset(item.strip() for item in raw.split(",") if item.strip())

    if not values:
        raise ValueError("ALLOWED_SUFFIXES 必须包含至少一个后缀")
    if any(not item.startswith(".") for item in values):
        raise ValueError("ALLOWED_SUFFIXES 的每个条目必须以 '.' 开头")
    return values


@dataclass(frozen=True, slots=True)
class Config:
    """已验证的运行时设置。
    ``CHAT_URL`` 是唯一必需的设置。这样既保持本地开发简单，
    又能在未配置 LLM 端点时快速失败。
    """

    max_steps: int
    chat_url: str
    llm_model: str
    workspace: Path
    redis_url: str
    session_backend: str  # 会话与预算存储后端：memory（默认，免 Redis）| redis
    session_ttl_seconds: int
    tool_timeout: float
    llm_timeout: float
    context_token_limit: int
    context_keep_recent_messages: int
    max_read_chars: int
    max_write_chars: int
    max_observation_chars: int
    allowed_suffixes: frozenset[str]
    max_concurrent_runs: int
    max_queue_size: int
    emit_thought: bool
    max_task_length: int
    max_session_id_length: int
    sse_keepalive_seconds: float
    event_queue_put_timeout: float
    # ---- MCP 知识库服务（evidence-reflective-rag）----
    rag_mcp_enabled: bool
    rag_mcp_python: Path | None
    rag_mcp_project: Path | None
    rag_mcp_data_dir: Path | None
    rag_mcp_startup_timeout: float
    rag_mcp_tool_timeout: float
    rag_mcp_default_kb: str
    rag_mcp_kb_aliases: str
    rag_mcp_max_concurrency: int

    @classmethod
    def from_env(cls) -> Config:
        """从环境变量创建 Config 实例。

        返回：
            包含所有配置的 Config 对象

        异常：
            ValueError: 必填项缺失、数值非法，或启用 MCP 但路径不存在
        """
        rag_mcp_enabled = _bool_env("RAG_MCP_ENABLED", False)
        # 显式环境变量优先；未配置时按工作区结构自动推导，不写死绝对路径。
        rag_mcp_python = _optional_path("RAG_MCP_PYTHON") or _default_rag_python()
        rag_mcp_project = _optional_path("RAG_MCP_PROJECT") or _default_rag_project()
        rag_mcp_data_dir = _optional_path("RAG_MCP_DATA_DIR") or _default_data_dir()
        _validate_rag_mcp(rag_mcp_enabled, rag_mcp_python, rag_mcp_project, rag_mcp_data_dir)

        session_backend = (os.getenv("SESSION_BACKEND") or "memory").strip().lower()
        if session_backend not in {"memory", "sqlite", "redis"}:
            raise ValueError(
                f"SESSION_BACKEND 只能是 memory / sqlite / redis，收到：{session_backend!r}"
            )

        return cls(
            max_steps=_int_env("MAX_STEPS", 10, positive=True),
            chat_url=_required_url("CHAT_URL"),
            llm_model=(os.getenv("LLM_MODEL") or "deepseek-chat").strip(),
            workspace=_workspace(),
            redis_url=(os.getenv("REDIS_URL") or "redis://localhost:6379/0").strip(),
            session_backend=session_backend,
            session_ttl_seconds=_int_env("SESSION_TTL_SECONDS", 3600, positive=True),
            tool_timeout=_float_env("TOOL_TIMEOUT", 30.0, positive=True),
            llm_timeout=_float_env("LLM_TIMEOUT", 120.0, positive=True),
            context_token_limit=_int_env("CONTEXT_TOKEN_LIMIT", 4000, positive=True),
            context_keep_recent_messages=_int_env("CONTEXT_KEEP_RECENT_MESSAGES", 4, minimum=0),
            max_read_chars=_int_env("MAX_READ_CHARS", 100_000, positive=True),
            max_write_chars=_int_env("MAX_WRITE_CHARS", 100_000, positive=True),
            max_observation_chars=_int_env("MAX_OBSERVATION_CHARS", 2000, positive=True),
            allowed_suffixes=_suffixes(),
            max_concurrent_runs=_int_env("MAX_CONCURRENT_RUNS", 10, positive=True),
            emit_thought=_bool_env("EMIT_THOUGHT", True),
            max_queue_size=_int_env("MAX_QUEUE_SIZE", 100, positive=True),
            max_task_length=_int_env("MAX_TASK_LENGTH", 10_000, positive=True),
            max_session_id_length=_int_env("MAX_SESSION_ID_LENGTH", 128, positive=True),
            sse_keepalive_seconds=_float_env("SSE_KEEPALIVE_SECONDS", 15.0, positive=True),
            event_queue_put_timeout=_float_env("EVENT_QUEUE_PUT_TIMEOUT", 5.0, positive=True),
            rag_mcp_enabled=rag_mcp_enabled,
            rag_mcp_python=rag_mcp_python,
            rag_mcp_project=rag_mcp_project,
            rag_mcp_data_dir=rag_mcp_data_dir,
            rag_mcp_startup_timeout=_float_env("RAG_MCP_STARTUP_TIMEOUT", 15.0, positive=True),
            rag_mcp_tool_timeout=_float_env("RAG_MCP_TOOL_TIMEOUT", 60.0, positive=True),
            rag_mcp_default_kb=(os.getenv("RAG_MCP_DEFAULT_KB") or DEFAULT_KB).strip(),
            rag_mcp_kb_aliases=(os.getenv("RAG_MCP_KB_ALIASES") or DEFAULT_KB_ALIASES).strip(),
            rag_mcp_max_concurrency=_int_env("RAG_MCP_MAX_CONCURRENCY", 2, positive=True),
        )


# 在导入时快速失败，同时保持简单的模块级访问
try:
    config = Config.from_env()
except ValueError as exc:
    # 工具模块在 Agent 配置前也必须可以导入
    if "CHAT_URL" not in str(exc):
        raise
    os.environ["CHAT_URL"] = "http://localhost"
    try:
        config = Config.from_env()
    finally:
        os.environ.pop("CHAT_URL", None)

# 模块级常量，方便直接导入使用
MAX_STEPS = config.max_steps
CHAT_URL = config.chat_url
LLM_MODEL = config.llm_model
WORKSPACE = config.workspace
WORK_SPACE = WORKSPACE  # 向后兼容的别名
REDIS_URL = config.redis_url
SESSION_BACKEND = config.session_backend
SESSION_TTL_SECONDS = config.session_ttl_seconds
TOOL_TIMEOUT = config.tool_timeout
LLM_TIMEOUT = config.llm_timeout
CONTEXT_TOKEN_LIMIT = config.context_token_limit
CONTEXT_KEEP_RECENT_MESSAGES = config.context_keep_recent_messages
MAX_READ_CHARS = config.max_read_chars
MAX_WRITE_CHARS = config.max_write_chars
MAX_OBSERVATION_CHARS = config.max_observation_chars
ALLOWED_SUFFIXES = config.allowed_suffixes
MAX_CONCURRENT_RUNS = config.max_concurrent_runs
EMIT_THOUGHT = config.emit_thought
MAX_QUEUE_SIZE = config.max_queue_size
MAX_TASK_LENGTH = config.max_task_length
MAX_SESSION_ID_LENGTH = config.max_session_id_length
SSE_KEEPALIVE_SECONDS = config.sse_keepalive_seconds
EVENT_QUEUE_PUT_TIMEOUT = config.event_queue_put_timeout
# ---- MCP 知识库服务 ----
RAG_MCP_ENABLED = config.rag_mcp_enabled
RAG_MCP_PYTHON = config.rag_mcp_python
RAG_MCP_PROJECT = config.rag_mcp_project
RAG_MCP_DATA_DIR = config.rag_mcp_data_dir
RAG_MCP_STARTUP_TIMEOUT = config.rag_mcp_startup_timeout
RAG_MCP_TOOL_TIMEOUT = config.rag_mcp_tool_timeout
RAG_MCP_DEFAULT_KB = config.rag_mcp_default_kb
RAG_MCP_KB_ALIASES = config.rag_mcp_kb_aliases
RAG_MCP_MAX_CONCURRENCY = config.rag_mcp_max_concurrency
