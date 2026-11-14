"""集中式运行时配置：环境变量 -> 已验证的 ``Config``（frozen dataclass）。

解决什么问题
------------
改造前模块导入期用 ``os.environ["CHAT_URL"] = "http://localhost"`` 伪造必需项来绕过自己的
校验（导入副作用、欺骗 doctor），且 ``SESSION_TTL_SECONDS`` / ``LLM_MODEL`` / ``REDIS_URL``
等配置读进来后没有真正被消费，多处又各自 ``os.getenv``，配置与运行时行为漂移。

为什么这样设计
--------------
* **知识点：配置收敛与延迟校验**。所有 env 读取集中在本模块，``Config.from_env()`` 是唯一
  校验入口；``chat_url`` 变成可选（默认空串），只在真正发起 LLM 请求时由 ``call_llm`` 校验，
  这样工具模块在没配 LLM 端点时也能安全导入。
* **知识点：不可变配置快照 + 运行时覆盖**。``Config`` 是 frozen dataclass，模块级 ``config``
  是一次性快照；``runtime_env()`` 允许在调用点读取实时 env 并回退到快照，兼顾测试
  monkeypatch 与配置单一来源。
* 新增项一律带安全默认值，默认部署行为（免鉴权、免 Redis、免 CORS）不变。
"""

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

#: chat_url 未配置时的默认值（可选配置，不代表一个真实端点）。
DEFAULT_CHAT_URL = ""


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
    """从环境变量读取整数配置。"""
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
    """从环境变量读取浮点数配置。"""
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
    """读取可选路径配置，空值返回 None。"""
    raw = (os.getenv(name) or "").strip()
    return Path(raw).expanduser() if raw else None


def _tuple_env(name: str) -> tuple[str, ...]:
    """读取逗号分隔的字符串列表（用于 CORS 白名单）。"""
    raw = (os.getenv(name) or "").strip()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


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
    """
    raw = os.getenv("WORKSPACE") or os.getenv("WORK_SPACE") or str(_find_repo_root() / "workspace")
    if not raw.strip():
        raise ValueError("WORKSPACE 不能为空")
    return Path(raw).expanduser().resolve()


def _suffixes() -> frozenset[str]:
    """获取文件工具（read_file / write_file）允许读写的后缀集合。

    这是 workspace 沙箱内的读写白名单，**不是**知识库导入格式；后者由 RAG 侧的
    ``SUPPORTED_DOC_SUFFIXES`` 单独定义。默认值来自 ``defaults.DEFAULT_ALLOWED_SUFFIXES``，
    约定它是导入格式的子集，由测试钉住，避免两份白名单各自演变。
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

    ``chat_url`` 是可选的：显式调用 ``Config.from_env()`` 时仍按历史契约强制校验
    （doctor / CLI / 测试依赖），但模块级快照用 ``from_env(require_chat_url=False)``
    构建，保证工具模块在无 LLM 端点时也能导入；真正的缺失检查推迟到 ``call_llm``。
    """

    #: 部署环境；production 会启用生产护栏（配置校验、禁用演示数据自动灌入）。
    environment: str
    max_steps: int
    chat_url: str
    llm_model: str
    workspace: Path
    redis_url: str
    session_backend: str  # 会话与预算存储后端：memory（默认，免 Redis）| sqlite | redis
    session_ttl_seconds: int
    session_sqlite_path: str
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
    # ---- 安全 / 可观测性 / 资源治理（均有安全默认值）----
    auth_api_key: str | None
    rate_limit_enabled: bool
    rate_limit_per_minute: int
    max_body_bytes: int
    cors_allow_origins: tuple[str, ...]
    log_level: str
    llm_max_retries: int
    session_max_keys: int
    file_cache_ttl_seconds: float
    # ---- 评测模块（evaluation.py）----
    eval_fail_under: float
    eval_max_cases: int
    eval_report_dir: str
    eval_sample_timeout_seconds: float
    eval_regression_tolerance: float
    # ---- 长期记忆（memory.py）----
    memory_enabled: bool
    memory_backend: str  # memory（默认，进程内）| sqlite（跨重启保留）
    memory_sqlite_path: str
    memory_ttl_seconds: int
    memory_max_entries: int
    memory_recall_top_k: int
    memory_min_score: float
    memory_context_max_chars: int

    @classmethod
    def from_env(cls, *, require_chat_url: bool = True) -> Config:
        """从环境变量创建 Config 实例。

        Args:
            require_chat_url: 为 True（默认）时 ``CHAT_URL`` 缺失立即抛 ValueError，
                保持 doctor / CLI / 既有测试的严格契约；模块级快照传 False。

        Returns:
            包含所有配置的 Config 对象

        Raises:
            ValueError: 必填项缺失、数值非法，或启用 MCP 但路径不存在
        """
        rag_mcp_enabled = _bool_env("RAG_MCP_ENABLED", False)
        rag_mcp_python = _optional_path("RAG_MCP_PYTHON") or _default_rag_python()
        rag_mcp_project = _optional_path("RAG_MCP_PROJECT") or _default_rag_project()
        rag_mcp_data_dir = _optional_path("RAG_MCP_DATA_DIR") or _default_data_dir()
        _validate_rag_mcp(rag_mcp_enabled, rag_mcp_python, rag_mcp_project, rag_mcp_data_dir)

        session_backend = (os.getenv("SESSION_BACKEND") or "memory").strip().lower()
        if session_backend not in {"memory", "sqlite", "redis"}:
            raise ValueError(
                f"SESSION_BACKEND 只能是 memory / sqlite / redis，收到：{session_backend!r}"
            )

        memory_backend = (os.getenv("MEMORY_BACKEND") or "memory").strip().lower()
        if memory_backend not in {"memory", "sqlite"}:
            raise ValueError(f"MEMORY_BACKEND 只能是 memory / sqlite，收到：{memory_backend!r}")

        environment = (os.getenv("ENVIRONMENT") or "dev").strip().lower()
        if environment not in {"dev", "staging", "production"}:
            raise ValueError(
                f"ENVIRONMENT 只能是 dev / staging / production，收到：{environment!r}"
            )

        # 知识点：延迟校验。chat_url 为空是合法状态，由 call_llm 在发起请求时抛
        # ConfigurationError；这样工具模块导入不再需要伪造环境变量。
        chat_url = (
            _required_url("CHAT_URL")
            if require_chat_url
            else ((os.getenv("CHAT_URL") or DEFAULT_CHAT_URL).strip())
        )

        return cls(
            environment=environment,
            max_steps=_int_env("MAX_STEPS", 10, positive=True),
            chat_url=chat_url,
            llm_model=(os.getenv("LLM_MODEL") or "deepseek-chat").strip(),
            workspace=_workspace(),
            redis_url=(os.getenv("REDIS_URL") or "redis://localhost:6379/0").strip(),
            session_backend=session_backend,
            session_ttl_seconds=_int_env("SESSION_TTL_SECONDS", 3600, positive=True),
            session_sqlite_path=(os.getenv("SESSION_SQLITE_PATH") or "").strip(),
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
            auth_api_key=(os.getenv("AUTH_API_KEY") or "").strip() or None,
            rate_limit_enabled=_bool_env("RATE_LIMIT_ENABLED", False),
            rate_limit_per_minute=_int_env("RATE_LIMIT_PER_MINUTE", 60, positive=True),
            max_body_bytes=_int_env("MAX_BODY_BYTES", 1_048_576, positive=True),
            cors_allow_origins=_tuple_env("CORS_ALLOW_ORIGINS"),
            log_level=(os.getenv("LOG_LEVEL") or "INFO").strip().upper(),
            llm_max_retries=_int_env("LLM_MAX_RETRIES", 2, minimum=0),
            session_max_keys=_int_env("SESSION_MAX_KEYS", 10_000, positive=True),
            file_cache_ttl_seconds=_float_env("FILE_CACHE_TTL_SECONDS", 5.0, positive=True),
            # 评测：门槛与产出目录都可配；上限防止一次误把整个目录当套件跑。
            eval_fail_under=_float_env("EVAL_FAIL_UNDER", 0.8),
            eval_max_cases=_int_env("EVAL_MAX_CASES", 500, positive=True),
            eval_report_dir=(os.getenv("EVAL_REPORT_DIR") or "evaluation/results").strip(),
            eval_sample_timeout_seconds=_float_env(
                "EVAL_SAMPLE_TIMEOUT_SECONDS", 120.0, positive=True
            ),
            eval_regression_tolerance=_float_env("EVAL_REGRESSION_TOLERANCE", 0.0),
            # 长期记忆：默认关闭（不改变既有行为），开启后默认进程内后端、零外部依赖。
            memory_enabled=_bool_env("MEMORY_ENABLED", False),
            memory_backend=memory_backend,
            memory_sqlite_path=(os.getenv("MEMORY_SQLITE_PATH") or "").strip(),
            memory_ttl_seconds=_int_env("MEMORY_TTL_SECONDS", 604_800, positive=True),
            memory_max_entries=_int_env("MEMORY_MAX_ENTRIES", 2_000, positive=True),
            memory_recall_top_k=_int_env("MEMORY_RECALL_TOP_K", 5, positive=True),
            memory_min_score=_float_env("MEMORY_MIN_SCORE", 0.05),
            memory_context_max_chars=_int_env("MEMORY_CONTEXT_MAX_CHARS", 1_200, positive=True),
        )


# 模块级快照：不再伪造 CHAT_URL，工具模块可在缺少 LLM 端点时安全导入。
config = Config.from_env(require_chat_url=False)


def runtime_env(name: str, default: str) -> str:
    """读取实时环境变量并回退到配置快照。

    知识点：配置收敛。所有模块不再各自 ``os.getenv``，统一走这里；保留实时读取
    是为了让 CLI / 测试能在进程启动后用 monkeypatch 覆盖，而默认值来自 ``config``。
    """
    return (os.getenv(name) or default).strip()


# 模块级常量，方便直接导入使用
ENVIRONMENT = config.environment
MAX_STEPS = config.max_steps
CHAT_URL = config.chat_url
LLM_MODEL = config.llm_model
WORKSPACE = config.workspace
WORK_SPACE = WORKSPACE  # 向后兼容的别名
REDIS_URL = config.redis_url
SESSION_BACKEND = config.session_backend
SESSION_TTL_SECONDS = config.session_ttl_seconds
SESSION_SQLITE_PATH = config.session_sqlite_path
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
# ---- 安全 / 可观测性 / 资源治理 ----
AUTH_API_KEY = config.auth_api_key
RATE_LIMIT_ENABLED = config.rate_limit_enabled
RATE_LIMIT_PER_MINUTE = config.rate_limit_per_minute
MAX_BODY_BYTES = config.max_body_bytes
CORS_ALLOW_ORIGINS = config.cors_allow_origins
LOG_LEVEL = config.log_level
LLM_MAX_RETRIES = config.llm_max_retries
SESSION_MAX_KEYS = config.session_max_keys
FILE_CACHE_TTL_SECONDS = config.file_cache_ttl_seconds
# ---- 评测 ----
EVAL_FAIL_UNDER = config.eval_fail_under
EVAL_MAX_CASES = config.eval_max_cases
EVAL_REPORT_DIR = config.eval_report_dir
EVAL_SAMPLE_TIMEOUT_SECONDS = config.eval_sample_timeout_seconds
EVAL_REGRESSION_TOLERANCE = config.eval_regression_tolerance
# ---- 长期记忆 ----
MEMORY_ENABLED = config.memory_enabled
MEMORY_BACKEND = config.memory_backend
MEMORY_SQLITE_PATH = config.memory_sqlite_path
MEMORY_TTL_SECONDS = config.memory_ttl_seconds
MEMORY_MAX_ENTRIES = config.memory_max_entries
MEMORY_RECALL_TOP_K = config.memory_recall_top_k
MEMORY_MIN_SCORE = config.memory_min_score
MEMORY_CONTEXT_MAX_CHARS = config.memory_context_max_chars
