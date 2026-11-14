"""RAG 系统配置：安全默认值、枚举校验与密钥脱敏。

解决问题
--------
历史 ``to_dict()`` 用 ``model_dump(mode="json")`` 把 ``embedding_api_key`` /
``llm_api_key`` 明文导出（注释却写「适用于日志」），是直接的密钥泄露面；provider /
fallback / llm_model 是裸 ``str``，填错要到运行期才炸；上传、缓存、鉴权、日志等
关键开关散落在代码字面量里，无法从环境统一治理。

设计要点（面试知识点）
----------------------
- **SecretStr**：pydantic 的 ``SecretStr`` 自动保护 ``repr`` / ``model_dump``，
  取值必须显式 ``get_secret_value()``，把「不小心打印密钥」变成编译期/类型层约束。
- **Literal 枚举校验**：provider / fallback / llm_model 用 ``Literal``，非法值在
  ``Settings()`` 构造时快速失败（知识点：fail-fast、配置即校验）。
- **序列化脱敏**：``to_dict()`` 是唯一面向日志的快照，密钥字段一律输出
  ``***REDACTED***``（仅当非空），并有测试钉住不回退。
- **配置外置**：阈值/权重集中到 ``thresholds.py`` 常量，作为 Settings 默认值，
  允许 ``RAG_*`` 环境变量覆盖（12-factor）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_serializer, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .thresholds import (
    ANSWER_SELECTOR_WEIGHTS,
    EVIDENCE_MIN_MARGIN_BY_BACKEND,
    EVIDENCE_MIN_SCORE_BY_BACKEND,
    RERANK_WEIGHTS,
    VERIFIER_COVERAGE_THRESHOLD,
)

#: 本文件位于 <仓库根>/packages/rag/src/evidence_reflective_rag/config.py
_REPO_ROOT = Path(__file__).resolve().parents[4]
#: 配置来源优先级（后者覆盖前者）：仓库根 .env -> 当前工作目录 .env
_ENV_FILES = (str(_REPO_ROOT / ".env"), ".env")

EmbeddingProvider = Literal["deterministic", "ollama", "openai-compatible"]
EmbeddingFallback = Literal["deterministic", "error"]
#: 面向日志/API 时必须脱敏的字段集合。
_SECRET_FIELDS = ("embedding_api_key", "auth_api_key")


def _secret_value(value: Any) -> str | None:
    """把 SecretStr / str / None 统一还原为明文字符串（仅内部使用）。"""
    if value is None:
        return None
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    return str(value)


class Settings(BaseSettings):
    """RAG 系统配置。

    配置优先级：``RAG_*`` 环境变量 > ``.env`` 文件 > 代码默认值。
    两个 API Key 用 ``SecretStr`` 包装，取明文需 ``get_secret_value()``。
    """

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=_ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 服务与存储配置
    #: 部署环境：production 会启用生产护栏（启动前校验配置、禁用演示数据自动灌入）。
    environment: Literal["dev", "staging", "production"] = "dev"
    data_dir: Path = Path("data")
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)

    # 检索配置
    # 代码默认 = 零依赖的确定性嵌入（离线可跑、毫秒级建库，方便测试与 CI）。
    embedding_provider: EmbeddingProvider = "deterministic"
    embedding_dimensions: int = Field(default=384, ge=1)
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_timeout_seconds: float = Field(default=15.0, gt=0)
    embedding_send_dimensions: bool = False
    embedding_batch_size: int = Field(default=64, ge=1, le=2048)
    enable_embedding_cache: bool = True
    embedding_cache_size: int = Field(default=1024, ge=0)
    embedding_fallback: EmbeddingFallback = "deterministic"
    retrieve_top_k: int = Field(default=6, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    enable_hybrid_search: bool = True
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    evidence_min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_min_margin: float | None = Field(default=None, ge=0.0, le=1.0)

    # ---- 集中到 Settings 的阈值/权重（默认值来自 thresholds.py，行为与改造前一致）----
    evidence_min_score_by_backend: dict[str, float] = Field(
        default_factory=lambda: dict(EVIDENCE_MIN_SCORE_BY_BACKEND)
    )
    evidence_min_margin_by_backend: dict[str, float] = Field(
        default_factory=lambda: dict(EVIDENCE_MIN_MARGIN_BY_BACKEND)
    )
    rerank_weights: tuple[float, float, float, float] = RERANK_WEIGHTS
    answer_selector_weights: tuple[float, float, float, float] = ANSWER_SELECTOR_WEIGHTS
    verifier_coverage_threshold: float = Field(default=VERIFIER_COVERAGE_THRESHOLD, ge=0.0, le=1.0)

    enable_rerank: bool = True
    rerank_top_n: int = Field(default=20, ge=1)
    enable_comparison: bool = True
    comparison_top_k: int = Field(default=12, ge=2)
    enable_delta: bool = True
    enable_multihop: bool = True
    enable_vector_cache: bool = True
    vector_cache_entries: int = Field(default=2, ge=1, le=8)
    vector_cache_max_chunks: int = Field(default=50_000, ge=0)
    answer_max_sentences: int = Field(default=2, ge=1, le=5)
    answer_min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    answer_score_ratio: float = Field(default=0.55, ge=0.0, le=1.0)

    # ---- 查询结果缓存（默认关闭，避免索引切换后的一致性风险）----
    enable_query_cache: bool = False
    query_cache_size: int = Field(default=256, ge=0)
    query_cache_ttl_seconds: float = Field(default=30.0, gt=0)

    # 反思只做确定性策略；这里只控制「一轮反思最多扩几个查询」
    reflection_max_queries: int = Field(default=3, ge=1, le=10)
    max_retrieval_rounds: int = 2
    max_reflection_rounds: int = 1
    enable_reflection: bool = True

    # MCP 工具配置
    kb_aliases: str = ""
    default_kb: str | None = None

    # chunk 配置
    target_chars: int = 800
    overlap_chars: int = 100

    # ---- 高级检索：父子分块 / 向量索引 / 查询重写 ----
    #: flat：一段文本一个块（既有行为）；parent_child：父块给上下文、子块给检索
    chunk_strategy: Literal["flat", "parent_child"] = "flat"
    parent_chunk_chars: int = Field(default=2400, ge=1)
    child_chunk_chars: int = Field(default=400, ge=1)
    child_chunk_overlap: int = Field(default=60, ge=0)
    #: 检索单元：child（主流 small-to-big）/ parent（父块召回，子块作上下文）
    retrieval_unit: Literal["child", "parent"] = "child"
    #: 命中子块时是否回填父块全文（答案补上下文用；不影响 text 字段与引用编号）
    enable_parent_context: bool = True
    #: 向量索引后端：exact（精确基线，默认）/ ivf（倒排桶 ANN）/ auto（有索引文件就用它）
    retrieval_engine: Literal["exact", "ivf", "auto"] = "exact"
    ivf_nlist: int = Field(default=32, ge=1)
    ivf_nprobe: int = Field(default=4, ge=1)
    #: 查询重写（确定性规则）纳入多路召回；默认关，开启后召回更全但更慢
    enable_query_rewrite: bool = False
    query_rewrite_max_variants: int = Field(default=3, ge=0, le=8)
    enable_multi_query_fusion: bool = True

    # ---- 安全 / 可观测性 / 资源上限（安全默认值）----
    max_upload_bytes: int = Field(default=20_971_520, ge=1)  # 20 MiB
    max_pdf_pages: int = Field(default=500, ge=1)
    max_query_chars: int = Field(default=2000, ge=1)
    log_level: str = "INFO"
    #: 空 = 不鉴权；非空时对写/读端点做常量时间比较的 API Key 校验。
    auth_api_key: str | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_budget(self) -> Settings:
        """校验施工指南规定的检索与反思预算。"""
        if self.max_retrieval_rounds not in (1, 2):
            raise ValueError("max_retrieval_rounds must be 1 or 2")
        if self.max_reflection_rounds > self.max_retrieval_rounds - 1:
            raise ValueError("max_reflection_rounds must be <= max_retrieval_rounds - 1")
        # 知识点：跨字段一致性放在模型层校验（fail-fast），而不是等到建索引时才发现
        # 「父块比子块还小」这类配置矛盾。
        if self.parent_chunk_chars <= self.child_chunk_chars:
            raise ValueError("parent_chunk_chars must be greater than child_chunk_chars")
        if self.ivf_nprobe > self.ivf_nlist:
            raise ValueError("ivf_nprobe must be <= ivf_nlist")
        return self

    @field_serializer("auth_api_key", when_used="always")
    def _redact_auth_api_key(self, value: str | None) -> str | None:
        """任何 model_dump 路径都不允许明文输出鉴权密钥。"""
        return "***REDACTED***" if value else None

    def to_dict(self) -> dict[str, Any]:
        """导出适用于日志和调试的 **脱敏** JSON 兼容配置快照。

        知识点：密钥字段一律 ``***REDACTED***``（非空时）或 ``None``，
        绝不回吐明文；SecretStr 本身在 model_dump 里已掩码，这里再统一覆盖，
        连普通 str 的 ``auth_api_key`` 也一并钉死。
        """
        data = self.model_dump(mode="json")
        for field in _SECRET_FIELDS:
            data[field] = "***REDACTED***" if _secret_value(getattr(self, field, None)) else None
        return data

    def override(self, **kwargs: Any) -> Settings:
        """返回应用显式覆盖值后、重新完成校验的配置实例。

        不用 ``model_dump()`` 组装：SecretStr 在 dump 时会被掩码，回灌会丢明文。
        直接取各字段的**运行时值**（含 SecretStr 对象），交给 pydantic 重新校验。
        """
        data = {name: getattr(self, name) for name in type(self).model_fields}
        data.update(kwargs)
        return Settings(**data)

    def secret(self, field: str) -> str | None:
        """读取密钥字段的明文（供容器/客户端构造使用，避免各处手写 unwrap）。"""
        return _secret_value(getattr(self, field, None))
