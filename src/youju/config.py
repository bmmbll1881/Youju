"""集中式配置：12-factor、类型化、生产 fail-fast。

与旧版的差别：不再有 ``RAG_*`` / ``SESSION_*`` / ``AGENT_MODE`` 这类残留开关；
模型后端、存储、检索阈值全部从这里注入，适配器只认端口不认环境变量。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="YOUJU_",
        env_file=(".env",),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: Literal["dev", "staging", "production"] = "dev"
    log_level: str = "INFO"
    http_host: str = "0.0.0.0"
    http_port: int = 8000

    # 通用名与项目前缀都接受，方便云平台注入 DATABASE_URL / REDIS_URL
    database_url: str = Field(
        default="postgresql+asyncpg://youju:youju@localhost:5432/youju",
        validation_alias=AliasChoices("DATABASE_URL", "YOUJU_DATABASE_URL"),
    )
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        validation_alias=AliasChoices("REDIS_URL", "YOUJU_REDIS_URL"),
    )
    db_pool_min: int = 2
    db_pool_max: int = 10

    cache_ttl_seconds: int = 120
    rate_limit_per_minute: int = 120

    # Ollama 只是其中一个可替换实现；生产用 openai-compatible 指向推理网关
    model_backend: Literal["ollama", "openai-compatible"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str | None = None
    openai_api_key: SecretStr | None = None
    embedding_model: str = "qwen3-embedding:0.6b"
    chat_model: str = "qwen3:8b"
    # 0 = 运行时自动探测：以嵌入服务实际返回的维度为准，Store 按「模型+维度」分表。
    # 只有需要向支持 dimensions 参数的网关显式指定时才填具体值。
    embedding_dimensions: int = 0
    # 单次 /embeddings 请求的文本条数。多数网关有上限（百炼 text-embedding-v4 为 10），
    # 超限直接 400；调大只影响吞吐，不影响结果。
    embedding_batch_size: int = 10
    model_timeout_seconds: float = 120.0
    rerank_backend: Literal["tei", "dashscope", "openai-compatible"] = "tei"
    rerank_url: str | None = None
    rerank_model: str | None = None
    rerank_api_key: SecretStr | None = None
    parser_url: str | None = None

    chunk_overlap_chars: int = 80
    # 父子检索：子块负责被匹配，父块负责被引用。parent_target_chars=0 退回单级块。
    parent_target_chars: int = 1600
    child_target_chars: int = 400
    retrieve_top_k: int = 8
    retrieve_candidates: int = 40
    # 0 = 按候选数自动推导（candidates*5，至少 100）。跨租户共享 HNSW 图时后过滤会丢候选，
    # 这个值决定扫描广度；调大更准更慢。
    hnsw_ef_search: int = 0
    rrf_k: int = 60
    rrf_weight_dense: float = 1.0
    rrf_weight_lexical: float = 1.0
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    # 可选精排：先取融合后的前 N 条送 reranker，再截到 top_k
    rerank_candidates: int = 30
    # 查询改写默认关闭：多一次模型调用、多一份延迟，是否开启应由评测数据决定（--rewrite）
    query_rewrite: bool = False
    query_rewrite_max_queries: int = 3
    evidence_min_score: float = 0.20
    evidence_lexical_min_overlap: float = 0.60
    evidence_min_margin: float = 0.10
    verifier_coverage_threshold: float = 0.50
    derived_tolerance: float = 0.02

    bootstrap_api_key: SecretStr | None = None
    cors_allow_origins: str = ""
    max_upload_bytes: int = 20_971_520

    otlp_endpoint: str | None = None
    service_name: str = "youju"

    @property
    def cors_origins(self) -> tuple[str, ...]:
        return tuple(item.strip() for item in self.cors_allow_origins.split(",") if item.strip())

    @property
    def rerank_enabled(self) -> bool:
        if self.rerank_backend == "tei":
            return bool(self.rerank_url)
        if self.rerank_backend == "dashscope":
            return bool(self.rerank_model)
        return bool(self.rerank_url and self.rerank_model)

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def production_problems(settings: Settings) -> list[str]:
    """生产环境启动前一次性列全问题；本地 dev 只作提示，不阻断开发。"""
    problems: list[str] = []
    if settings.bootstrap_api_key is None or not settings.bootstrap_api_key.get_secret_value():
        problems.append("YOUJU_BOOTSTRAP_API_KEY 未配置：生产环境必须存在初始租户凭据")
    if "*" in settings.cors_origins:
        problems.append("YOUJU_CORS_ALLOW_ORIGINS 不允许通配 *")
    if settings.model_backend == "ollama":
        problems.append(
            "YOUJU_MODEL_BACKEND=ollama 仅用于本地调试：生产请切 openai-compatible "
            "并指向受管推理网关（vLLM / TEI / 企业网关）"
        )
    if "localhost" in settings.database_url or "127.0.0.1" in settings.database_url:
        problems.append("DATABASE_URL 指向本机：生产必须连接受管 PostgreSQL")
    return problems
