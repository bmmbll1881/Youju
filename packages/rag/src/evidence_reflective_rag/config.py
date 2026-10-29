from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """RAG 系统配置。

    配置优先级为：``RAG_*`` 环境变量、``.env`` 文件、代码默认值。
    测试或未来 CLI 集成可通过 :meth:`override` 显式覆盖配置。
    """

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    # 服务与存储配置
    data_dir: Path = Path("data")
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)

    # 检索配置
    embedding_provider: str = "openai-compatible"
    embedding_dimensions: int = Field(default=384, ge=1)
    embedding_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_timeout_seconds: float = Field(default=15.0, gt=0)
    retrieve_top_k: int = Field(default=6, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    # 混合检索：Dense 向量 + BM25 关键词两路召回，用 RRF 融合。
    # 关闭则退回纯 Dense（与改造前行为一致）。
    enable_hybrid_search: bool = True
    # BM25 参数
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    evidence_min_score: float = Field(default=0.20, ge=0.0, le=1.0)

    # Reflection LLM 配置，API Key 通过 .env 或 RAG_LLM_API_KEY 注入
    llm_model: str = "deepseek-v4-flash"
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.deepseek.com"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    reflection_max_queries: int = Field(default=3, ge=1, le=10)

    # 受控反思预算。轮数之间的关联约束在模型校验器中处理。
    max_retrieval_rounds: int = 2
    max_reflection_rounds: int = 1

    # 功能开关
    enable_reflection: bool = True
    enable_memory: bool = False

    # MCP 工具配置：知识库别名与默认知识库，供 Agent 侧免传 UUID 使用
    kb_aliases: str = ""
    default_kb: str | None = None

    # chunk配置
    target_chars: int = 800
    overlap_chars: int = 100

    @model_validator(mode="after")
    def validate_budget(self) -> "Settings":
        """校验施工指南规定的检索与反思预算。"""
        if self.max_retrieval_rounds not in (1, 2):
            raise ValueError("max_retrieval_rounds must be 1 or 2")
        if self.max_reflection_rounds > self.max_retrieval_rounds - 1:
            raise ValueError("max_reflection_rounds must be <= max_retrieval_rounds - 1")
        return self

    def to_dict(self) -> dict:
        """导出适用于日志和调试的 JSON 兼容配置快照。"""
        return self.model_dump(mode="json")

    def override(self, **kwargs) -> "Settings":
        """返回应用显式覆盖值后、重新完成校验的配置实例。"""
        return Settings(**(self.model_dump() | kwargs))
