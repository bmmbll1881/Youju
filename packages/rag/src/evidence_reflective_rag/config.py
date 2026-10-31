from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#: 本文件位于 <仓库根>/packages/rag/src/evidence_reflective_rag/config.py
_REPO_ROOT = Path(__file__).resolve().parents[4]
#: 配置来源优先级（后者覆盖前者）：仓库根 .env -> 当前工作目录 .env
#: 只写 ".env" 会按 CWD 解析，从 packages/rag 下运行时就读不到仓库根配置。
_ENV_FILES = (str(_REPO_ROOT / ".env"), ".env")


class Settings(BaseSettings):
    """RAG 系统配置。

    配置优先级为：``RAG_*`` 环境变量、``.env`` 文件、代码默认值。
    测试或未来 CLI 集成可通过 :meth:`override` 显式覆盖配置。
    """

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=_ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
    )
    # 服务与存储配置
    data_dir: Path = Path("data")
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)

    # 检索配置
    # 代码默认 = 零依赖的确定性嵌入（离线可跑、毫秒级建库，方便测试与 CI）；
    # 工程实际默认值由仓库根 .env 决定（当前为 Ollama qwen3-embedding:0.6b）。
    # 三种后端：deterministic(384) / ollama(1024 或 2560) / openai-compatible。
    embedding_provider: str = "deterministic"
    embedding_dimensions: int = Field(default=384, ge=1)
    embedding_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_timeout_seconds: float = Field(default=15.0, gt=0)
    # 是否在请求里带 dimensions：OpenAI 原生支持，部分兼容网关会因此报错，默认关闭
    embedding_send_dimensions: bool = False
    # 单次请求最大条数，避免超长文档触发接口上限
    embedding_batch_size: int = Field(default=64, ge=1, le=2048)
    # 向量缓存：同一文本不重复计费（键含后端与模型，切换模型不会命中旧向量）
    enable_embedding_cache: bool = True
    embedding_cache_size: int = Field(default=1024, ge=0)
    # 远端嵌入不可用时的策略：
    # - "deterministic"（默认）：临时用本地字符 n-gram 向量把查询与片段一起重算，系统继续可用；
    # - "error"：直接报错，避免在不知情的情况下用降级质量作答。
    embedding_fallback: str = "deterministic"
    retrieve_top_k: int = Field(default=6, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    # 混合检索：Dense 向量 + BM25 关键词两路召回，用 RRF 融合。
    # 关闭则退回纯 Dense（与改造前行为一致）。
    enable_hybrid_search: bool = True
    # BM25 参数
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    # 证据门控阈值。None = 按嵌入后端自动选择（见 container._resolve_min_score）：
    # 语义向量的余弦普遍在 0.4–0.9，字符 n-gram 只有 0.05–0.5，用同一个绝对值会误判。
    evidence_min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    # Top-1 与其余候选的平均分差下限；None = 按后端自适应（见 container）。
    evidence_min_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    # 重排：在 RRF 融合后按 dense/keyword/coverage/temporal 四路信号再排一次
    enable_rerank: bool = True
    rerank_top_n: int = Field(default=20, ge=1)
    # 跨片段比较（"哪个季度毛利率最高"）：需要在更多候选里找同名属性的多个取值
    enable_comparison: bool = True
    comparison_top_k: int = Field(default=12, ge=2)
    # 区间比较（"第三季度比第二季度增长多少"）：算差值与百分比，派生结论从引用片段重算校验
    enable_delta: bool = True
    # 两跳（"毛利率最高的季度，营业收入是多少"）：第一跳比较定实体，第二跳取该实体另一属性。
    # 关掉后这类问题会退回普通单跳生成（通常答成"最相关的一句"，可能答错实体）。
    enable_multihop: bool = True
    # 向量缓存：同一索引版本只在首次查询时从 SQLite 载入并解析 embedding，
    # 之后复用内存中的 float32 矩阵（这是大语料下检索延迟的主要来源）。
    enable_vector_cache: bool = True
    vector_cache_entries: int = Field(default=2, ge=1, le=8)
    vector_cache_max_chunks: int = Field(default=50_000, ge=0)
    answer_max_sentences: int = Field(default=2, ge=1, le=5)
    answer_min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    answer_score_ratio: float = Field(default=0.55, ge=0.0, le=1.0)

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
