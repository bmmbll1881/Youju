from .components import RagComponents
from .config import Settings
from .db import Database
from .evidence import EvidenceGate, EvidenceSetBuilder
from .failure_attribution import FailureAttributor
from .graph import RagGraphService
from .ingestion import IngestionService, ObjectStore
from .models import ExtractiveAnswerClient
from .reflection import LLMReflectionExecutor, ReflectionExecutor, ReflectionPlanner
from .repositories import Repository
from .rerank import Reranker
from .retrieval import DenseRetriever
from .verifier import VerificationService


class Container:  # 方便集中导入
    def __init__(self, settings=None):
        # 1. 配置（如果没传就用默认）
        self.settings = settings or Settings()

        # 2. 数据库层
        self.db = Database(self.settings.data_dir)

        # 3. Repository 层（依赖 db）
        self.repository = Repository(self.db)

        # 4. 对象存储层（依赖 data_dir）
        self.object_store = ObjectStore(self.settings.data_dir)

        # 5. 业务服务层（依赖 object_store + repository）
        self.ingestion = IngestionService(self.object_store, self.repository, self.settings)

        # 6. 检索与问答服务层
        self.retriever = DenseRetriever(self.repository, self.settings)
        self.reranker = Reranker(top_n=self.settings.rerank_top_n)
        self.evidence_builder = EvidenceSetBuilder()
        self.evidence_gate = EvidenceGate(min_score=self.settings.evidence_min_score)
        self.answer_generator = ExtractiveAnswerClient(
            max_sentences=self.settings.answer_max_sentences,
            min_score=self.settings.answer_min_score,
            score_ratio=self.settings.answer_score_ratio,
        )
        self.verifier = VerificationService()
        self.failure_attributor = FailureAttributor()
        self.reflection_planner = ReflectionPlanner()
        if self.settings.llm_api_key:
            from langchain_openai import ChatOpenAI

            reflection_model = ChatOpenAI(
                model=self.settings.llm_model,
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout_seconds,
                temperature=0,
            )
            self.reflection_executor = LLMReflectionExecutor(
                reflection_model,
                max_queries_per_reflection=self.settings.reflection_max_queries,
            )
        else:
            self.reflection_executor = ReflectionExecutor(
                max_queries_per_reflection=self.settings.reflection_max_queries,
            )
        self.components = RagComponents(
            repository=self.repository,
            retriever=self.retriever,
            evidence_builder=self.evidence_builder,
            gate=self.evidence_gate,
            generator=self.answer_generator,
            verifier=self.verifier,
            failure_attributor=self.failure_attributor,
            reflection_planner=self.reflection_planner,
            reflection_executor=self.reflection_executor,
            settings=self.settings,
            reranker=self.reranker if self.settings.enable_rerank else None,
        )
        self.agent = RagGraphService(self.components)

    def initialize(self):
        """初始化所有组件（建表、创建目录等）"""
        self.db.initialize()
        self.object_store.initialize()
