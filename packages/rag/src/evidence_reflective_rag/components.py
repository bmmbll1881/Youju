"""Dependency bundle for the explicit RAG graph, 统一管理运行组件。"""

from dataclasses import dataclass


@dataclass
class RagComponents:
    """RAG Graph 运行所需的基础服务和策略组件。"""

    repository: object
    retriever: object
    evidence_builder: object
    gate: object
    generator: object
    verifier: object
    failure_attributor: object
    reflection_planner: object
    reflection_executor: object
    settings: object
    #: 可选：RRF 融合后的多信号重排；None 表示不重排
    reranker: object | None = None
    #: 按「实际使用的嵌入后端」解析门控（阈值随向量空间切换）；None 表示始终用 gate
    gate_resolver: object | None = None
