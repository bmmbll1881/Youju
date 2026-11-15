"""可观测性：结构化日志 + OpenTelemetry 链路 + Prometheus 指标。

企业级要求：指标可被标准采集器抓取、trace 能跨服务串联、日志是单行 JSON 且可脱敏。
三者都在这里装配，业务代码只拿 ``get_tracer()`` 与 ``log``。
"""

from __future__ import annotations

import logging
from typing import Any

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from youju.config import Settings

REQUESTS = Counter(
    "youju_requests_total",
    "HTTP 请求总数",
    labelnames=("route", "status"),
)
QUERY_LATENCY = Histogram(
    "youju_query_latency_seconds",
    "问答端到端延迟",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
RETRIEVAL_HITS = Histogram(
    "youju_retrieval_candidates",
    "每次检索的候选条数",
    buckets=(0, 1, 3, 5, 10, 20, 50),
)
RETRIEVAL_CHANNELS = Counter(
    "youju_retrieval_channel_hits_total",
    "各召回通道命中的证据条数",
    labelnames=("channel",),
)
QUERY_REWRITES = Histogram(
    "youju_query_variants",
    "每次问答实际使用的查询条数（含原问句）",
    buckets=(1, 2, 3, 4, 5),
)
RERANK_SCORE = Histogram(
    "youju_rerank_top_score",
    "精排后最高相关度（sigmoid 归一）",
    buckets=(0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99),
)
VERIFICATION_FAILURES = Counter(
    "youju_verification_failures_total",
    "引用/数值校验失败次数",
    labelnames=("stage",),
)
ABSTENTIONS = Counter(
    "youju_abstentions_total",
    "拒答次数",
    labelnames=("failure_type",),
)

log: Any = structlog.get_logger("youju")


def configure(settings: Settings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(message)s",
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    resource = Resource.create({"service.name": settings.service_name})
    provider = TracerProvider(resource=resource)
    if settings.otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otlp_endpoint))
        )
    trace.set_tracer_provider(provider)


def instrument_app(app: Any) -> None:
    """在 app 创建后调用（避免导入期副作用）。"""
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
    except ImportError:  # pragma: no cover - 可选依赖
        pass


def get_tracer() -> Any:
    return trace.get_tracer("youju")


def prometheus_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
