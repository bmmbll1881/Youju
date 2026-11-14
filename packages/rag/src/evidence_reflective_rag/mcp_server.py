"""本地 MCP server：把 RAG 能力暴露为模型可调用工具（stdio 传输）。

使用 stdio 传输；stdout 只留给 MCP 协议消息，诊断信息由 MCP SDK/logger 写 stderr。
两层工具：

* ``rag_query`` / ``rag_retrieve`` / ``rag_run_detail``：低级工具，使用知识库 id。
* ``knowledge_search`` / ``rag_health``：面向 Agent，接受名称/别名，返回稳定 JSON。

安全加固（面试知识点）：``rag_retrieve`` 的 ``top_k`` 加硬上限防资源放大；
``rag_health`` 不再回吐 ``data_dir`` 绝对路径（信息泄露），改为磁盘健康布尔量。
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from .config import Settings
from .container import Container
from .schemas import Route, Run, TraceEvent

mcp = FastMCP("evidence-reflective-rag")

_CITATION_PATTERN = re.compile(r"\[S(\d+)\]")
_KB_ID_PREFIX = "kb_"
#: 单次检索的 top_k 硬上限，防止 LLM 传入超大值放大候选与上下文（资源防护）。
MAX_RETRIEVE_TOP_K = 50

#: route -> Agent 侧稳定状态。Agent 只允许对 success 保留引用后作答。
_STATUS_BY_ROUTE: dict[Route, str] = {
    Route.SUCCESS: "success",
    Route.CLARIFY: "clarify",
    Route.ABSTAIN: "abstain",
    Route.VERIFICATION_FAILED: "verification_failed",
}

#: 非 success 状态给 Agent 的固定说明，避免模型自行解读。
_STATUS_MESSAGES: dict[str, str | None] = {
    "success": None,
    "clarify": "问题存在歧义，需要澄清后才能检索",
    "abstain": "当前知识库没有足够证据支持该问题",
    "verification_failed": "已生成草稿答案但未通过引用校验，不能作为结论",
}

_container: Container | None = None
_container_lock = threading.Lock()


def get_container() -> Container:
    """Build the process-local container exactly once and initialize its schema."""
    global _container
    if _container is None:
        with _container_lock:
            if _container is None:
                instance = Container(Settings())
                instance.initialize()
                _container = instance
    return _container


def set_container(container: Container | None) -> None:
    """Override the process-local container (tests and embedding hosts)."""
    global _container
    _container = container


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


# ---------------------------------------------------------------- 知识库解析


def _parse_aliases(settings: Settings) -> dict[str, str]:
    """Parse ``RAG_KB_ALIASES`` ("alias=name,alias2=name2") into a mapping."""
    aliases: dict[str, str] = {}
    for entry in (settings.kb_aliases or "").split(","):
        item = entry.strip()
        if not item:
            continue
        alias, separator, target = item.partition("=")
        alias, target = alias.strip(), target.strip()
        if not separator or not alias or not target:
            raise ValueError(f"invalid RAG_KB_ALIASES entry: {item!r}")
        aliases[alias] = target
    return aliases


def _available_suffix(container: Container) -> str:
    """Describe the knowledge bases that do exist, for error messages."""
    items = [
        f"{kb.name}(id={kb.id}, ready={'yes' if kb.active_index_version_id else 'no'})"
        for kb in container.repository.list_knowledge_bases()
    ]
    if not items:
        return "; no knowledge base has been created yet"
    return "; available: " + ", ".join(items)


def _resolve_knowledge_base(reference: str | None) -> tuple[str, str]:
    """Resolve an alias / name / id to ``(knowledge_base_id, label)``.

    Priority: explicit id -> exact name -> configured alias -> default kb.
    """
    container = get_container()
    repository = container.repository
    raw = (reference or "").strip() or (container.settings.default_kb or "").strip()
    if not raw:
        raise ValueError(
            "knowledge_base is required; pass a name, an alias, or a kb id"
            + _available_suffix(container)
        )

    knowledge_base = None
    if raw.startswith(_KB_ID_PREFIX):
        knowledge_base = repository.get_knowledge_base(raw)
    if knowledge_base is None:
        knowledge_base = repository.find_knowledge_base_by_name(raw)
    if knowledge_base is None:
        target = _parse_aliases(container.settings).get(raw)
        if target:
            knowledge_base = repository.get_knowledge_base(
                target
            ) or repository.find_knowledge_base_by_name(target)
    if knowledge_base is None:
        raise ValueError(f"knowledge base not found: {raw}" + _available_suffix(container))
    return knowledge_base.id, raw


# ---------------------------------------------------------------- 结果装配


def _answer_citations(answer: str | None) -> list[str]:
    """Extract ``[S1]``-style citation ids from an answer, in numeric order."""
    if not answer:
        return []
    found = {int(match) for match in _CITATION_PATTERN.findall(answer)}
    return [f"S{number}" for number in sorted(found)]


def _trace_evidence(traces: list[TraceEvent]) -> tuple[list[str], list[str]]:
    """Return (chunk ids in S1..Sn order, citation ids verified by the verifier)."""
    chunk_ids: list[str] = []
    verified: list[str] = []
    for trace in traces:
        if trace.stage == "answer_generation":
            chunk_ids = list(trace.payload.get("evidence_chunk_ids") or [])
        elif trace.stage == "answer_verification":
            verified = list(trace.payload.get("verified_citation_ids") or [])
    return chunk_ids, verified


def _scores_by_chunk(traces: list[TraceEvent]) -> dict[str, float | None]:
    """Map chunk id -> dense score, using the last retrieval round seen."""
    scores: dict[str, float | None] = {}
    for trace in traces:
        if trace.stage != "retrieval":
            continue
        for hit in trace.payload.get("hits") or []:
            chunk_id = hit.get("chunk_id")
            if chunk_id:
                scores[chunk_id] = hit.get("dense_score")
    return scores


def _previews_by_citation(answer: str | None) -> dict[str, str]:
    """Use each cited answer line as the evidence preview for its citation."""
    previews: dict[str, str] = {}
    for line in (answer or "").splitlines():
        numbers = [int(match) for match in _CITATION_PATTERN.findall(line)]
        if not numbers:
            continue
        text = _CITATION_PATTERN.sub("", line).strip()
        for number in numbers:
            previews.setdefault(f"S{number}", text[:120])
    return previews


def _shape_result(run: Run, knowledge_base: str) -> dict[str, Any]:
    """Map a persisted run onto the stable agent-facing contract."""
    container = get_container()
    traces = container.repository.list_traces(run.id)
    status = _STATUS_BY_ROUTE.get(run.route, "error") if run.route else "error"

    citations = _answer_citations(run.answer)
    chunk_ids, verified = _trace_evidence(traces)
    if verified:
        # Trace 是权威来源；若与答案不一致，取交集并保留答案里的顺序。
        citations = [item for item in citations if item in verified] or citations

    scores = _scores_by_chunk(traces)
    previews = _previews_by_citation(run.answer)
    evidence: list[dict[str, Any]] = []
    if status == "success":
        for citation in citations:
            index = int(citation[1:]) - 1
            chunk_id = chunk_ids[index] if 0 <= index < len(chunk_ids) else None
            evidence.append(
                {
                    "citation_id": citation,
                    "chunk_id": chunk_id,
                    "score": scores.get(chunk_id) if chunk_id is not None else None,
                    "preview": previews.get(citation),
                }
            )

    degraded = any(
        trace.payload.get("degraded_embedding") if isinstance(trace.payload, dict) else False
        for trace in traces
        if trace.stage == "retrieval"
    )
    report = container.repository.get_failure_report(run.id)
    return {
        "status": status,
        "degraded_embedding": degraded,
        "knowledge_base": knowledge_base,
        "knowledge_base_id": run.knowledge_base_id,
        "answer": run.answer if status == "success" else None,
        "citations": citations if status == "success" else [],
        "route": run.route.value if run.route else None,
        "run_id": run.id,
        "failure_type": report.failure_type.value if report else None,
        # 具体原因：门控判断 / 校验问题原文（如「缺第三季度的研发费用」）。
        # 调用方（Agent）据此向用户说明到底缺什么，而不是只说「证据不足」。
        "reason": report.detail if report else None,
        "evidence": evidence,
        "message": _STATUS_MESSAGES.get(status, "unknown route"),
    }


def _empty_result(
    knowledge_base: str, knowledge_base_id: str | None, message: str
) -> dict[str, Any]:
    """Return an error-shaped contract for configuration problems."""
    return {
        "status": "error",
        "knowledge_base": knowledge_base,
        "knowledge_base_id": knowledge_base_id,
        "answer": None,
        "citations": [],
        "route": None,
        "run_id": None,
        "failure_type": None,
        "reason": None,
        "evidence": [],
        "message": message,
    }


# ---------------------------------------------------------------- 低级工具


@mcp.tool()
async def rag_query(knowledge_base_id: str, question: str) -> dict[str, Any]:
    """Answer a question using the RAG graph with traceable citations.

    Returns the answer, route, run_id, and a compact trace.  Use
    rag_run_detail(run_id) when the full trace or failure report is needed.
    """
    if not knowledge_base_id.strip():
        raise ValueError("knowledge_base_id must not be empty")
    if not question.strip():
        raise ValueError("question must not be empty")
    container = get_container()
    if not container.repository.get_knowledge_base(knowledge_base_id):
        raise ValueError(f"knowledge base not found: {knowledge_base_id}")
    run = await container.agent.query(knowledge_base_id, question)
    return {
        "run_id": run.id,
        "knowledge_base_id": knowledge_base_id,
        "question": question,
        "answer": run.answer,
        "route": run.route.value if run.route else None,
    }


@mcp.tool()
async def rag_retrieve(
    knowledge_base_id: str, query: str, top_k: int | None = None
) -> dict[str, Any]:
    """Retrieve ranked evidence chunks without generating an answer."""
    if not knowledge_base_id.strip():
        raise ValueError("knowledge_base_id must not be empty")
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be greater than zero")
    if top_k is not None and top_k > MAX_RETRIEVE_TOP_K:
        raise ValueError(f"top_k must not exceed {MAX_RETRIEVE_TOP_K}")
    container = get_container()
    if not container.repository.get_knowledge_base(knowledge_base_id):
        raise ValueError(f"knowledge base not found: {knowledge_base_id}")
    result = await container.retriever.retrieve(knowledge_base_id, query, top_k=top_k)
    return _model_dump(result)


@mcp.tool()
async def rag_run_detail(run_id: str) -> dict[str, Any]:
    """Return a completed run, all trace events, and its failure report."""
    if not run_id.strip():
        raise ValueError("run_id must not be empty")
    container = get_container()
    run = container.repository.get_run(run_id)
    if not run:
        raise ValueError(f"run not found: {run_id}")
    report = container.repository.get_failure_report(run_id)
    return {
        "run": _model_dump(run),
        "traces": [_model_dump(item) for item in container.repository.list_traces(run_id)],
        "failure_report": _model_dump(report) if report else None,
    }


# ---------------------------------------------------------------- Agent 工具


@mcp.tool()
async def knowledge_search(question: str, knowledge_base: str | None = None) -> dict[str, Any]:
    """Answer a question from a named knowledge base, with citations.

    ``knowledge_base`` accepts a configured alias (for example
    ``financial_report``), a knowledge base name, or a ``kb_`` id.  When it is
    omitted, the server default is used.

    Returns ``status`` = success / clarify / abstain / verification_failed /
    error.  Only ``success`` carries ``answer`` and ``citations``; every other
    status means the caller must not answer from the knowledge base.
    """
    if not question.strip():
        raise ValueError("question must not be empty")
    knowledge_base_id, label = _resolve_knowledge_base(knowledge_base)
    container = get_container()
    if container.repository.resolve_active_index(knowledge_base_id) is None:
        return _empty_result(
            label,
            knowledge_base_id,
            f"knowledge base has no active index: {label}",
        )
    run = await container.agent.query(knowledge_base_id, question)
    return _shape_result(run, label)


@mcp.tool()
async def rag_health() -> dict[str, Any]:
    """Report disk-health booleans and the readiness of every knowledge base."""
    container = get_container()
    aliases = _parse_aliases(container.settings)
    knowledge_bases: list[dict[str, Any]] = []
    for knowledge_base in container.repository.list_knowledge_bases():
        index_id = knowledge_base.active_index_version_id
        version = container.repository.get_index_version(index_id) if index_id else None
        knowledge_bases.append(
            {
                "name": knowledge_base.name,
                "knowledge_base_id": knowledge_base.id,
                "aliases": [
                    alias
                    for alias, target in aliases.items()
                    if target in (knowledge_base.name, knowledge_base.id)
                ],
                "active_index_version_id": index_id,
                "chunk_count": version.chunk_count if version else 0,
                "ready": bool(index_id),
            }
        )
    # 不暴露 data_dir 绝对路径（信息泄露）；只回布尔量的磁盘健康状态。
    data_dir = Path(container.settings.data_dir)
    return {
        "status": "ok",
        "data_dir_exists": data_dir.exists(),
        "data_dir_writable": bool(data_dir.exists() and os.access(data_dir, os.W_OK)),
        "default_knowledge_base": container.settings.default_kb,
        "knowledge_bases": knowledge_bases,
    }


def main() -> None:
    """Run the MCP stdio server.  Environment variables use the RAG_* prefix."""
    # 在握手前完成配置校验与容器预热：错误直接暴露在启动阶段，
    # 而不是延迟到第一次工具调用时才失败。
    settings = Settings()
    _parse_aliases(settings)
    get_container()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
