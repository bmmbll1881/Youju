"""离线评估使用的 HTTP runner 和本地 Chunk 查询器。"""

import json
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class HttpEvaluationRunner:
    def __init__(
        self,
        base_url: str,
        knowledge_bases: dict[str, dict] | None = None,
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.knowledge_bases = knowledge_bases or {}
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError) as exc:
            detail = (
                exc.read().decode("utf-8", errors="replace")
                if isinstance(exc, HTTPError)
                else str(exc)
            )
            raise RuntimeError(f"evaluation API request failed: {method} {path}: {detail}") from exc

    def run_case(self, case: dict) -> dict:
        knowledge_base_key = case.get("knowledge_base")
        if knowledge_base_key is not None:
            if knowledge_base_key not in self.knowledge_bases:
                raise ValueError(
                    f"unknown knowledge base in case {case.get('id')}: {knowledge_base_key}"
                )
            knowledge_base = self.knowledge_bases[knowledge_base_key]
            knowledge_base_id = knowledge_base["knowledge_base_id"]
        else:
            # Backward-compatible path for old datasets. New scenario datasets
            # should use a logical key and a runtime manifest instead.
            knowledge_base_id = case["knowledge_base_id"]
            knowledge_base = {}

        query = self._request(
            "POST",
            "/v1/query",
            {
                "knowledge_base_id": knowledge_base_id,
                "question": case["question"],
            },
        )
        run_id = query["run_id"]
        detail = self._request("GET", f"/v1/runs/{run_id}")
        return {
            "case": case,
            "run": detail["run"],
            "traces": detail["traces"],
            "knowledge_base_id": knowledge_base_id,
            "index_version_id": knowledge_base.get("index_version_id"),
        }


class RepositoryChunkResolver:
    """从应用使用的同一个 SQLite 数据库中查询检索到的 Chunk。"""

    def __init__(self, repository):
        self.repository = repository

    def __call__(self, ids: list[str]) -> Iterable:
        return self.repository.load_chunks_by_ids(ids)


def build_repository_resolver(data_dir: str | Path):
    from evidence_reflective_rag.config import Settings
    from evidence_reflective_rag.db import Database
    from evidence_reflective_rag.repositories import Repository

    settings = Settings(data_dir=Path(data_dir))
    database = Database(settings.data_dir)
    database.initialize()
    return RepositoryChunkResolver(Repository(database))


def normalize_evidence_text(text: str) -> str:
    """Normalize whitespace and full-width forms for reference matching."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    return "".join(char for char in normalized if not char.isspace())


def resolve_relevant_chunk_ids(
    reference_contexts: list[str],
    indexed_chunks: Iterable,
) -> list[str]:
    """Resolve reference contexts against the current runtime index.

    A non-empty reference context that cannot be found is an evaluation data
    error. Raising here keeps retrieval recall denominators honest.
    """
    chunks = list(indexed_chunks)
    relevant_ids: set[str] = set()
    for reference in reference_contexts:
        normalized_reference = normalize_evidence_text(reference)
        if not normalized_reference:
            raise ValueError("reference context must not be empty")

        matches = [
            chunk.id
            for chunk in chunks
            if normalized_reference in normalize_evidence_text(chunk.text)
        ]
        if not matches:
            raise ValueError(f"reference context did not match any indexed chunk: {reference!r}")
        relevant_ids.update(matches)

    return sorted(relevant_ids)
