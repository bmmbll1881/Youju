from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container
from evidence_reflective_rag.schemas import DocumentStatus

try:
    from .cases import documents
except ImportError:  # 直接以脚本方式运行时（sys.path[0] 为 demo/）
    from cases import documents


DEMO_DIR = Path(__file__).resolve().parent
#: 文档定义与用例统一来自 demo/cases.json（Agent 侧也读同一份）
DOCUMENTS = {
    item["alias"]: {"name": item["name"], "filename": item["filename"]} for item in documents()
}


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _index_document(container: Container, key: str, definition: dict[str, str]) -> dict[str, Any]:
    """建/补一个演示知识库并返回 manifest 条目（幂等：内容没变就复用现有索引）。"""
    knowledge_base = container.repository.find_knowledge_base_by_name(definition["name"])
    if knowledge_base is None:
        knowledge_base = container.repository.create_knowledge_base(definition["name"])
    document_path = DEMO_DIR / "documents" / definition["filename"]
    content = document_path.read_bytes()
    content_hash = hashlib.sha256(content).hexdigest()
    ready_documents = container.repository.get_ready_documents(knowledge_base.id)
    document = next(
        (
            item
            for item in ready_documents
            if item.filename == definition["filename"] and item.content_sha256 == content_hash
        ),
        None,
    )
    if document is None:
        for old_document in ready_documents:
            if old_document.filename == definition["filename"]:
                container.repository.update_document_status(old_document.id, DocumentStatus.FAILED)
        document = container.ingestion.accept_upload(
            knowledge_base.id, definition["filename"], content
        )

    desired_hashes = {
        item.content_sha256 for item in container.repository.get_ready_documents(knowledge_base.id)
    }
    active_index_id = container.repository.resolve_active_index(knowledge_base.id)
    if active_index_id:
        active_version = container.repository.get_index_version(active_index_id)
        indexed_hashes = {entry.get("content_hash") for entry in active_version.document_manifest}
    else:
        indexed_hashes = set()

    if active_index_id and indexed_hashes == desired_hashes:
        index_version_id = active_index_id
    else:
        index_version_id = asyncio.run(
            container.ingestion.build_index(knowledge_base.id, activate=True)
        )
    chunks = container.repository.load_dense_chunks(index_version_id)
    indexed_documents = container.repository.get_ready_documents(knowledge_base.id)
    return {
        "name": definition["name"],
        "knowledge_base_id": knowledge_base.id,
        "document_id": document.id,
        "document_ids": [item.id for item in indexed_documents],
        "index_version_id": index_version_id,
        "chunk_ids": [chunk.id for chunk in chunks],
    }


def seed_demo(
    data_dir: str | Path,
    rebuild: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """初始化演示知识库。

    ``settings`` 为空时**跟随环境配置**（``RAG_EMBEDDING_*``，默认 Ollama 语义嵌入），
    这与 ``react-agent serve`` 首跑建库的行为一致；离线 Demo 会显式传入确定性嵌入的
    Settings，以保证零外部依赖、毫秒级建库。
    """
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "runtime_manifest.json"
    # 注意：建索引过程不做检索，因此这里**不设置** retrieve_top_k——
    # 检索条数由消费方决定（run_demo 显式传 1，服务侧用 RAG_RETRIEVE_TOP_K，默认 6）。
    if settings is None:
        settings = Settings(
            data_dir=data_dir,
            llm_api_key=None,
            enable_reflection=True,
        )
    else:
        settings = settings.model_copy(update={"data_dir": data_dir})
    container = Container(settings)
    container.initialize()

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        knowledge_bases = manifest.setdefault("knowledge_bases", {})
        unknown = set(knowledge_bases) - set(DOCUMENTS)
        if unknown:
            raise ValueError(
                f"unknown demo knowledge bases {sorted(unknown)} at {manifest_path}; "
                "use a clean --data-dir if the demo documents were renamed"
            )

        for key, value in knowledge_bases.items():
            knowledge_base = container.repository.get_knowledge_base(value["knowledge_base_id"])
            active_index_id = (
                container.repository.resolve_active_index(value["knowledge_base_id"])
                if knowledge_base
                else None
            )
            if not knowledge_base or not active_index_id:
                raise ValueError(
                    f"demo manifest entry {key!r} is stale; use --rebuild or a clean --data-dir"
                )
            if not rebuild and active_index_id != value["index_version_id"]:
                raise ValueError(
                    f"active index for {key!r} differs from its manifest; rerun with --rebuild"
                )

        # 演示文档变多了不必逼用户删库重建：缺哪个补哪个（新增季度数据就是这么进来的）
        added = [key for key in DOCUMENTS if key not in knowledge_bases]
        for key in added:
            knowledge_bases[key] = _index_document(container, key, DOCUMENTS[key])
        if added:
            _write_manifest(manifest_path, manifest)
            print(f"Demo knowledge bases added: {', '.join(added)}")

        if not rebuild:
            if manifest.get("data_dir") != str(data_dir):
                manifest["data_dir"] = str(data_dir)
                _write_manifest(manifest_path, manifest)
            return manifest

        for key, value in knowledge_bases.items():
            if key in added:
                # 刚补建的库已经是按当前文档建好的索引
                continue
            kb_id = value["knowledge_base_id"]
            ready_documents = container.repository.get_ready_documents(kb_id)
            if not ready_documents:
                raise ValueError(
                    f"demo knowledge base {key!r} has no ready documents; use a clean --data-dir"
                )

            # 重建前先把**磁盘上的最新文档内容**同步进来：reindex 只按已存储的文档重建，
            # 改过 demo/documents/*.md 却不重新上传，新增章节永远进不了索引。
            definition = DOCUMENTS[key]
            content = (DEMO_DIR / "documents" / definition["filename"]).read_bytes()
            content_hash = hashlib.sha256(content).hexdigest()
            if not any(
                document.filename == definition["filename"]
                and document.content_sha256 == content_hash
                for document in ready_documents
            ):
                for old_document in ready_documents:
                    if old_document.filename == definition["filename"]:
                        container.repository.update_document_status(
                            old_document.id, DocumentStatus.FAILED
                        )
                container.ingestion.accept_upload(kb_id, definition["filename"], content)
                ready_documents = container.repository.get_ready_documents(kb_id)
            index_version_id = asyncio.run(container.ingestion.build_index(kb_id, activate=True))
            chunks = container.repository.load_dense_chunks(index_version_id)
            value["document_ids"] = [document.id for document in ready_documents]
            value["document_id"] = ready_documents[0].id
            value["index_version_id"] = index_version_id
            value["chunk_ids"] = [chunk.id for chunk in chunks]
        manifest["data_dir"] = str(data_dir)
        _write_manifest(manifest_path, manifest)
        print(f"Demo indexes rebuilt in: {data_dir}")
        return manifest

    manifest: dict[str, Any] = {"data_dir": str(data_dir), "knowledge_bases": {}}

    for key, definition in DOCUMENTS.items():
        manifest["knowledge_bases"][key] = _index_document(container, key, definition)

    _write_manifest(manifest_path, manifest)
    print(f"data_dir: {data_dir}")
    print(f"manifest: {manifest_path}")
    for key, value in manifest["knowledge_bases"].items():
        print(
            f"{key}: knowledge_base_id={value['knowledge_base_id']} "
            f"index_version_id={value['index_version_id']} "
            f"chunk_count={len(value['chunk_ids'])}"
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed local financial and contract demo data.")
    parser.add_argument("--data-dir", default="demo/data")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    seed_demo(args.data_dir, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
