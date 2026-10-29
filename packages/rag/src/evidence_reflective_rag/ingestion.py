import hashlib
import json
import os
from pathlib import Path

from .chunking import chunk_document
from .documents import (
    DocumentError,
    ParsedSection,
    parse_document,
    safe_filename,
    validate_extension,
)
from .models import embedding_client_for_build
from .schemas import DocumentStatus


# 对象存储类：负责文件的持久化与内容寻址存储
class ObjectStore:
    def __init__(self, data_dir):
        # 根目录、对象目录（存放原始文件）、工件目录（存放解析后的 JSON）
        self.root = Path(data_dir)
        self.objects = self.root / "objects"
        self.artifacts = self.root / "artifacts"

    def initialize(self):
        # 确保目录存在
        self.objects.mkdir(parents=True, exist_ok=True)
        self.artifacts.mkdir(parents=True, exist_ok=True)

    def put(self, content):
        """
        存储内容（字节串）到对象存储，使用 SHA-256 作为内容寻址键。
        若内容已存在则跳过写入（去重）。
        返回存储路径（Path）和哈希值。
        """
        digest = hashlib.sha256(content).hexdigest()
        # 使用哈希的前两位作为子目录，避免单一目录文件过多
        target = self.objects / digest[:2] / digest
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            # 使用临时文件 + 原子替换，防止写入过程中断导致文件损坏
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(content)
            os.replace(tmp, target)
        return target, digest

    def read(self, sha256):
        """根据 SHA-256 哈希读取对象内容，若不存在则抛出 FileNotFoundError。"""
        target = self.objects / sha256[:2] / sha256
        if not target.exists():
            raise FileNotFoundError(sha256)
        return target.read_bytes()

    def artifact_path(self, document_id):
        """返回某个文档解析结果的工件文件路径（JSON 格式）。"""
        return self.artifacts / f"{document_id}.json"

    def save_artifact(self, document_id, parsed):
        """
        将解析后的 ParsedDocument 对象（Pydantic 模型）序列化为 JSON 并保存。
        同样使用临时文件 + 原子替换。
        """
        path = self.artifact_path(document_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, path)


# 文档摄取服务：处理上传、解析、索引构建
class IngestionService:
    def __init__(self, store, repository, settings=None):
        # store：ObjectStore 实例；repository：数据访问对象；settings：配置对象（可包含嵌入相关参数）
        self.store = store
        self.repository = repository
        self.settings = settings

    def accept_upload(self, knowledge_base_id, filename, content):
        """
        接收上传文件：安全化文件名、验证扩展名、存储原始内容、创建文档记录，
        然后尝试解析；成功则标记为 READY，失败则标记为 FAILED 并抛出异常。
        """
        name = safe_filename(filename)  # 去除路径等不安全字符
        validate_extension(name)  # 验证扩展名是否允许
        path, digest = self.store.put(content)  # 存储原始字节
        # 在数据库中创建文档记录（状态通常为 pending）
        doc = self.repository.create_document(knowledge_base_id, name, digest, str(path))
        try:
            self._parse_and_save(doc.id)  # 解析并保存工件
            # 更新文档状态为 READY
            return self.repository.update_document_status(doc.id, DocumentStatus.READY)
        except Exception as exc:
            # 解析失败：更新状态为 FAILED，并包装异常（若为 DocumentError 则添加更多上下文）
            self.repository.update_document_status(doc.id, DocumentStatus.FAILED)
            if isinstance(exc, DocumentError):
                raise DocumentError(f"Document {doc.id} parsing failed: {exc}") from exc
            raise

    def _parse_and_save(self, document_id):
        """
        内部方法：获取文档记录，读取原始内容并解析，保存解析工件。
        返回 ParsedDocument 对象。
        """
        doc = self.repository.get_document(document_id)
        if not doc:
            raise ValueError(f"Document not found: {document_id}")
        try:
            # 根据文档记录中的 content_sha256 从对象存储读取原始字节
            parsed = parse_document(self.store.read(doc.content_sha256), doc.filename)
        except FileNotFoundError as e:
            # 如果原始对象丢失，包装为 DocumentError
            raise DocumentError(f"Object file missing for document {document_id}") from e
        # 保存解析结果为 JSON 工件
        self.store.save_artifact(document_id, parsed)
        return parsed

    def parse_document(self, document_id):
        """
        公开方法：重新解析指定文档（例如手工触发）。成功则设置 READY，失败则设置 FAILED。
        """
        try:
            parsed = self._parse_and_save(document_id)
            self.repository.update_document_status(document_id, DocumentStatus.READY)
            return parsed
        except Exception:
            self.repository.update_document_status(document_id, DocumentStatus.FAILED)
            raise

    async def build_index(
        self, knowledge_base_id, activate=True, target_chars=None, overlap_chars=None
    ):
        """
        异步构建索引：获取所有 READY 文档，切块、生成嵌入、创建索引版本并替换旧块。
        参数：
            knowledge_base_id: 知识库 ID
            activate: 是否激活新索引版本（默认 True）
            target_chars, overlap_chars: 切块参数，若为 None 则使用 settings 中的默认值
        返回新创建的索引版本对象（通常包含 ID）。
        """
        # 确定切块参数：优先使用传入参数，否则使用 settings 默认值
        target_chars = self.settings.target_chars if target_chars is None else target_chars
        overlap_chars = self.settings.overlap_chars if overlap_chars is None else overlap_chars

        # 获取知识库下所有状态为 READY 的文档
        docs = self.repository.get_ready_documents(knowledge_base_id)
        if not docs:
            raise ValueError("No ready documents found")

        drafts = []  # 存储所有文档的切块草稿
        manifest = []  # 记录每个文档的切块统计信息
        for doc in docs:
            # 读取该文档的解析工件 JSON
            data = json.loads(self.store.artifact_path(doc.id).read_text(encoding="utf-8"))
            # 将 sections 列表转换为 ParsedSection 对象列表
            sections = [ParsedSection.model_validate(x) for x in data.get("sections", [])]
            # 调用 chunk_document 切块（来自 chunking 模块）
            parts = chunk_document(sections, target_chars, overlap_chars, doc.filename)
            # 为每个块设置来源文档 ID
            for p in parts:
                p.source["document_id"] = doc.id
                drafts.append(p)
            # 添加到清单
            manifest.append(
                {
                    "document_id": doc.id,
                    "content_hash": doc.content_sha256,
                    "chunk_count": len(parts),
                }
            )

        # 获取嵌入维度等参数
        dim = self.settings.embedding_dimensions
        # 创建嵌入客户端并异步生成所有块的向量
        embedding_client = embedding_client_for_build(self.settings)
        embeddings = await embedding_client.embed([p.text for p in drafts])
        if embedding_client.last_backend is None:
            raise ValueError("cannot build an index without embeddings")

        effective_embedding_client = embedding_client
        if embedding_client.last_backend.value != embedding_client.backend.value:
            effective_embedding_client = getattr(embedding_client, "fallback", embedding_client)

        index_config = {
            "target_chars": target_chars,
            "overlap_chars": overlap_chars,
            "embedding_dimensions": dim,
            "embedding_backend": embedding_client.last_backend.value,
            "embedding_model": self.settings.embedding_model,
            "embedding_base_url": self.settings.embedding_base_url.rstrip("/"),
        }
        if embedding_client.last_backend.value == "deterministic":
            index_config["embedding_algorithm"] = getattr(
                effective_embedding_client,
                "algorithm",
                "sha256-hash-v1",
            )

        # 创建新的索引版本记录（包含配置和清单）
        version = self.repository.create_index_version(
            knowledge_base_id, index_config, manifest, len(drafts)
        )

        # 构造要写入数据库的块记录列表
        rows = [
            {
                "document_id": p.source["document_id"],
                "ordinal": p.ordinal,
                "text": p.text,
                "contextual_text": p.contextual_text,
                "source": p.source,
                "embedding": e,
            }
            for p, e in zip(drafts, embeddings, strict=True)
        ]

        try:
            # 替换该索引版本下的所有块（先删除旧块再插入新块）
            self.repository.replace_index_chunks(version, rows)
            # 根据参数激活或标记为未激活
            if activate:
                self.repository.activate_index_version(version, knowledge_base_id)
            else:
                self.repository.update_index_status(version, "inactive")
            return version
        except Exception:
            # 如果写入或激活失败，则将索引版本标记为 failed 并抛出
            self.repository.update_index_status(version, "failed")
            raise
