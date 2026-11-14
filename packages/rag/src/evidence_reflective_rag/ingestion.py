"""文档摄取与索引构建：内容寻址存储、增量向量复用与缓存失效联动。

工程化要点（面试知识点）
------------------------
- **Content-Addressable Storage**：对象以 ``sha256`` 为键去重，跨知识库共享，
  删除知识库时只返回孤儿 sha，由调用方决定是否回收磁盘。
- **增量索引**：仅当向量空间（provenance）一致时复用旧 chunk 向量，只对新增
  内容调用嵌入服务；避免两套向量空间混进同一索引。
- **依赖倒置 / 缓存一致性**：索引激活/重建后通过 ``register_cache_invalidator``
  回调通知检索层失效查询缓存，避免 ingestion <-> retrieval 循环 import。
- **安全默认值**：解析上限（大小/页数）来自 Settings，做上传之后的第二道校验。
"""

import hashlib
import json
import os
from pathlib import Path

from .chunking import chunk_document, chunk_parent_child
from .documents import (
    DocumentError,
    ParsedSection,
    parse_document,
    safe_filename,
    validate_extension,
)
from .models import DeterministicEmbeddingClient, embedding_client_for_build
from .vector_store import (
    build_vector_index,
    default_vector_dir,
    index_file,
    save_vector_index,
)

#: 增量索引复用的判定依据：向量空间一致才允许复用旧向量
_PROVENANCE_KEYS = (
    "embedding_backend",
    "embedding_model",
    "embedding_base_url",
    "embedding_dimensions",
    "embedding_algorithm",
)


def _chunk_key(text: str) -> str:
    """以文本哈希作为「这段内容是否已经算过向量」的键。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _provenance(config: dict) -> tuple:
    return tuple(config.get(key) for key in _PROVENANCE_KEYS)


def _expected_provenance(settings) -> tuple:
    """按当前配置推导「将要写入索引」的向量空间，用于判断旧向量能否复用。

    只看配置而不是看实际调用结果：远端不可用时会降级，此时宁可重算也不复用，
    避免把两套向量混进同一个索引。
    """
    backend = settings.embedding_provider
    return (
        backend,
        settings.embedding_model,
        settings.embedding_base_url.rstrip("/"),
        settings.embedding_dimensions,
        DeterministicEmbeddingClient.ALGORITHM if backend == "deterministic" else None,
    )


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
        # 索引版本激活/重建后需要失效的下游缓存（如查询结果 TTL 缓存）。
        # 以回调注册而非直接 import retriever，避免 ingestion <-> retrieval 循环依赖。
        self._cache_invalidators: list = []

    def register_cache_invalidator(self, callback) -> None:
        """注册一个索引变更回调；``build_index`` 成功后以无参方式调用。

        知识点：依赖倒置 / 事件回调——摄取层不认识检索层，只发「索引变了」信号，
        由容器把 ``DenseRetriever.invalidate_cache`` 接进来，解耦循环 import。
        """
        if callback not in self._cache_invalidators:
            self._cache_invalidators.append(callback)

    def _notify_index_changed(self) -> None:
        for callback in self._cache_invalidators:
            callback()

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
            # 根据文档记录中的 content_sha256 从对象存储读取原始字节。
            # 解析上限来自 Settings（保持默认宽松），做大小/magic/页数的第二道校验。
            max_bytes = getattr(self.settings, "max_upload_bytes", None)
            max_pages = getattr(self.settings, "max_pdf_pages", None)
            parse_kwargs = {}
            if max_bytes is not None:
                parse_kwargs["max_bytes"] = max_bytes
            if max_pages is not None:
                parse_kwargs["max_pdf_pages"] = max_pages
            parsed = parse_document(
                self.store.read(doc.content_sha256), doc.filename, **parse_kwargs
            )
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
        parent_child = getattr(self.settings, "chunk_strategy", "flat") == "parent_child"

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
            if parent_child:
                # 知识点：父子分块 —— 先按 parent_chunk_chars 切父块（上下文单元），
                # 再把每个父块当章节按 child_chunk_chars 切子块（检索单元）。
                parents, children = chunk_parent_child(
                    sections,
                    child_chars=min(target_chars, self.settings.child_chunk_chars),
                    parent_chars=max(self.settings.parent_chunk_chars, target_chars),
                    child_overlap=min(overlap_chars, self.settings.child_chunk_overlap),
                    document_name=doc.filename,
                )
                parts = [*parents, *children]
            else:
                # 调用 chunk_document 切块（来自 chunking 模块）
                parts = chunk_document(sections, target_chars, overlap_chars, doc.filename)
            # 为每个块设置来源文档 ID
            for p in parts:
                p.source["document_id"] = doc.id
                drafts.append(p)
            # 添加到清单（父子模式下是父块 + 子块的总数）
            manifest.append(
                {
                    "document_id": doc.id,
                    "content_hash": doc.content_sha256,
                    "chunk_count": len(parts),
                }
            )

        # ---- 增量索引：能复用就复用，只为新增内容调用嵌入服务 ----
        dim = self.settings.embedding_dimensions
        previous_id = self.repository.resolve_active_index(knowledge_base_id)
        previous_config = None
        cached_vectors: dict[str, list[float]] = {}
        if previous_id:
            previous_version = self.repository.get_index_version(previous_id)
            # 只有向量空间与当前配置一致时才允许复用旧向量
            has_backend = previous_version is not None and previous_version.config.get(
                "embedding_backend"
            )
            if has_backend and _provenance(previous_version.config) == _expected_provenance(
                self.settings
            ):
                previous_config = previous_version.config
                for old_chunk in self.repository.load_dense_chunks(previous_id):
                    cached_vectors[_chunk_key(old_chunk.text)] = old_chunk.embedding

        reusable = {
            _chunk_key(p.text): cached_vectors[_chunk_key(p.text)]
            for p in drafts
            if previous_config is not None and _chunk_key(p.text) in cached_vectors
        }
        missing = [p for p in drafts if _chunk_key(p.text) not in reusable]

        fresh_vectors: dict[str, list[float]] = {}
        provenance_config: dict = {}
        if missing:
            embedding_client = embedding_client_for_build(self.settings)
            vectors = await embedding_client.embed([p.text for p in missing])
            if embedding_client.last_backend is None:
                raise ValueError("cannot build an index without embeddings")
            for part, vector in zip(missing, vectors, strict=True):
                fresh_vectors[_chunk_key(part.text)] = vector

            effective_embedding_client = embedding_client
            if embedding_client.last_backend.value != embedding_client.backend.value:
                effective_embedding_client = getattr(embedding_client, "fallback", embedding_client)
            provenance_config = {
                "embedding_backend": embedding_client.last_backend.value,
                "embedding_model": self.settings.embedding_model,
                "embedding_base_url": self.settings.embedding_base_url.rstrip("/"),
            }
            if embedding_client.last_backend.value == "deterministic":
                provenance_config["embedding_algorithm"] = getattr(
                    effective_embedding_client,
                    "algorithm",
                    "sha256-hash-v1",
                )
        elif previous_config is not None:
            # 全部复用：向量空间沿用旧索引的记录（不新建客户端，避免多余调用）
            provenance_config = {key: previous_config.get(key) for key in _PROVENANCE_KEYS}
        else:
            raise ValueError("cannot build an index without embeddings")

        embeddings = [
            reusable.get(_chunk_key(p.text)) or fresh_vectors[_chunk_key(p.text)] for p in drafts
        ]

        index_config = {
            "target_chars": target_chars,
            "overlap_chars": overlap_chars,
            "embedding_dimensions": dim,
            **provenance_config,
            # 检索策略也进索引版本：换分块/换向量后端后，旧索引不会被误当成同构可比
            "chunk_strategy": "parent_child" if parent_child else "flat",
            "retrieval_unit": getattr(self.settings, "retrieval_unit", "child"),
            "vector_engine": getattr(self.settings, "retrieval_engine", "exact"),
            # 便于观察增量效果：复用了多少块、实际算向量多少块
            "reused_chunks": len(reusable),
            "embedded_chunks": len(fresh_vectors),
        }
        if parent_child:
            index_config["parent_chunk_chars"] = self.settings.parent_chunk_chars
            index_config["child_chunk_chars"] = self.settings.child_chunk_chars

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
                "level": p.level,
                "parent_ordinal": p.parent_ordinal,
            }
            for p, e in zip(drafts, embeddings, strict=True)
        ]

        try:
            # 替换该索引版本下的所有块（先删除旧块再插入新块）
            self.repository.replace_index_chunks(version, rows)
            # 派生索引：SQL 落定后再写向量索引文件（顺序不可颠倒，见 INV-2）
            self._persist_vector_index(version)
            # 根据参数激活或标记为未激活
            if activate:
                self.repository.activate_index_version(version, knowledge_base_id)
            else:
                self.repository.update_index_status(version, "inactive")
            # 索引变更 → 失效查询结果缓存/向量快照，避免旧版本结果被继续命中。
            self._notify_index_changed()
            return version
        except Exception:
            # 如果写入或激活失败，则将索引版本标记为 failed 并抛出
            self.repository.update_index_status(version, "failed")
            self._remove_vector_index(version)
            raise

    # ------------------------------------------------------------ 向量索引（派生）
    def _vector_dir(self):
        """向量索引目录：默认与 SQLite 数据同根，便于整目录迁移。"""
        return default_vector_dir(Path(self.settings.data_dir))

    def _persist_vector_index(self, index_version_id):
        """为检索单元建索引文件；``exact`` 引擎不落盘（直接用 SQL 里的向量现算）。

        知识点：**派生索引以 SQL 为事实源**。文件缺失/损坏时检索自动回退精确扫描，
        因此这里失败不必让建索引进程 panic，只需清理现场并让状态保持 failed。
        """
        engine = getattr(self.settings, "retrieval_engine", "exact")
        if engine == "exact":
            return None
        unit = getattr(self.settings, "retrieval_unit", "child")
        level = unit if getattr(self.settings, "chunk_strategy", "flat") == "parent_child" else None
        chunks = self.repository.load_dense_chunks(index_version_id, level=level)
        if not chunks:
            return None
        index = build_vector_index(
            [chunk.embedding for chunk in chunks],
            [chunk.id for chunk in chunks],
            engine="ivf" if engine == "auto" else engine,
            nlist=int(getattr(self.settings, "ivf_nlist", 32)),
            nprobe=int(getattr(self.settings, "ivf_nprobe", 4)),
        )
        return save_vector_index(index, index_file(self._vector_dir(), index_version_id))

    def _remove_vector_index(self, index_version_id) -> None:
        """失败补偿：删掉可能写了一半的索引文件（否则会留下可被误读的孤儿索引）。"""
        path = index_file(self._vector_dir(), index_version_id)
        try:
            path.unlink(missing_ok=True)
        except OSError:  # pragma: no cover - 权限/占用导致的删除失败不应掩盖原始异常
            pass
