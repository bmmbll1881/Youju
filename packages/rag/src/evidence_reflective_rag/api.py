from fastapi import APIRouter, File, HTTPException, UploadFile

from .schemas import (
    DocumentRead,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    RunDetail,
    UploadResponse,
)


def create_router(container):
    r = APIRouter()  # 创建路由组

    # ---------- 健康检查 ----------
    @r.get("/health")
    def health():
        return {"status": "ok"}

    # ---------- 知识库管理 ----------
    @r.post("/v1/knowledge-bases")
    def create_kb(body: dict):
        return container.repository.create_knowledge_base(body.get("name", "default"))

    @r.get("/v1/knowledge-bases/{kb_id}")
    def get_kb(kb_id: str):
        obj = container.repository.get_knowledge_base(kb_id)
        if not obj:
            raise HTTPException(404, "knowledge base not found")
        return obj

    # ---------- 文档管理 ----------
    @r.post("/v1/knowledge-bases/{kb_id}/documents", response_model=UploadResponse)
    async def upload_document(kb_id: str, file: UploadFile = File(...)):
        # 验证知识库存在
        if not container.repository.get_knowledge_base(kb_id):
            raise HTTPException(404, "knowledge base not found")

        try:
            # 处理文件上传
            doc = container.ingestion.accept_upload(
                kb_id, file.filename or "upload.txt", await file.read()
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

        return doc

    @r.get("/v1/knowledge-bases/{kb_id}/documents", response_model=list[DocumentRead])
    def list_documents(kb_id: str):
        if not container.repository.get_knowledge_base(kb_id):
            raise HTTPException(404, "knowledge base not found")
        return container.repository.list_documents(kb_id)

    @r.post("/v1/knowledge-bases/{kb_id}/index-builds")
    async def build_index(kb_id: str, body: dict | None = None):
        if not container.repository.get_knowledge_base(kb_id):
            raise HTTPException(404, "knowledge base not found")
        body = body or {}
        try:
            version_id = await container.ingestion.build_index(
                kb_id,
                activate=body.get("activate", True),
                target_chars=body.get("target_chars"),
                overlap_chars=body.get("overlap_chars"),
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"index_version_id": version_id}

    # ---------- 检索与问答 ----------
    @r.post("/v1/retrieve", response_model=RetrieveResponse)
    async def retrieve(body: RetrieveRequest):
        if not container.repository.get_knowledge_base(body.knowledge_base_id):
            raise HTTPException(404, "knowledge base not found")
        try:
            return await container.retriever.retrieve(
                body.knowledge_base_id,
                body.query,
                index_version_id=body.index_version_id,
                top_k=body.top_k,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @r.post("/v1/query", response_model=QueryResponse)
    async def query(body: QueryRequest):
        if not container.repository.get_knowledge_base(body.knowledge_base_id):
            raise HTTPException(404, "knowledge base not found")
        run = await container.agent.query(body.knowledge_base_id, body.question)
        return QueryResponse(run_id=run.id, answer=run.answer, route=run.route)

    @r.get("/v1/runs/{run_id}", response_model=RunDetail)
    def get_run(run_id: str):
        run = container.repository.get_run(run_id)
        if not run:
            raise HTTPException(404, "run not found")
        return RunDetail(run=run, traces=container.repository.list_traces(run_id))

    @r.get("/v1/runs/{run_id}/failure-reports")
    def get_failure_reports(run_id: str):
        if not container.repository.get_run(run_id):
            raise HTTPException(404, "run not found")
        return container.repository.list_failure_reports(run_id)

    @r.get("/v1/runs/{run_id}/failure-report")
    def get_failure_report(run_id: str):
        if not container.repository.get_run(run_id):
            raise HTTPException(404, "run not found")
        report = container.repository.get_failure_report(run_id)
        if not report:
            raise HTTPException(404, "failure report not found")
        return report

    return r  # 返回路由组，供主应用挂载
