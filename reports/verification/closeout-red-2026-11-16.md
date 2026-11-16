# 修复前回归失败输出

基线：98d678a + 新增两条回归，尚未修改运行时代码。临时测试 Key 已脱敏。

```text
FF                                                                       [100%]
================================== FAILURES ===================================
__________ test_identical_reupload_failure_preserves_ready_document ___________

store = <youju.adapters.postgres.PostgresStore object at 0x000001F8ADAE3CB0>
cache = <youju.adapters.redis_cache.RedisCache object at 0x000001F8ADCFEE40>
tenant = TenantCredentials(context=TenantContext(tenant_id='2df14a3b-ef5e-47bf-b391-47ed802fe21f', key_label='bootstrap', trace_id=''), api_key='key-REDACTED')
kb_id = 'f446dc44-57c7-405b-96b4-f4b70e7e10f5'

    async def test_identical_reupload_failure_preserves_ready_document(store, cache, tenant, kb_id):
        settings, deps = _deps(store, cache)
        try:
            first = await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
            token = await store.cache_token(tenant.context, kb_id)
            broken = make_dependencies(
                settings, store=store, cache=cache, embedding=FakeEmbedding(16, fail=True)
            )
            try:
                with pytest.raises(UpstreamError):
                    await IngestionPipeline(broken).ingest(tenant.context, kb_id, "a.md", V1.encode())
            finally:
                await broken.models.aclose()
            ready = await store.list_documents(tenant.context, kb_id)
>           assert [str(row["id"]) for row in ready] == [first["document_id"]]
E           AssertionError: assert [] == ['6d49764a-7d...370566a9f842']
E
E             Right contains one more item: '6d49764a-7d45-457c-b2a4-370566a9f842'
E             Use -v to get more diff

tests\e2e\test_document_lifecycle.py:129: AssertionError
________ test_rebuild_failure_on_existing_document_marks_upload_failed ________

store = <youju.adapters.postgres.PostgresStore object at 0x000001F8AE2674D0>
cache = <youju.adapters.redis_cache.RedisCache object at 0x000001F8AE32D090>
tenant = TenantCredentials(context=TenantContext(tenant_id='b5ed16bd-de4f-4c9b-8d16-7c60d515f928', key_label='bootstrap', trace_id=''), api_key='key-REDACTED')
kb_id = '090be9fb-4a19-42e8-9d61-dbf053db6e0e'

    async def test_rebuild_failure_on_existing_document_marks_upload_failed(store, cache, tenant, kb_id):
        class FailExistingEmbedding(FakeEmbedding):
            async def embed(self, texts):
                if any("100 万元" in value for value in texts):
                    raise ModelError("existing document embedding failed")
                return await super().embed(texts)

        _, deps = _deps(store, cache)
        try:
            await IngestionPipeline(deps).ingest(tenant.context, kb_id, "a.md", V1.encode())
            token = await store.cache_token(tenant.context, kb_id)
            settings = make_settings(embedding_model="rebuild-test")
            broken = make_dependencies(
                settings, store=store, cache=cache, embedding=FailExistingEmbedding(16)
            )
            try:
                with pytest.raises(UpstreamError, match="旧版本仍在服务"):
>                   await IngestionPipeline(broken).ingest(tenant.context, kb_id, "b.md", V2.encode())

tests\e2e\test_document_lifecycle.py:154:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
src\youju\domain\pipeline.py:271: in ingest
    result = await self.index_document(
src\youju\domain\pipeline.py:224: in index_document
    vectors, other_dim = await self._embed_drafts(drafts)
                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
src\youju\domain\pipeline.py:129: in _embed_drafts
    vectors = await self.deps.models.embedding.embed([draft.text for draft in drafts])
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

self = <tests.e2e.test_document_lifecycle.test_rebuild_failure_on_existing_document_marks_upload_failed.<locals>.FailExistingEmbedding object at 0x000001F8ADCFF4D0>
texts = ['# 经营数据\n2025 年第三季度营业收入为 100 万元。', '# 经营数据\n2025 年第三季度营业收入为 100 万元。']

    async def embed(self, texts):
        if any("100 万元" in value for value in texts):
>           raise ModelError("existing document embedding failed")
E           youju.adapters.models.ModelError: existing document embedding failed

tests\e2e\test_document_lifecycle.py:141: ModelError
=========================== short test summary info ===========================
FAILED tests/e2e/test_document_lifecycle.py::test_identical_reupload_failure_preserves_ready_document
FAILED tests/e2e/test_document_lifecycle.py::test_rebuild_failure_on_existing_document_marks_upload_failed
2 failed, 4 deselected in 2.22s
```
