# 待办清单（全量代码排查遗留项）

本文档记录 2026-12-02 全仓逐行排查中识别到的边界问题与工程强化项。高可见度的两处主链路问题（精排候选池截断与引用重排编号、`derived_spec` 数字子串绕过）已优先修复；其余项均未影响当前演示与核心回归，按优先级留待后续迭代收口。

## P0 · 索引生命周期隔离

- **7 天内切换同一嵌入模型重建可能静默丢块，且发布删块未限定版本**
  - 位置：[ports.py](src/youju/ports.py)、[postgres.py](src/youju/adapters/postgres.py)
  - 原因：
    1. `ChunkDraft.chunk_id` 按 `document_id | ordinal | text` 确定性生成，未纳入 `index_version_id`；`activate_index` 会把旧 `inactive` 版本保留 7 天以便回滚，且分表写入使用 `ON CONFLICT (id) DO NOTHING`。7 天内按「模型 A → 模型 B → 切回模型 A」重建时，新版本 `v3` 会与残留 `v1` 同表并发生主键冲突，导致部分旧文档块被静默跳过。
    2. `_supersede_same_name` 与 `_write_document_chunks` 在删除分表块与 `chunk_postings` 时只过滤了 `WHERE document_id = :doc`，未加 `AND index_version_id = :idx`，会顺带删除同文档在历史回滚版本中的块。
  - 修复方向：分表主键改为主键 `(index_version_id, id)` 或将 `index_version_id` 纳入版本级块唯一键，同时所有按 `document_id` 删块/删倒排的 SQL 补充 `AND index_version_id = :idx`。

## P1 · 接口容错、外部网关与解析边界

- **HTTP 路由非法 UUID / 不存在 `kb_id` 未前置校验；MCP `run_id` 未编码**
  - 位置：[routes.py](src/youju/api/routes.py)、[mcp_server.py](src/youju/mcp_server.py)
  - 原因：路径参数或请求体传入非 UUID 字符串会触发 PostgreSQL `InvalidTextRepresentationError`（500）；传入合法 UUID 但不存在的 `kb_id` 会触发外键约束异常（500）而非 404；MCP `get_query_run` 直接拼接 `f"/v1/runs/{run_id}"` 未做 URL 编码，且 `response.json()` 未兜底非 JSON 响应体。
  - 修复方向：在路由/Schema 层校验 `uuid.UUID` 格式、对不存在的 `kb_id` 返回 404；MCP 对 `run_id` 使用 `urllib.parse.quote(run_id, safe="")` 并捕获 JSON 解析异常。

- **推理网关异常载荷未统一映射为 `ModelError`，且未重试 HTTP 429**
  - 位置：[models.py](src/youju/adapters/models.py)
  - 原因：上游返回空 `choices`、`message.content = null`、HTTP 200 非 JSON 响应体或缺失 `embedding` 字段时，会直接抛出 `KeyError` / `IndexError` / `TypeError` / `ValueError`，绕过 `QAPipeline._generate` 的降级与 `UpstreamError` 处理；`_post_json` 目前只重试网络异常与 `5xx`，未对托管 API 常见的 `429` 做退避重试。
  - 修复方向：统一校验外部响应结构并转换为 `ModelError`；`_post_json` 增加对 `429`（含 `Retry-After`）的有限退避重试。

- **解析器异常映射不完整，且未剥离 UTF-8 BOM**
  - 位置：[parsers.py](src/youju/adapters/parsers.py)、[pipeline.py](src/youju/domain/pipeline.py)
  - 原因：`RemoteLayoutParser.parse` 超时或返回 `5xx` 时抛出 `httpx.HTTPError`，当前 `index_document` 仅捕获 `(ModelError, OSError)` 映射为 `UpstreamError`（503）；损坏 PDF/DOCX 抛出 `PdfReadError` / `BadZipFile` 等非 `ValueError` 异常导致 500 而非 400；含 UTF-8 BOM（`\ufeff`）的文本文件会导致首行标题 `#` 识别失败。
  - 修复方向：在 `RemoteLayoutParser` 中将传输/服务端错误转为 `UpstreamError`（或 `OSError`），损坏文件解析异常转为 `ValueError`；纯文本解码改用 `utf-8-sig`。

## P2 · 复杂文本格式与缓存降级

- **千分位逗号数字被拆分**
  - 位置：[traceability.py](src/youju/domain/traceability.py)
  - 原因：`QUANTITY_RE` 不识别 `1,280 万元` 中的千分位逗号，会拆成 `1` 与 `280 万元`。

- **中文条号裸数字与同值带单位数字共现误杀**
  - 位置：[traceability.py](src/youju/domain/traceability.py)
  - 原因：`第 2 条规定：2 小时内响应。` 中条号 `2` 会被抽成无单位数值，撞上同句中的 `2 小时` 而触发「数值 2 缺少单位」。

- **`extractive_fallback` 多行文本破坏「每行带 `[Sx]`」格式**
  - 位置：[traceability.py](src/youju/domain/traceability.py)
  - 原因：原文片段内部含换行符时，`extractive_fallback` 会生成多行 `Claim.text`，`render_answer` 只在末行追加 `[S1]`，导致首行不带引用标记。

- **Redis 缓存读写异常未降级**
  - 位置：[pipeline.py](src/youju/domain/pipeline.py)
  - 原因：`QAPipeline.answer` 调用 `cache.get_json` / `cache.set_json` 时未捕获 Redis 连接抖动，即便结果已写入 PostgreSQL `runs` 表也会向客户端返回 500。

## 部署注意事项（非代码缺陷）

- **多 worker 进程下的 `/metrics` 指标口径**
  - 位置：[Dockerfile](Dockerfile)、[observability.py](src/youju/observability.py)
  - 说明：镜像启动命令默认 `--workers 2`，而 `prometheus_client` 指标注册在单进程内存中；多进程并发采集 `/metrics` 仅反映命中该 worker 的请求数。生产如需聚合多 worker 指标，应启用 `PROMETHEUS_MULTIPROC_DIR` 或改由网关侧指标聚合。
