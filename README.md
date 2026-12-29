# 有据 Youju｜可核查文档问答

面向企业制度、经营简报和合同的 RAG 服务。答案附引用原文、文件名和字符位置，可用 `run_id` 回查当次问答，也可下载原件核对。

**Python · FastAPI · PostgreSQL / pgvector · BM25 · Redis · MCP**

[看演示](docs/demo.md#快速预览) · [本地运行](#本地运行) · [验收与复现](#验收与复现)

## 演示结果

| 输入或故障 | 可观察结果 |
| --- | --- |
| 问「第三季度营业收入是多少？」 | 返回「100 万元 [S1]」，可定位简报原文并回查该次运行。 |
| 问季度变化，生成结果只列两期数值 | 返回 `incomplete_answer` 和可回查的运行 ID。 |
| 同名文档更新时注入嵌入错误 | 换一个未缓存的问法，仍能从已发布的旧版本查到 100 万元的原文。 |

演示使用合成文档、真实 PostgreSQL/pgvector 和 Redis，以及确定性模型替身。[三幕输出](reports/demo/traceability.json)

## 调用链

```mermaid
flowchart LR
    Q["HTTP 或 MCP 查询"] --> R["pgvector + 中文 BM25"]
    R --> C["加权 RRF 融合"]
    C --> V["生成并校验引用与数值"]
    V --> A["带引用的回答或拒答原因"]
    V --> I["可按 run_id 回查的记录"]
```

[LocalLife 项目](https://github.com/bmmbll1881-creator/locallife_assistant)经 stdio MCP 查询 Youju 并回查问答记录。

## 已实现能力

- **双路检索**。PostgreSQL/pgvector 稠密召回与中文二元组 BM25 双路检索，用加权 RRF 融合，父子分块兼顾匹配粒度和引用上下文。
- **证据约束**。生成前判断相关性。生成后验证引用、数值、方向与单位，按规则重算派生数字，并检查问句是否得到回答。证据不足或结果不完整时返回拒答原因和运行 ID。
- **原件和运行回查**。以 SHA256 核验原件字节。运行记录保留答案和证据快照，缓存命中也会写入独立运行。文档更新在准备成功后切换，准备失败时旧版本仍可查询。
- **访问边界**。API Key 绑定租户，受限数据库角色与 RLS 约束可见行。一次请求以指定知识库中的证据为依据。

决策编排与多轮持久会话由 LocalLife 承担，本服务只提供文档问答的证据链；两者边界与 `tests/unit/test_dependency_boundary.py` 一致。

## 本地运行

需要 Python 3.12+、uv、PostgreSQL 16 + pgvector、Redis 和嵌入、聊天模型端点。将 `.env.example` 复制成 `.env` 后设置应用数据库、Redis、模型端点及 API Key。可配置 Ollama 或 OpenAI 兼容端点。

```powershell
uv sync --locked --extra test
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

原生服务按 [CI 的 Prepare database 步骤](.github/workflows/ci.yml)建受限角色并授权。迁移以 owner 执行 `uv run --locked alembic upgrade head`，应用与测试使用 `NOSUPERUSER NOBYPASSRLS` 的 `youju_app`。运行时分表依赖 `REFERENCES` 权限。仅为迁移进程设置 owner 的 `DATABASE_URL`，启动应用时恢复至受限角色。

```powershell
uv run --locked uvicorn youju.api.app:app --host 127.0.0.1 --port 8000
```

使用 Docker 时，在根目录依次执行：

```powershell
docker build -t youju:2.0 .
docker compose up -d --wait postgres redis
docker compose --profile tools run --rm migrate
docker compose up -d --no-build --wait app
```

### 模型后端

`YOUJU_MODEL_BACKEND` 只有 `ollama` 与 `openai-compatible` 两个取值，**嵌入与生成共用一个后端**。托管 API 需要实现 `/embeddings` 与 `/chat/completions`（后者支持 `response_format: {"type": "json_object"}`）：

```powershell
YOUJU_MODEL_BACKEND=openai-compatible
YOUJU_OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
YOUJU_OPENAI_API_KEY=<key>
YOUJU_EMBEDDING_MODEL=text-embedding-v4
YOUJU_EMBEDDING_DIMENSIONS=1024
YOUJU_EMBEDDING_BATCH_SIZE=10
YOUJU_CHAT_MODEL=qwen3.7-flash
# 推荐精排默认搭配（标定后独立评估集 100% 不可答拦截、0% 误拒/误澄清，P50 增量 +163.3 ms）：
YOUJU_RERANK_BACKEND=dashscope
YOUJU_RERANK_MODEL=gte-rerank-v2
YOUJU_EVIDENCE_MIN_SCORE=0.35
YOUJU_EVIDENCE_MIN_MARGIN=0.15
```

精排同时支持 `tei`、`dashscope`（百炼原生 `gte-rerank-v2`，自动复用 `YOUJU_OPENAI_API_KEY`）与 `openai-compatible`（百炼 `qwen3-rerank` 的 `/compatible-api/v1/reranks` 及 vLLM `/v1/rerank`）。`YOUJU_EMBEDDING_BATCH_SIZE` 要按网关的单次条数上限设置（百炼 `text-embedding-v4` 是 10 条，超限 400），调大只影响吞吐。

换嵌入模型不能沿用旧索引：索引按「模型 + 维度」分表，模型不符时查询会以 `model_mismatch` 拒答，需要把文档重新灌入目标知识库才能恢复。缓存按 `backend/embedding/chat` 指纹自动失效。生成模型若默认开启思考模式，需在网关侧关闭，否则延迟与输出计费都会失控。

## 接口

请求使用 `X-API-Key`。`evidence[].source` 随文档类型包含页码、字符区间或其他定位信息。拒答响应有 `failure_type` 和 `reason`。

| 方法与路径 | 用途 |
|---|---|
| `POST /v1/knowledge-bases` | 创建知识库 |
| `POST /v1/knowledge-bases/{kb_id}/documents` | 上传文档（同步增量建索引） |
| `POST /v1/query` | 问答，返回答案 / 证据 / 引用 / 原因 / `run_id` |
| `GET /v1/documents/{id}/content` | 回取原始字节 + `X-Content-Sha256` |
| `GET /v1/runs/{id}` | 回查一次问答的完整记录 |
| `GET /health/live` / `GET /health/ready` | 存活 / 就绪探针 |
| `GET /docs` · `/openapi.json` · `/metrics` | 接口文档 / 契约 / Prometheus |

### MCP stdio

MCP server 使用同一 API Key 调用上述查询与运行记录接口，权限和租户隔离由 Youju API 执行。服务端配置 `YOUJU_MCP_BASE_URL`（默认 `http://localhost:8000`）、`YOUJU_MCP_API_KEY` 和可选 `YOUJU_MCP_TIMEOUT_SECONDS`（默认 `30`），然后运行 `uv run youju-mcp`。stdio 工具为 `query_knowledge(question, knowledge_base_id)` 与 `get_query_run(run_id)`。

LocalLife 等 stdio 客户端可配置为：

```json
{
  "mcpServers": {
    "youju": {
      "command": "uv",
      "args": ["run", "--project", "<youju-project-path>", "youju-mcp"],
      "env": {
        "YOUJU_MCP_BASE_URL": "http://localhost:8000",
        "YOUJU_MCP_API_KEY": "<api-key>"
      }
    }
  }
}
```

## 验收与复现

当前仓库以 `v2.1`（基于 `v2.0` / `cfc48ff` 冻结基线，新增百炼精排适配、门控标定与 5 类真实漂移 Mutation CI 门禁，CI 全绿验收见 `98ad122`）为最新验收基线，原 `v2.0` 冻结证据索引与校验摘要见[基线清单](reports/verification/closeout-manifest.json)。

| 证据 | 实际覆盖 |
| --- | --- |
| [全量回归与静态检查](reports/verification/closeout-checks.md) | **294 项收集、292 通过、1 跳过、1 未选中（`-m "not live"`），代码覆盖率 93.39%**；`ruff` 与 `mypy` 全绿。 |
| [合成语料门禁](reports/verification/closeout-eval.json) · [故障门禁](reports/verification/closeout-degraded.json) | 84 题确定性评测（`recall@5=1.0`，`faithfulness=0.953125`，`hallucination=0.0`，`abstention_precision=1.0`），注入劣化后 `GATE_BLOCKED` 阻断。 |
| [真实模型抽检](reports/samples/eval-qwen3.7-flash.md) | 托管 API（`qwen3.7-flash` + `text-embedding-v4`）20 题抽检：可答题 **15/15（100.00%，全 `grounded`）**、不可答题 **5/5（100.00% 拒答）**、P50 `12373 ms` / P95 `26992 ms`。 |
| [百炼精排标定与消融](reports/samples/rerank-calibration.md) | 10 篇企业文档 / 30 题（12 标定 + 18 独立评估）：推荐搭配 **`dashscope/gte-rerank-v2` + 标定门控 `0.35 / 0.15`**，不可答拦截率由无精排 `50.0%` 升至 **`100.0%`**（误拒/误澄清 `0.0%`），P50 延迟增量 `+163.3 ms`。 |
| 5 类真实漂移 Mutation 门禁 | `uv run --locked python -m tests.eval.drift_mutations --enforce`（已纳入 CI）：覆盖小数切分、编号误抽、单 token 覆盖率、上级标题/跨节属性作用域、派生空值与数字子串边界，**5/5 正向回归 + 5/5 退化变异检出**。 |
| [三幕演示](reports/demo/traceability.json) | 真实 PostgreSQL/pgvector 与 Redis，确定性模型替身，核对正常回答、原文与运行回查、未完成拒答、更新失败后旧版本未命中缓存仍可查询。 |

[演示手册](docs/demo.md)包含复现命令与环境要求。`uv run --locked pytest tests/unit -q` 运行 244 项不依赖外部存储的单元测试；后续工程强化项见[待办清单](todo.md)。

## 目录

| 路径 | 用途 |
| --- | --- |
| `src/youju/api/` · `src/youju/mcp_server.py` | HTTP 与 MCP stdio 接入 |
| `src/youju/domain/` · `src/youju/adapters/` | 领域问答、检索与校验，存储、模型和文档适配 |
| `alembic/` · `docker/` | 持久化结构与容器数据库初始化 |
| `scripts/` · `tests/` | 演示、联调、回归与评测入口 |
| `docs/` · `reports/` | 演示手册与冻结基线证据 |
| `pyproject.toml` · `uv.lock` · `.env.example` | 依赖、锁定与配置模板 |
