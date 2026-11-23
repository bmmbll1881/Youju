# 有据 Youju 2.0｜企业制度与经营文档可核查问答

> 面向企业制度与经营文档的可核查问答服务：结论引用原文，派生数字支持重算，证据不足时返回具体原因。

本文件说明产品、架构、部署与验证；`reports/` 保存带日期的证据，固定演示步骤见 [演示与面试手册](docs/demo.md)。

### 文档约定

- **适用版本**：正文描述当前 2.0 分支；冻结实现 `fb94e12`、准备标签 `interview-v1` 与原始演示标签 `demo-v1` 的历史证据单独标注。
- **证据等级**：协议验证检查部署与接口；回归门禁检查确定性退化；真实模型抽检记录逐题表现；负载抽检记录指定环境的请求表现。
- **数字口径**：实测数字附样本、模型或替身、日期和证据路径，集中在 §6；配置默认值与公式直接在实现章节说明。
- **限制位置**：验证范围列在 §6 的“不覆盖什么”列，运行边界、待验证项与扩展触发条件汇总在 §8。
- **状态术语**：`success` 表示回答通过当前门控与校验；`clarify` 表示本次请求需要澄清；`abstain` 表示拒答，后两者均无答案正文。
- **版本术语**：索引版本标识一次索引构建；内容代数标识该索引内的内容变更；门控作出生成前决策，证据保存引用来源与分层分数。

| § | 内容 |
|---|---|
| 1 | 定位与范围 |
| 2 | 架构、存储、多租户、模型后端 |
| 3 | 问答链路、检索实现、摄取与可观测 |
| 4 | 接口、调用示例、目录 |
| 5 | 部署与验证 |
| 6 | 验证与质量门禁 |
| 7 | 兼容与迁移 |
| 8 | 已知限制、非目标与扩展 |

## 1. 定位与范围

### 业务场景与已实现能力

服务面向员工手册、差旅报销制度、经营简报、SLA 与合同评审查询。用户可查看结论、引用位置、派生计算与拒答原因，并按 `run_id` 回查完整问答记录。项目使用自建业务样例。

| 能力 | 当前行为 | 实现与证据入口 |
|---|---|---|
| 证据检索 | dense + BM25 双路召回，子块匹配、父块引用，加权 RRF 融合，可选精排 | §3.2；`tests/adapters/test_hybrid_retrieval.py` |
| 门控与回答校验 | 相关信号、分差、时间/型号门控；引用格式、引用支撑、属性—数值—单位与关系、派生重算、完成度五阶段校验 | `src/youju/domain/traceability.py`；§6 |
| 可追溯回答 | 每行结论附 `[Sx]`，页码、字符区间、标题路径与 bbox 随证据返回；非 `success` 无答案正文 | §3.1、§4 |
| 文档与版本 | 同步摄取、原件回取、增量发布与索引版本激活、更新准备失败保留旧版、内容代数驱动缓存失效 | §3.3；`tests/e2e/test_document_lifecycle.py` |
| 接入与运行 | FastAPI/OpenAPI、API Key、FORCE RLS、Redis 缓存与租户限流、独立 run、OTel/Prometheus | §2、§5 |

2.0 重建摄取、检索、生成校验与验证链路，保留并重写 1.x 的可溯源机制。SQLite 单文件、内存 BM25/IVF、哈希向量/矩阵文件、MCP 双进程、零依赖和单 worker 约束由 PostgreSQL+pgvector、Redis、SQLAlchemy/Alembic 及无状态接入层替代。模型由 `EmbeddingProvider` / `ChatProvider` 端口接入，Ollama 用于调试，生产配置使用 `openai-compatible`。

### 非目标

当前范围为单次文档问答及其证据链；自研向量库/分布式检索引擎、模型微调、K8s Operator、多页前端 SPA 与其他业务扩展列入 §8 的非目标。原始文件存储、异步队列和检索服务的换出条件见下表与 §8。

### 关键取舍

| 决策 | 理由 | 代价 | 触发换出条件 |
|---|---|---|---|
| PostgreSQL 同库存原件、元数据与索引 | 减少跨存储双写，发布步骤使用事务 | 文档存储与检索共享数据库资源 | 原件体量、过滤或容量基准达到 §8 条件 |
| 规则校验 + 代码重算 | 结果可解释、可单测、可回放，无额外裁判调用 | 复杂语义覆盖有限，可能误拒或漏检 | 标注集显示稳定语义缺口后评估 NLI 及其延迟与同源裁判偏差 |
| 子块匹配、父块返回 | 匹配粒度与上下文粒度分离 | 保留父子文本，增加行与文本存储 | 按语料评估窗口、召回和作答质量后调整 |
| 结构化生成后校验，失败再验抽取式结果 | 结论与引用来自同一链路 | 单条断言失败可能使整份回答拒答 | 需要保留部分有效断言时评估断言级淘汰 |
| 同步摄取、状态外置 | 简化当前部署与版本发布 | 请求耗时受解析和模型影响 | 批量导入、削峰或持久化重试需求出现时评估队列 |

核心校验位于 `src/youju/domain/traceability.py`；具体依赖边界见 §2.1，验证记录见 §6。

## 2. 架构与存储

### 2.1 分层与依赖方向

```text
api/          FastAPI：OpenAPI 契约、鉴权、trace 中间件、探针
   ↓ domain + ports；应用装配使用 adapters
domain/       可溯源核心 + 两条管线
   ↓ 核心校验依赖 ports；pipeline 尚复用 adapters 的模型容器、异常与切块函数
ports.py      领域 DTO 与端口定义：唯一「契约层」
   ↑ 实现
adapters/     PostgreSQL / Redis / Ollama / OpenAI-compatible / Docling
```

核心校验通过端口与存储、模型解耦；管线的现有适配器依赖及后续调整条件见 §8。

一句话架构：

```text
FastAPI(OpenAPI) → 领域管线 → 端口(Protocol) → 适配器
                                  ├─ PostgreSQL + pgvector：元数据 / 向量 / 全文 / 原始文件 / RLS / 运行记录
                                  ├─ Redis：缓存 / 租户限流
                                  ├─ 模型：ollama（debug） | openai-compatible（生产）
                                  └─ 解析：内置轻量 | Docling/MinerU 版面服务
```

### 2.2 存储选型

**主方案：PostgreSQL 16 + pgvector（唯一事实源）**

| 数据 | 位置 | 理由 |
|---|---|---|
| 租户 / API Key / 知识库 / 文档 / 原始文件 / 索引版本 / 块 / 运行记录 / 审计 | PostgreSQL | 事务、备份、权限、RLS 一次到位 |
| 向量（按模型分表，每表独立 `vector(N)` + HNSW） | 同库、动态表 | 与元数据同事务，不需要「SQL 与向量库双写对账」；维度随模型自适应 |
| BM25 倒排表 `chunk_postings`（中文二元组词表） | 同库同表 | dense 与词法在同一个事务里写入、一次查询取候选，融合在应用层做 |
| 原始文件 | PostgreSQL `document_blobs`（bytea / TOAST） | 按 sha256 去重、同事务写入、RLS 隔离，引用可回取原件 |
| 缓存 / 限流 | Redis | 接入层无状态的前提（无后台任务队列） |

PostgreSQL 方案优先满足可追溯、多租户和发布一致性，减少跨存储双写。`Store.hybrid_search` 提供检索适配器替换入口；以下容量值为方案评估触发条件，实际换出前需做目标语料基准。

| 触发条件 | 换什么 |
|---|---|
| 向量 > 1000 万、需要强 payload 过滤 | Qdrant（Filtered HNSW）替换 `hybrid_search` |
| 已有 ES 栈、需要 BM25 调参与高亮 | Elasticsearch / OpenSearch |
| > 1 亿、存算分离 | Milvus |

### 2.3 运行时维度自适应（按模型分表）

**不再有固定维度的 `chunks` 表。** `PostgresStore.ensure_chunk_table(model, actual_dim)` 在运行时做四件事（全程幂等，advisory lock 串行化）：

1. 表名 = `chunks_` + `sha256(f"{model}|{dim}")[:16]`（只含十六进制，SQL 插值前再正则校验）；
2. `CREATE TABLE IF NOT EXISTS`，列定义为该模型真实维度的 `vector(N)`，并建 HNSW / 作用域索引 / 叶子层级索引；缺列用 `ADD COLUMN IF NOT EXISTS` 自愈，老分表不用人工迁移；
3. `ENABLE + FORCE ROW LEVEL SECURITY` 与租户隔离策略（约束非 superuser 的 owner）；
4. 把表名登记到全局元数据表 `chunk_tables`，并写进 `index_versions.chunk_table`。

`YOUJU_EMBEDDING_DIMENSIONS=0` 表示「以嵌入服务返回的维度为准」：`models.py` 只校验同批向量维度一致，不再与配置硬绑定；`IngestionPipeline` 从非父块向量取得实际维度以建立索引版本，模型标签为 `backend:model`。

检索时按知识库的**激活索引版本**定位分表并校验查询向量维度：一致 → 正常混合检索；不一致 → 抛 `DimensionMismatch`，管线返回 `abstain` 且 `failure_type=dimension_mismatch`，reason 明确提示「切回该索引的模型，或用当前模型重建索引（会自动落到新分表）」；该情形按业务拒答处理，而非 HTTP 500。

这意味着**换嵌入模型不需要 Alembic 迁移**：新模型的索引自动落到新表，旧表与旧索引版本原样保留，激活指针原子切换即可；检索前校验向量空间身份，门控阈值仍按各自空间标定。

### 2.4 为什么没有 MinIO / S3

原对象存储适配器 `S3ObjectStore.get` 在联调前核对中无调用，旧链路仅在摄取时写入。当前由 PostgreSQL 同时保存原件和定位信息，减少独立容器、密钥、健康检查及 boto3 依赖。

现在的做法：`document_blobs(tenant_id, sha256, content bytea, size_bytes)`，`Store.save_document` 在**同一事务**里 upsert 原件与 `documents` 元数据，`sha256` 既是去重主键也是寻址键；该表启用 FORCE RLS，`GET /v1/documents/{id}/content` 回取原始字节并带 `X-Content-Sha256`。大值由 PostgreSQL TOAST 外置，原件可纳入同一份 `pg_dump` 备份；`/health/ready` 也从「PG / Redis / MinIO」收敛为「PG / Redis」。

单件原件通过 `YOUJU_MAX_UPLOAD_BYTES` 限制；容量与 BlobStore/S3 回引条件统一见 §8。

### 2.5 多租户与权限

- 所有业务表带 `tenant_id`；`knowledge_bases / documents / document_blobs / index_versions / chunks / runs / audit_log` 启用 **RLS**，策略为 `tenant_id = current_setting('app.tenant_id', true)::uuid`。
- 每个事务通过 `SELECT set_config('app.tenant_id', :tid, true)` 注入租户上下文（`PostgresStore.tenant_session`）。忘了加 WHERE 也读不到别人的数据。
- **应用角色使用非 superuser**：superuser 会绕过 RLS（即使 `FORCE`），`FORCE` 只约束 owner。所以角色拆成两个：`youju`（owner，只跑迁移）与 `youju_app`（非 superuser、`NOBYPASSRLS`，应用读写）。`youju_app` 需要 `CREATE ON SCHEMA public` 是因为运行时要建 `chunks_<hash>` 动态分表，另外需要 `REFERENCES` 让分表外键能引用迁移建的表。
- **部署姿势是配置的一部分，不只是文档**：`docker-compose.yml` 的 `app` 用 `youju_app`，迁移单独一个 `migrate` 服务（`profiles: ["tools"]`，用 owner），`docker/postgres-init.sh` 首次初始化时创建受限角色与默认授权。`tests/adapters/test_postgres_store.py` 有断言守住这条：当前角色必须是 `youju_app`、`rolsuper=false`、`rolbypassrls=false`、未设租户上下文时 `COUNT(*) = 0`。
- **密码只有一个来源**：`docker-compose.yml` 里 `postgres` 的 `POSTGRES_PASSWORD`、受限角色的 `YOUJU_APP_PASSWORD`、`app` 与 `migrate` 的 DSN 全部取 `${YOUJU_DB_PASSWORD}`。初始化脚本 `docker/postgres-init.sh` 用环境变量建角色（幂等），不再硬编码密码——否则改了环境变量，全新部署会认证失败。
- **已有数据卷要手动跑一次角色升级**（`docker-entrypoint-initdb.d` 只在数据目录为空时执行）：

  ```bash
  docker compose exec -e YOUJU_APP_PASSWORD="$YOUJU_DB_PASSWORD" postgres \
    sh /docker-entrypoint-initdb.d/10-app-role.sh
  ```
- 现场演示跨租户隔离（本机原生服务，两个租户各持一把 Key）：

  ```bash
  # 1) 租户 A 上传文档；租户 B 用 A 的 document_id 取原件 → 404（统一 404 而非 403，避免泄露存在性）
  DOC=$(curl -s -X POST localhost:8000/v1/knowledge-bases/$KB/documents \
        -H "X-API-Key: $KEY_A" -F 'file=@report.md' | jq -r .document_id)
  curl -s -o /dev/null -w '%{http_code}\n' \
        -H "X-API-Key: $KEY_B" localhost:8000/v1/documents/$DOC/content   # → 404

  # 2) 直接查库：切到 A 的上下文，B 的行一行也看不到
  psql "$DSN_APP" -c "SELECT set_config('app.tenant_id','<A 的 uuid>',false); \
                      SELECT count(*) FROM documents;"   # → 只有 A 的
  psql "$DSN_APP" -c "SELECT count(*) FROM documents;"    # 未设上下文 → 0
  ```
- `api_keys` 故意**不**启用 RLS：它是身份解析表，必须先按 `key_hash` 找到 tenant_id 才能设置上下文，否则循环依赖。它只返回 tenant_id 与 label，不含业务数据。
- API Key 以 sha256 存储，支持 `revoked_at` 吊销；越权与「不存在」统一返回 404，不泄露资源存在性。
- 配额按租户在 Redis 做固定窗口计数，超限 429 + `Retry-After`。

### 2.6 模型后端：Ollama 只是调试实现

业务只认三个端口：`EmbeddingProvider` / `ChatProvider` / `RerankProvider`。

| 配置 | 实现 | 用途 |
|---|---|---|
| `YOUJU_MODEL_BACKEND=ollama` | `OllamaEmbeddingProvider` → `POST /api/embed`；`OllamaChatProvider` → `POST /api/chat` (`format=json`) | 本机调试，compose 的 `debug` profile 才起 Ollama 容器 |
| `YOUJU_MODEL_BACKEND=openai-compatible` | `POST /embeddings` + `POST /chat/completions` (`response_format=json_object`) | 生产：vLLM / TEI / 企业推理网关 |
| `YOUJU_RERANK_URL` | TEI / bge-reranker HTTP | 可选精排，失败自动跳过 |

生产模式启动校验会**拒绝** `model_backend=ollama`，Ollama 用于调试。所有调用共用 `httpx.AsyncClient`，带超时、重试退避与维度/条数强校验。

## 3. 链路

### 3.1 问答链路（核心）

```text
问题 →（可选）查询改写：原问句 + 同义/子问题
     → dense(HNSW) + BM25(自建倒排) 两路召回，子块粒度、按父块聚合
     → 加权 RRF(Σ w/(k+rank)) → 可选精排(sigmoid 归一，只重排前 N 条) → Top-K 父块
     → 证据门控(分数/分差/时间/型号) ── 不满足 → abstain/clarify + 具体原因 + 失败归因
     → 受约束生成(structured JSON：每行 text + citations[，derived_spec])
     → 五阶段校验：引用格式 / 引用支撑 / 属性↔数值绑定（单位+关系词）
                    / 派生重算（方向+单位）/ 请求完成度与问题形态（问计算给计算、问是否给判定）
     ├─ 通过 → 渲染 "结论 [S1]" + evidence(页码/字符区间/bbox/分数量纲) + run_id
     └─ 不通过 → 降级抽取式（原文整句）再验一次；仍失败 → 拒答
```

生成与校验行为：

- 模型返回 `{"claims": []}` 时按证据不足拒答（`ModelAbstained`）；调用失败或输出格式非法（`GenerationError` / `ModelError`）时可降级抽取式。
- 事实级「属性↔数值绑定」必须按**连续词**抽取数字前的属性（如「营业收入」），按单字切分会放过「毛利率为 100 万元」这类张冠李戴。

完成度检查按问题形态区分派生计算题与是否题：

| 问法 | 只交相关事实的表现 | 运行时判定 |
|---|---|---|
| 「增长多少 / 相差 / 增长率」 | 只返回两期原文，没算差值 | `check_request_coverage`：必须给出对应类型的派生结论，且**方向**与问法一致（问增长算出负数 → 未完成） |
| 「可以…吗 / 是否 / 能否」 | 问「能否结转」却答「有 5 天年假」 | `check_answer_shape`：答案必须含判定词（可以/不可以/需要/不需要/允许/禁止/有效/无效…） |

这两类完成度失败归为 `incomplete_answer`；引用或数值校验失败归为 `verification_failed`。`check_answer_shape` 还带一道**主题地板**：答案有 ≥12 个汉字却一个问题里的内容词都不出现，说明答的是另一件事（`key_terms` 与检索共用 `tokenize`，同一份切分口径）。少于 12 字不做这个检查——「不可以」「需要」这类直接判定本来就不重复问题里的名词，要求它们包含关键名词只会制造误拒。

是否题的答复规则：

| 答复形态 | 例子 | 判定 |
|---|---|---|
| 给判定 | 「年假不得结转至下一年」 | ✅ 通过 |
| 明说文档没规定 | 「文档未明确规定能否结转」 | ✅ 通过，**但要求被引用的证据里确实没有规定**（强情态动词或任何「不 + 动词」都算规定），已有规定时该表述校验失败 |
| 短答案 / 普通事实题 | 「不可以。」「上限 600 元」 | ✅ 豁免（`< 12` 汉字不做主题覆盖） |
| 只陈述同一条款的相关事实 | 问「能否结转」答「有 5 天年假」 | ❌ `incomplete_answer` |

「明说没规定」这条走的是**覆盖率豁免**：它陈述的是文档的沉默，天然无法与原文做字面重合，所以跳过覆盖率校验，但引用仍必须有效、数值仍要逐条核对。

证据层返回完整父块，断言层按提示词第 7 条选择同片段内与问题直接相关的条款。历史抽检中的父块为 133 字，含“5 天年假”“年假当年有效”“试用期三个月”“加班优先调休”，模型却只回答天数；该例与处理结果见 §6.3 的固定样例。

完成度检查采用确定性问题形态与内容词规则，校验结论写入 runs 快照。规则覆盖、NLI 评估和断言级淘汰条件见 §8。

数值校验同时核对数值、单位与关系词。以下为规则示例，验证入口为 `tests/unit/test_units_and_relations.py`：

| 情况 | 结果 |
|---|---|
| 答案 `160 万元`，引用 `1600000 元` | 通过（显式换算，货币按元归一） |
| 答案 `160 元`，引用 `160 万元` | 拒（量纲不同） |
| 答案 `32.5%`，引用 `32.5 个百分点` | 拒（百分比与百分点是两种量纲） |
| 答案 `1120`（省了单位），引用 `1120 万元` | 拒（单位无法确认） |
| 答案 `不超过 600 元`，引用 `不低于 600 元` | 拒（关系词相反；`最多` 与 `不超过` 视为同类） |
| 答案 `1160 万元`，引用 `160 万元` | 拒（完整数字边界，不做子串匹配） |

关系词规则及复杂否定的覆盖边界见 §8。

`derived_spec` 显式标记哪些行是算出来的：`{"kind":"delta","left_citation":"S1","right_citation":"S2","left_value":"100","right_value":"90"}`。校验器会确认左右取值确实存在于对应引用片段，再重算 `100-90=10` 并比对答案里的数——**不做字面匹配**。

每次问答落 `runs` 表并写 `audit_log`，`X-Trace-Id` 贯穿日志、OTel span 与运行记录，`/v1/runs/{id}` 可完整重放。

**缓存契约**：

| 曾经 | 现在 |
|---|---|
| 命中返回 `evidence=()`，只有一个答案 | 缓存里存**完整证据快照**，命中后还原成同样的 `evidence[]`（引用、页码、字符区间、分层分数都在） |
| 命中返回上一次的 `run_id`，回放看到的是别人的记录 | 命中照样落一条 `runs`（`usage.cache=hit`）+ `audit_log`，`run_id` 与 `trace_id` 属于本次请求，延迟按实测记录 |
| 文档更新后旧答案继续命中（增量导入不换索引版本） | 缓存键带**内容指纹** `索引版本:内容代数`；每次块写入 +1，同名文档更新还会替换旧行与旧倒排 |

缓存键带**整条链路的配置摘要**（`answer_fingerprint`）：嵌入模型、chat 模型、`top_k` / 候选数 / RRF 与 BM25 参数、精排开关与候选数、改写开关、门控阈值、校验覆盖率阈值、派生容差，外加**提示词本身的摘要**（直接对 `SYSTEM_PROMPT` 取 sha256）。

配置或提示词变化会改变缓存键；`test_cache_key_covers_chat_model_and_verifier_threshold` 验证 chat 模型与校验阈值进入指纹。

检索前先比较 `index_versions.embedding_model` 与当前模型，再比较维度；模型不符返回 `abstain`、`failure_type=model_mismatch`。即使两个模型均输出 1024 维（如 `qwen3-embedding:0.6b` 与另一同维模型），向量空间仍需按模型身份区分。

### 3.2 检索：两路召回 + 父子块 + 加权 RRF + 可选精排

```text
                    ┌─ dense：1 − cosine，HNSW（ef_search 自适应 + iterative_scan）
问题（+改写）─ 嵌入 ─┤
                    └─ BM25：idf × tf 饱和 × 长度归一，倒排表 chunk_postings（中文二元组）
                              ↓ 各自取 candidates 条（子块粒度）
                     按父块聚合（取最高分，同一父块的多个子块不重复占位）
                              ↓
                     RRF：Σ w_channel / (k + rank)  ← 权重可配；多查询各自排名后再融合
                              ↓
                     精排（可选 TEI）：只重排前 rerank_candidates 条，取 top_k
                              ↓
                     门控：保持检索最终顺序，按通道选择精排 / dense / 词法覆盖率信号
```

检索设计：

1. **词法不用 `tsvector`，自己做 BM25。** Postgres 的 `simple` 配置把一串汉字当一个词元，`to_tsvector('simple','营业收入')` 与「营业收入同比增长」是**两个互不相干的词**——中文语料下这一路等于整串字面匹配。现在词表由 `domain/retrieval.tokenize` 在应用层切（CJK 二元组 + 拉丁词/数字），写入倒排（`chunk_postings`）与查询展开调用**同一个函数**，索引与查询使用相同分词口径。
2. **df 按「单元」去重，不按子块计数。** N 是检索单元（父块/单级块）数；若 df 按子块统计会出现 `df > N`，于是 `ln(1+(N−df+0.5)/(df+0.5))` 变负、BM25 分数整体翻转。契约测试覆盖查询词与原文措辞不同的命中场景。
3. **父子检索：子块匹配，父块引用。** 父块保留上下文但不嵌入、不写倒排；子块的 `parent_id` 指向父块，检索通过 `COALESCE(parent_id, id)` 聚合为单元，单级块沿用同一 SQL。父子文本增加存储，历史检索对比数据集中见 §6.2。
4. **RRF 在应用层做，SQL 只按通道取前 N 名。** 融合是纯函数，能被单元测试钉死「谁排第一」；在 SQL 里拼多路加权融合既难读也难测。
5. **精排分数归一化。** TEI/bge-reranker 的 logits（典型约 ±10）由适配器 sigmoid 归一到 `(0,1)`，再参与门控；换模型后的分布标定见 §8。
6. **门控保持检索最终顺序。**
   - 有 `rerank_score` 时使用 `rerank`；否则 `channels` 含 dense 或为空时使用 dense_score（空通道兼容旧证据）。
   - 仅 bm25 召回时使用 `lexical`：以 `key_terms/tokenize` 计算问题内容词在证据文本中的覆盖率。
   - 精排/dense 与纯词法使用各自独立阈值，参数值见下方列表；纯词法按覆盖率判定，dense_score 为零本身不触发该通道的低分拒答。
   - 分差使用同一组信号且不重排，BM25 原始分数不与余弦比较；失败原因记录信号、实际值与所用阈值。

响应证据新增 `gate_signal`（`rerank` / `dense` / `lexical`），按精排分与召回通道推导；缓存快照保留该字段，旧快照缺少标签时，有 `rerank_score` 则回退为 `rerank`，否则为 `dense`。`gate_score` 保持原有数值类型及精排/余弦兼容视图，纯词法的实际门控信号是问题内容词覆盖率；低分拒答的 `reason` 记录实际值与阈值。

排序使用三项确定性处理：块 id 由文档、序号、文本推导；通道同分按 `MIN(文本)` 打破；BM25 先 `ROUND(…,6)` 再排名，降低浮点累加顺序引起的 1e-9 级差异对同分排名的影响。历史抖动记录见 §6.2。ANN 后过滤与租户共享图的边界见 §8。

参数见 `.env.example`：`RETRIEVE_TOP_K=8`、`RETRIEVE_CANDIDATES=40`、`RRF_K=60`、`RRF_WEIGHT_DENSE/_LEXICAL=1.0`、`BM25_K1=1.2`、`BM25_B=0.75`、`RERANK_CANDIDATES=30`、`HNSW_EF_SEARCH=0`（自动）、`YOUJU_EVIDENCE_MIN_SCORE=0.20`、`YOUJU_EVIDENCE_MIN_MARGIN=0.10`、`YOUJU_EVIDENCE_LEXICAL_MIN_OVERLAP=0.60`。

查询改写默认关闭，启用时增加一次模型调用；`make eval` 与 `make eval-rewrite` 用于比较收益。改写失败记录日志并退回原问句。历史确定性替身对比见 §6.2，词法覆盖率与外部精排的限制见 §8。

### 3.3 文档摄取

```text
① 准备（不碰已有索引）  原件 → document_blobs + documents(status=pending)
                        → 解析 → 父块/子块切分 → 批量嵌入
② 发布（单事务）        旧同名版本 superseded（不删行）→ 写新块/倒排
                        → 新文档 ready → 重算统计 → 内容代数 +1
```

- 内置解析器：纯文本 / Markdown / PDF(pypdf 按页) / DOCX / HTML；扫描件明确报错。
- **切块是两级**：`parent_target_chars`（默认 1600）切父块，父块内按句界再切 `child_target_chars`（默认 400）的子块。子块进向量与倒排，父块只做返回上下文；`level` / `parent_id` 落库，`parent_target_chars=0` 可退回单级块。父块窗口的边界优先落在换行 / 句号 / 分号上，子块按需重叠（`chunk_overlap_chars`）。
- 倒排与块同事务写入（`chunk_postings`：`(chunk, term) → tf`），删除按 `document_id` 一起清；`index_versions.unit_count / avg_unit_tokens` 每次写入后重算，BM25 的 N 与 avgdl 随发布事务更新。
- 企业脏文档接 `YOUJU_PARSER_URL`（Docling / MinerU），返回带 bbox 的结构化块，不改任何上层代码。
- 索引版本化：新版本先为 `building`；激活事务将旧版本置 `inactive` 并更新知识库指针。准备与构建的事务边界见 §8。
- **导入 = 同步增量优先**：同模型 / 同维度时 `publish_document_chunks` 只换这一份文档的块，其他文档与激活指针原样不动；首次导入或换嵌入模型才做「版本化全量重建」（从 `document_blobs` 取全部 ready 文档重新嵌入，整批写入新索引版本，**激活与本次文档晋升同事务**）。超过 7 天的 `inactive` 版本会被清理，动态分表外键 `ON DELETE CASCADE` 连带清块。
- **先准备、后发布**：先保存 pending 元数据与原件，解析和嵌入成功后再发布新块。准备失败标记本次上传为 `failed`，旧 ready 文档、索引、内容代数与历史原件保持可用；模型/解析服务故障返回 **503** 并说明旧版本继续服务。
- **文档状态机**：`pending`（准备中）→ `ready`（参与检索与重建）→ `superseded`（被同名新版本替换）/ `failed`（准备失败）。`superseded` **只降级不删行**，原件 blob 也保留——已经出过的答案必须还能按 `document_id` 翻回原文，否则「可溯源」会随时间失效。
- **同名并发更新**用事务级 advisory lock（租户 + 知识库 + 文件名）串行化：第二个请求等第一个提交后再让位，最终只有一份 `ready`、没有重复块。`list_documents` 只取 `ready`，`pending` / `superseded` 不会被重建带进新索引。
- 摄取同步返回，成功发布后可查询新版本；队列引入条件见 §8。

### 3.4 可观测

- 结构化日志：structlog 单行 JSON，`trace_id` 由 contextvars 绑定。
- 链路：OpenTelemetry，`YOUJU_OTLP_ENDPOINT` 为空则不导出；FastAPI 自动插桩。
- 指标：`/metrics` 提供 Prometheus 文本格式（请求数、查询延迟、候选数、校验失败数、拒答分类）。
- 探针：`/health/live` 只看进程；`/health/ready` 查 PG / Redis，不就绪 503。

## 4. 接口与目录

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

```bash
curl -X POST http://localhost:8000/v1/knowledge-bases \
  -H "X-API-Key: $YOUJU_BOOTSTRAP_API_KEY" -H 'Content-Type: application/json' \
  -d '{"name":"财务报告"}'

curl -X POST http://localhost:8000/v1/knowledge-bases/<kb_id>/documents \
  -H "X-API-Key: $YOUJU_BOOTSTRAP_API_KEY" -F 'file=@report.pdf'

curl -X POST http://localhost:8000/v1/query \
  -H "X-API-Key: $YOUJU_BOOTSTRAP_API_KEY" -H 'Content-Type: application/json' \
  -d '{"question":"第三季度营业收入是多少？","knowledge_base_id":"<kb_id>"}'

# 从引用翻回原件（返回原始字节 + X-Content-Sha256）
curl -OJ -H "X-API-Key: $YOUJU_BOOTSTRAP_API_KEY" \
  http://localhost:8000/v1/documents/<document_id>/content
```

成功响应里每行带 `[S1]`，`evidence[]` 含 `source.page_no / char_start / char_end`，以及分层分数 `dense_score`（余弦）/ `lexical_score`（BM25）/ `fused_score`（RRF）/ `rerank_score`（精排，未启用为 null）/ `gate_score`（精排优先、否则余弦的兼容视图；纯词法门控按问题另算覆盖率）、`gate_signal`（rerank / dense / lexical）与 `level`（parent / flat）——审计时能一眼看出这条证据是被哪一路召回的；拒答响应带 `reason` 与 `failure_type`，`run_id` 可在 `/v1/runs/{id}` 回查。导入是**同步增量**的：返回 200 时原件与索引都已可用；文件类型不支持 → 400；模型/解析服务不可用 → **503**（旧版本仍在服务，响应里写明原因），响应含 `mode`（`incremental` / 换模型时的 `rebuild`）、`chunk_count`、`document_count`、`content_sha256` 与 `stored_bytes`。

```text
src/youju/
├── config.py             # 类型化配置 + 生产 fail-fast
├── ports.py              # 所有 Protocol 与领域 DTO
├── observability.py      # structlog / OTel / Prometheus
├── domain/
│   ├── traceability.py   # 门控、校验、重算、受约束生成、拒答归因
│   ├── retrieval.py      # 分词（CJK 二元组）、加权 RRF、查询改写收敛
│   └── pipeline.py       # 摄取 / 检索 / 问答编排
├── adapters/
│   ├── postgres.py       # Store + dense/BM25 双路检索 + 父子聚合 + 原件 blob + RLS
│   ├── models.py         # Ollama / OpenAI-compatible / TEI rerank（sigmoid 归一）
│   ├── redis_cache.py    # 缓存 / 限流
│   └── parsers.py        # 文本/PDF/DOCX/HTML + 版面服务 + 父子切块
└── api/                  # app / routes / deps / schemas
alembic/versions/         # 唯一 schema 源（含 RLS 与 HNSW 索引）
tests/                    # 四层测试 + 评测基线（§6）
README.md                 # 产品、架构、部署与测试说明
docs/demo.md              # 固定版本、三幕演示、面试叙事
reports/                  # 必要的评测样例与最终验证证据
```

## 5. 部署与验证

### 5.1 环境与配置

需要 Python 3.12+、PostgreSQL 16 + pgvector、Redis，以及可用的嵌入和聊天模型端点。

```bash
cp .env.example .env
uv sync --frozen --extra test
```

编辑 `.env`：配置应用数据库角色 `youju_app`、Redis、模型端点和初始 API Key。生产使用 `YOUJU_MODEL_BACKEND=openai-compatible`；本机调试可用 Ollama。`.env` 不入库。评测裁判栈按需安装 `uv sync --extra eval`，不属于运行时依赖。

### 5.2 原生服务与数据库初始化

本地测试默认连接 `127.0.0.1:55432/youju` 和 `127.0.0.1:56379/0`。可通过 `YOUJU_TEST_DATABASE_URL`、`YOUJU_TEST_REDIS_URL` 指向独立测试服务。本机便携服务和数据可放在已忽略的 `.integration/`，由本地环境维护。

迁移由 owner `youju` 执行，应用和测试由非 superuser、NOBYPASSRLS 的 `youju_app` 执行。原生实例先创建数据库和扩展，再按 `.github/workflows/ci.yml` 的 `Prepare database` 步骤创建受限角色、设置默认权限、执行迁移并授予现有表权限。`REFERENCES` 不可省略：运行时分表的外键需要它。密码使用本地配置，不复制 CI 的示例密码到生产。

```bash
# 以下 DATABASE_URL 仅对迁移命令生效；替换成 owner 的实际连接地址。
DATABASE_URL='<owner-dsn>' uv run alembic upgrade head
# 应用随后从 .env 读取 youju_app 的连接地址。
uv run uvicorn youju.api.app:app --reload
curl http://localhost:8000/health/ready
```

PowerShell 中可临时设置 `$env:DATABASE_URL` 执行迁移，完成后恢复原值；不要让应用继续使用 owner 连接。生产实例不得开启 trust 认证。

### 5.3 功能与质量验证

```bash
make check          # 编译、Ruff、格式、mypy
make test           # 真实 PG/Redis 回归与 85% 覆盖率门禁
make eval           # 80 题 / 4 库质量门禁
uv run python -m tests.eval.gate --degrade --enforce  # 必须 GATE_BLOCKED 并退出 1
uv run python -m scripts.demo_release --out reports/local-demo.json
```

无 Make/Bash 的环境使用 [PowerShell 演示步骤](docs/demo.md#在-powershell-复现)。演示必须分别展示正常回答、未完成回答拦截和更新失败后旧索引继续服务；替身协议验证与真实模型效果分开报告。冻结版本验证输出见 [回归记录](reports/verification/closeout-checks-v1.md)，固定实现与证据标签见演示手册。

### 5.4 生产验收边界

上线准备按 §6 验证矩阵核对已有证据，再执行 §8 中目标环境的监控、恢复、HA 与容量验收项。

### 5.5 容器部署与 CI

```bash
docker compose config -q                       # Compose >= 2.24
docker build -t youju:2.0 .
docker compose up -d --wait postgres redis
docker compose --profile tools run --rm migrate # owner 迁移，早于 app
docker compose up -d --no-build --wait app       # 预先配置生产模型、凭据与 CORS
docker compose ps
curl http://localhost:8000/health/ready
```

CI 的 `container-final` 依赖 `static`、`test` 通过，使用独立 Compose 项目和 `docker-compose.ci.yml`：构建镜像 → 依赖健康等待 → 迁移 → production app → 受限角色检查 → HTTP 摄取/问答/缓存/原件/run 回查 → 重启持久化 → 上传诊断 → 清理独立卷。`contract-model` 为确定性 HTTP 替身，验证范围见 §6。远端 Actions 以对应提交运行记录为准。

本地完整执行证据见 [容器记录](reports/verification/closeout-container-v1.md)。已有镜像时可用 `make container-verify` 复现基础链路；完整流程以工作流为准。

网络受限时可向构建命令添加镜像参数：`--build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ --build-arg UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ --build-arg PYPI_PACKAGES_MIRROR=https://mirrors.aliyun.com/pypi/packages`。wheel URL 重写只影响镜像内副本，不修改 `uv.lock`。

## 6. 验证与质量门禁

### 6.1 验证层级与版本口径

| 层级 | 入口 | 依赖 | 证明什么 | 不覆盖什么 |
|---|---|---|---|---|
| 单元（163 项） | `tests/unit/` | 确定性替身，无外部服务 | 门控、分差与顺序、五阶段校验、单位/关系/方向、是非题、主题词地板、模型 HTTP 契约与重试、配置、依赖边界、拒答归因 | 任意语义正确性、真实模型效果 |
| 适配器（33 项） | `tests/adapters/` | 真实 PG+pgvector、Redis | 受限角色/FORCE RLS、blob 与 bytea、动态分表/维度、父块 NULL 向量、子块匹配/父块返回、BM25/IDF、融合与排序、ANN 参数、模型身份、缓存限流 | 独立 ANN 图、跨区域或故障切换 |
| API（8 项） | `tests/api/` | TestClient + 真实存储依赖 | 200/201/401/404/413/429、OpenAPI、探针、原件下载与越权 404、trace/run 回查 | 真实推理容量、目标环境网络故障 |
| E2E（31 项，含 live） | `tests/e2e/` | 确定性模型端口 + 真实 PG/Redis；live 使用真实 Ollama | 8 个可追溯验收、缓存 4 例、文档生命周期 6 例、派生完成度 4 例、是非题 4 例及 golden set | 客户业务验收；常规命令用 `-m "not live"` 排除真实模型冒烟 |
| 回归门禁 | `tests/eval/gate.py` / `make eval` | `tests/support.py` 确定性 fake 模型 + 真实 PG/Redis | 固定合成集的检索/校验退化、删题/删库阻断 | 真实模型泛化、客户数据准确率 |
| 协议验证 | `.github/workflows/ci.yml`；`make container-verify` | 独立 Compose、`contract-model` HTTP 替身 | 镜像、0004 迁移、production HTTP、受限角色、重启持久化 | 真实推理效果、HA、完整灾备 |
| 真实模型抽检 | `tests/eval/report.py` / `make eval-report` | 真实模型、自写业务文档 | 逐题回答、误答/未完成/误拒、生成方式与延迟；输出 `reports/eval-v*.md` | 重复运行稳定性、总体模型准确率 |
| 裁判交叉验证 | `tests/eval/ragas_suite.py` / `make eval-ragas` | Ragas + 外部裁判端点 | 对引用忠诚度、上下文精确率与召回率交叉检查 | 常规 CI 门禁；NaN 状态见 §8 |
| 可选负载（1 项） | `tests/performance/` 中的 `tests/performance/test_load.py` → `tests/eval/load.py` / `make perf` | 真实 HTTP 部署 | 指定样本的冷查询、缓存命中、状态与时延预算 | 长稳、客户容量、稳定 p99；无地址时跳过 |

| 口径 | 当前分支实测 | 冻结版本历史证据 |
|---|---|---|
| 日期 / 版本 | 2026-11-18，含后续局部修复的工作分支 | `fb94e12`；测量日期按原始记录 |
| 收集数量 | **236 用例** | **214 用例** |
| 实测输出 | **234 passed / 1 skipped / 1 deselected** | **212 passed / 1 skipped / 1 deselected** |
| 覆盖率 | **93.48%** | **93.53%** |
| 模型与依赖 | 确定性替身 + 真实 PG/Redis | 确定性替身 + 真实 PG/Redis |
| 命令 / 证据 | 本地复跑命令：`uv run pytest tests -q -m "not live" --cov=youju --cov-report=term --cov-fail-under=85`；工作树未提交，此结果不作为固定归档证据；归档证据仅指右列冻结版本记录 | [冻结版本验证记录](reports/verification/closeout-checks-v1.md) |

上表覆盖率门槛为 85%。跳过项为未配置地址的可选负载，排除项为 live。2026-11-18 本地复跑；工作树含门控、父块嵌入、审计字段与文档修复，未提交。

### 6.2 确定性回归门禁

`tests/e2e/golden.py` 生成 **80 题 / 4 知识库 / 8 文档**（每题数值全局唯一）。`tests/eval/baseline.json`（version 2）锁定 7 个指标（容差 0.005）：

| 指标 | 基线 | 口径 |
|---|---|---|
| `recall_at_5` | `1.0000` | gold 片段落在 Top-5 的比例 |
| `ndcg_at_5` | `0.8947` | 按位次折损的排序质量 |
| `lexical_hit_rate` | `1.0000` | 命中的 gold 片段里 BM25 通道真的贡献过的比例（记录 BM25 通道贡献） |
| `faithfulness` | `0.9375` | **独立复核**：只读公开响应里的「结论行 + [Sx]」，再用同一套校验器重算引用支撑/数字/属性绑定 |
| `citation_support_rate` | `0.9375` | 答案的每个引用都能在证据集中解析 |
| `hallucination_rate` | `0.0000` | 出现证据之外数字的比例（越低越好） |
| `abstention_precision` | `1.0000` | 库外问题被正确拒答的比例 |

冻结正反门禁证据分别为 `reports/verification/closeout-eval-v1.json` 与 `reports/verification/closeout-degraded-v1.json`，测量日期按文件元数据；当前分支门禁复跑日期见 §6.1。**指标退化、删用例或删知识库**均阻断。`--degrade` 将查询换成无关扰动走真实检索链路：Recall `0.7344`、nDCG `0.4438`、`lexical_hit_rate` / `faithfulness` / `citation_support` 全 `0`，输出 `GATE_BLOCKED` 并 exit 1。


历史检索摘要保留如下。原摘要未记录测量日期和模型提交，待补齐元数据后再作正式对比；入口为 `tests/eval/gate.py`，使用固定合成集与确定性替身。

| 历史对比 | 原记录数字 | 证据状态 |
|---|---|---|
| BM25 与父子检索共同调整 | nDCG@5 `0.7157 → 0.8947`，Recall@5 `0.9219 → 1.0` | 原 README 历史摘要；原摘要未附独立消融与同期输出路径 |
| 确定性改写替身去掉“是多少”等尾词 | nDCG@5 `0.8947 → 0.9539`，faithfulness `0.9375 → 0.9531`；Recall 为 1.0 | 原 README 历史摘要；原摘要未附同期输出路径；真实改写模型收益待复测 |
| 排序稳定性修复前 | 同题两次 faithfulness `60/64 ↔ 61/64` | 原 README 历史摘要；原摘要未附同期逐次输出路径 |

### 6.3 历史效果与负载抽检

| 类型 / 日期 | 样本、模型与环境 | 实测结果 | 证据 | 不覆盖什么 |
|---|---|---|---|---|
| 真实模型抽检 / 2026-11-15 | 20 题（15 可答、5 不可答），5 篇自写文档；Ollama `qwen3:4b` + `qwen3-embedding:0.6b`；本机，该次未记录硬件卸载状态 | 可答题正确完成 13/15，2 条未完成被拒；误答 0、其他误拒 0，不可答题拒答 5/5；成功回答 13 条均为 grounded、规则判定 13/13；p50/p95 29.8 s / 56.8 s | `reports/samples/eval-v1-qwen3-4b.md`；`reports/samples/eval-v1-qwen3-4b.json`，固定实现 `b1ac78e` | 成功子集以外的模型能力、客户语料泛化、CPU/GPU 归因、在线时延承诺 |
| HTTP 负载抽检 / 2026-11-16 | 单文档/两问题，闭环并发 1 / 2，各 4 次冷请求和 4 次热请求，共 16 次计时；Docker production、两个 uvicorn worker、真实 OpenAI-compatible；同上 chat/embedding，两模型 100% GPU offload，RTX 3060 Laptop 6 GiB | 冷 p95 31.295 / 78.398 秒，热 p95 0.0757 / 0.0399 秒；HTTP 错误 0，简单取值正确 16/16；并发 2 的 cold p95 精确值为 78.3981 秒，warm 缓存吞吐为 55.0083 RPS | `reports/verification/load-v1.json`；`reports/verification/load-v1.md` | 上传与预热耗时、长稳、客户容量、50 QPS 或稳定 p99；宿主机另有测试服务，跨机器比较需重新测量 |
| Ragas 通路抽检 / 2026-11-15 | 本地 Ollama 裁判；`qwen3:4b` 的 NLI 输出发生截断；原摘要未给当次样本数与完整输出路径 | 数据集构造、指标实例化与渲染跑通；`llm_context_precision_with_reference=1.0`；faithfulness/context_recall 为 NaN，工具 exit 3 | 执行入口 `tests/eval/ragas_suite.py`；当次结果为历史人工记录 | 裁判有效性与稳定得分；复测条件见 §8 |

报告工具启动时预检真实模型可用性，失败直接退出。逐题按 `must_contain` / `must_not_contain`、方向、数值和单位判定，记录 `grounded` / `extractive` / `abstained` 与 `degraded_reason`，按生成方式分组。校验失败后使用原文回答会标记 `extractive`；用例 `test_wrong_attribute_binding_falls_back_to_verbatim_evidence` 验证标签回写。

真实模型样例的两条未完成分别为增长方向不符、是否题只给相关事实；前者由 `check_request_coverage`、后者由 `check_answer_shape` 拦截。后者的证据 S1 含关键词但缺直接判定时，`reason` 提示按文档明确表述“未明确规定”。固定样例中的模型仍只回答天数，因此被判未完成；该出口的规则由单元和 E2E 覆盖。

负载工具分别测试未命中回答缓存的唯一问句与预热后的重复问句，记录样本数、吞吐、nearest-rank p50/p95/max、HTTP 错误、业务状态、缓存命中、grounded 和简单取值正确数。预热失败、预算超限、冷热缓存状态不符均以非 0 退出，拒答计为业务未成功。

独立部署（先将 API Key 放入环境变量，不写入命令历史或报告）：

```bash
export YOUJU_ENV_FILE=.env.example COMPOSE_PROJECT_NAME=youju-load
export YOUJU_HTTP_PORT=18001
# YOUJU_LOAD_API_KEY 必填；默认模型端点为宿主机 Ollama /v1，可用 YOUJU_LOAD_MODEL_URL/KEY 替换
# 已构建 youju:2.0 镜像；先迁移再启动 production app
docker compose -f docker-compose.yml -f docker-compose.load.yml up -d --wait postgres redis
docker compose -f docker-compose.yml -f docker-compose.load.yml --profile tools run --rm --no-deps migrate
docker compose -f docker-compose.yml -f docker-compose.load.yml up -d --wait app
uv run python -m tests.eval.load --base-url http://localhost:18001 \
  --deployment 'local Docker production; 2 workers' --model 'qwen3:4b + qwen3-embedding:0.6b' \
  --hardware '填写实际 CPU/GPU/RAM' --concurrency 1,2 --requests 4 \
  --max-p95 120 --output reports/verification/load-local.json
```

pytest 入口使用同一工具，须显式设置 `YOUJU_LOAD_BASE_URL`、`YOUJU_LOAD_API_KEY`、`YOUJU_LOAD_DEPLOYMENT`、`YOUJU_LOAD_MODEL`、`YOUJU_LOAD_HARDWARE`，然后 `make perf`。未设置地址时只跳过，不生成性能成绩。报告含数据与配置说明，不保存 API Key 或模型服务凭据。

CI 顺序：`static`（compileall 含 tests / ruff / mypy / 配置 / 密钥扫描）→ `test`（services 起 `pgvector/pgvector:pg16` + `redis:7-alpine`，建非超管 `youju_app`、迁移授权、`pytest --cov-fail-under=85`、评测门禁、劣化按预期阻断）→ `container-final`（完整容器化验证，见 §5.5）。命令：`make test` / `make eval` / `make eval-update`（基线变更须人工 review）/ `make eval-rewrite`（量化改写收益）/ `make eval-ragas`（可选，需裁判模型）/ `make perf`（性能测试，可选）。

**减负工具（按需运行，不进依赖）：**

```bash
uv tool run --from vulture vulture src/youju --min-confidence 60      # 死代码
uv tool run --from deptry deptry .                                   # 声明未用的依赖
uv tool run --from radon radon cc src/youju -s -nc                   # 圈复杂度
uv tool run --from pylint pylint --disable=all --enable=duplicate-code src/youju
```

这些工具可能误报 FastAPI 端点、Pydantic 字段、协议参数和延迟导入。删除前核对真实调用路径；不能仅凭静态工具结果删除运行时入口。测试侧复用 `tests/support.py` 的检索、索引与依赖装配函数，避免重复基础设施样板。

## 7. 兼容与迁移

当前 2.0 使用 PostgreSQL、Redis 和 `/v1/*` HTTP 契约，不提供旧 SQLite/MCP 数据库兼容、`/invoke`、`/stream` 或旧 `RAG_*` 配置。旧库不能直接作为当前存储使用，应从备份取出原始文件并重新导入；配置以 `.env.example` 为准。

升级当前 2.0 部署时先备份 PostgreSQL（含 `document_blobs`），使用 owner 执行 `uv run alembic upgrade head`，再启动受限角色应用。换嵌入模型无需为向量维度写 Alembic 迁移：运行时按模型/实际维度建新分表，准备完成后激活；不同向量空间不混用。API 为同步摄取，成功发布后新内容才可查询。

## 8. 已知限制、非目标与扩展

下表集中列出当前边界、重新评估的触发条件和下一步。扩展项均为待评估方案。

| 领域 | 当前边界 | 触发条件 | 下一步 |
|---|---|---|---|
| 规则校验 | 确定性引用、数值、关系与完成度规则覆盖有限，存在误拒和漏检；句式识别失败时跳过该类限制，相邻条款的真实语义相关性仍可能漏检 | 标注集出现稳定语义缺口 | 扩充规则与误拒集；评估 NLI 的额外模型调用、随机性和同源裁判偏差 |
| 否定与文档沉默 | 关系词覆盖不超过/不低于/至少/禁止/允许/超过/低于；并非所有、除非等复杂否定未覆盖。“未明确规定”仅检查召回证据 | 复杂否定或跨文档完整性成为验收要求 | 增加否定标注集及全库覆盖验证 |
| 断言粒度 | 任一断言失败可使整份回答拒答；当前只允许同片段内直接相关条款并列 | 需要保留部分有效结论 | 设计断言级校验与淘汰，评估信息保留率 |
| 词法与门控 | CJK 二元组无同义词表/拼写纠错，错字/同义/跨语言依赖 dense；覆盖率为启发式，改写措辞可能降低原问题覆盖率；时间/型号只在 top3 作字面匹配 | 换嵌入模型、启用精排、改 ef_search 或出现误拒 | 按语料分别标定相关信号、分差及词法覆盖率阈值，复测查询改写 |
| 精排 | 可选 HTTP 适配器及失败降级，TEI 未随 compose 部署；尚缺真实服务消融；存储先按 top_k 截断，rerank_candidates 配置可能大于可得父块数 | 需要验证精排收益 | 先修正候选池契约，再比较 nDCG、可答率、误答率和新增 p95 |
| RLS 与 ANN | 同模型/维度的租户与索引版本共享 HNSW 图；RLS 约束行可见性，索引版本过滤发生在 ANN 之后；当前以 ef_search（按候选数推导）与 pgvector 0.8 strict_order iterative_scan 补偿；relaxed_order 的候选顺序不按距离严格排序 | 高过滤选择性、租户倾斜或规模基准显示召回不稳 | 比较租户/索引版本分区或独立图，报告索引体积、建索引时间及运维成本 |
| 事务边界 | 增量发布与全量激活分别在事务内切换；解析、嵌入、建索引不在一个跨全生命周期事务内；失败可能残留 building 索引，缺少全重建快照锁 | 并发模型切换与摄取、building 残留增长 | 设计版本冲突检测/快照策略及失败索引清理，验证并发一致性 |
| 原件与版本 | 按内容哈希去重，并非任意同内容不同文件名的独立版本系统；原件与检索共享数据库资源 | 单件超过 20 MiB 默认上限、总量达到数百 GB（经验规划值），或需要跨区域/生命周期管理 | 基于容量实测调整上传限制，评估 BlobStore + S3；目标环境完成备份恢复验证 |
| 同步摄取与队列 | 无后台任务队列，成功发布后新内容可查，请求耗时受文档与模型影响 | 批量导入、削峰、持久化重试需求出现 | 评估 arq / worker / 任务状态端点 |
| 缓存 | 完整证据快照随证据文本占用内存，TTL 控制保留时间 | 内存或证据体积超预算 | 度量证据大小、命中与内存，调整 TTL/限额 |
| 生产运行与 HA | 当前未提供 HA 部署；OTLP 实际导出、监控采集、完整备份恢复/RTO/RPO、资源配额、模型容量和客户验收待完成 | 部署到目标生产环境 | 执行目标环境监控、故障切换、恢复与容量演练 |
| Ragas | 本地 qwen3:4b 裁判输出截断（IncompleteOutputException），faithfulness/context_recall 为 NaN，exit 3；版本要求 ragas>=0.4.4,<0.5，0.2/0.4.3 与 langchain-community 0.4 移除 chat_models.vertexai 的变更冲突 | 需要可用裁判得分 | 更换非思考或托管裁判，记录裁判身份、样本、原始输出；对比规则与裁判差异；Ragas 仅在 eval extra，src/ 导入由依赖边界测试约束 |
| 架构依赖 | traceability.py 与数据库/厂商解耦；pipeline.py 仍复用 adapters.models/adapters.parsers，retrieval.py 使用可观测组件 | 替换模型容器或解析适配器造成耦合阻碍 | 按 `tests/unit/test_dependency_boundary.py` 约束导入与运行时依赖：运行时依赖禁止 ragas/langchain/langchain_core/langgraph/datasets/pandas/numpy/scipy；src 导入禁止前述评测框架（numpy/scipy 未列入导入检查），并禁止 langgraph/arq/celery/rq/aioredis 等编排/队列导入。该测试不证明领域层完全依赖倒置 |
| 非目标 | 用户业务、交易支付、社交、地理检索、多 Agent、多轮持久会话、独立缓存平台、自研向量库/分布式检索引擎、模型微调、K8s Operator、多页前端 SPA、自由生成后补引用均不在当前范围；clarify 仅作用于当前请求 | 产品范围明确变更 | 单独立项评审，保持文档问答证据链职责 |

演示步骤、追问要点与简历表述见 [演示与面试手册](docs/demo.md)。
