# 有据 Youju 2.0｜企业制度与经营文档可核查问答

> 面向企业制度与经营文档的**可核查问答服务**：每条结论能翻回原文，派生数字能重算，答不出时说清缺什么。
>
> 边界：本项目聚焦文档问答的可核查性，规则校验不等于任意语义正确性的证明。项目范围与扩展边界见 §8。

**本文件是主说明文档**：产品、架构、部署与边界以这里为准；`reports/` 保存带日期的验证证据与评测样例。固定演示版本、复现步骤与面试叙事见 [演示与面试手册](docs/demo.md)，历史报告不代表每次提交都重新完成全部实测。

**当前阶段：简历与面试准备。** 完整准备版本固定为 `interview-2026-11-16`，原始演示保留 `demo-2026-11-16`；运行时实现基线为 `fb94e12`。仅修复影响已声明能力的明确缺陷，冻结范围、90 秒介绍与追问要点见演示手册。

| § | 内容 |
|---|---|
| 1 | 定位与保留的核心 |
| 2 | 架构、存储、多租户、模型后端 |
| 3 | 问答链路、检索实现、摄取与可观测 |
| 4 | 接口、调用示例、目录 |
| 5 | 部署与验证 |
| 6 | 测试与质量门禁 |
| 7 | 兼容与迁移 |
| 8 | 项目边界与扩展方案 |

## 1. 定位与保留的核心

### 业务定位

项目面向员工手册、差旅报销制度、经营简报、SLA 与合同评审等文档查询场景。用户不仅要得到答案，还要能核对答案依据；系统因此把引用回查、数值复算和未完成回答拦截作为业务承诺。这里的业务语料是项目自建样例，不代表客户已落地。

### 技术取舍

选择 PostgreSQL 同库保存原件、元数据与向量索引，以减少跨存储双写并支持事务发布，代价是文档存储与检索共享数据库资源；规模超过当前边界时，再评估原件外置或独立检索适配器。校验采用规则和代码复算，以保证结果可定位、可重放，代价是复杂语义覆盖有限，可能误拒。

2.0 重建了摄取、检索、生成校验与验证链路。1.x 的 SQLite 单文件、内存 BM25/IVF、MCP 双进程和零依赖约束不再沿用；保留并重写可溯源机制。主要变化：

- 零依赖（内存倒排 / 哈希向量 / 矩阵文件）→ PostgreSQL+pgvector、Redis、SQLAlchemy/Alembic、OTel、Prometheus。
- 词法只靠 `tsvector('simple')`（中文不分词）→ **BM25 倒排表 + 自建 CJK 二元组词表**，写读同源；dense 与词法两路召回后加权 RRF 融合（§3.2）。
- 整篇按固定长度切块 → **父子两级切块**：子块被匹配、父块被引用。
- SQLite 单写者、`--workers 1` → 接入层无状态，状态全部外置，可多副本。
- 本地 Ollama 硬编码成唯一后端 → `EmbeddingProvider` / `ChatProvider` 端口；Ollama 只是**调试适配器**，生产切 `openai-compatible` 指向推理网关，业务代码零改动。
- 无租户维度 → `tenant_id` 全表 + PostgreSQL RLS，数据库层强制隔离。
- 引用只到 chunk 预览 → 页码 / 字符区间 / 标题路径 / bbox 随块入库，`[S1]` 可回查到原件位置。
- 纯抽取式生成 → 受约束结构化生成（`response_format=json_object`），生成后仍过同一套校验；失败降级抽取式。
- 四层测试共 **214 用例**；固定合成语料的 **80 题 / 4 知识库回归集**用于退化保护，外加 Ragas 交叉验证与依赖边界测试（§6）。回归集数字不代表真实模型泛化或生产准确率。

### 核心机制

1. **证据门控**：分数 / 分差 / 时间 / 型号约束不满足就拒答，并给出具体原因与失败归因。
2. **五阶段引用校验**：引用格式 → 字符覆盖率支撑 → 事实级「属性↔数值」绑定（含**单位与关系词**）→ 派生数值重算（含**方向**）→ **请求完成度与问题形态**（问差值必须给差值；是非题必须给判定）。
3. **派生数值重算**：差值 / 百分比不在原文里，校验时从引用片段重新取左右两个值算一遍；字面匹配必然判错，这是「数字可复现」的关键。
4. **不变量**：非 `success` 不携带答案；每行至少一个 `[Sx]`；校验与答案来自同一条链路。

核心校验规则集中在 `src/youju/domain/traceability.py`；与数据库和模型厂商解耦，但 `pipeline.py` 仍复用适配器的模型容器、异常和切块函数。

### 明确不做

自研向量库、自研分布式检索引擎（倒排只是 PG 里的一张表，不自己做引擎）、后台任务队列（当前规模）、独立对象存储组件、K8s Operator、多页前端 SPA、模型微调、把生成答案交给模型自由发挥后再「事后补引用」；以及 §8 列出的业务扩展方向。这些都不增加可溯源价值（对象存储的回引条件见 §2.4）。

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

依赖倒置是设计方向，当前不是完全纯净的领域层：`pipeline.py` 仍导入 `adapters.models` 与 `adapters.parsers`，`retrieval.py` 使用可观测组件。`traceability.py` 的校验规则与数据库、模型厂商解耦；不要把运行时依赖边界测试描述为已强制禁止所有领域层适配器导入。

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

**为什么不是「先上 Qdrant / Elasticsearch」**：当前约束是「可溯源 + 多租户 + 事务一致」，不是「亿级向量高吞吐」。PG 单库把一致性问题消灭在事务里，运维面最小；`Store` 端口已把 `hybrid_search` 抽象出来，规模触发条件满足时换适配器即可。

| 触发条件 | 换什么 |
|---|---|
| 向量 > 1000 万、需要强 payload 过滤 | Qdrant（Filtered HNSW）替换 `hybrid_search` |
| 已有 ES 栈、需要 BM25 调参与高亮 | Elasticsearch / OpenSearch |
| > 1 亿、存算分离 | Milvus |

### 2.3 运行时维度自适应（按模型分表）

**不再有固定维度的 `chunks` 表。** `PostgresStore.ensure_chunk_table(model, actual_dim)` 在运行时做四件事（全程幂等，advisory lock 串行化）：

1. 表名 = `chunks_` + `sha256(f"{model}|{dim}")[:16]`（只含十六进制，SQL 插值前再正则校验）；
2. `CREATE TABLE IF NOT EXISTS`，列定义为该模型真实维度的 `vector(N)`，并建 HNSW / 作用域索引 / 叶子层级索引；缺列用 `ADD COLUMN IF NOT EXISTS` 自愈，老分表不用人工迁移；
3. `ENABLE + FORCE ROW LEVEL SECURITY` 与租户隔离策略（FORCE 保证 owner 也不能绕过）；
4. 把表名登记到全局元数据表 `chunk_tables`，并写进 `index_versions.chunk_table`。

`YOUJU_EMBEDDING_DIMENSIONS=0` 表示「以嵌入服务返回的维度为准」：`models.py` 只校验同批向量维度一致，不再与配置硬绑定；`IngestionPipeline` 用 `len(vectors[0])` 建索引版本，模型标签为 `backend:model`。

检索时按知识库的**激活索引版本**定位分表并校验查询向量维度：一致 → 正常混合检索；不一致 → 抛 `DimensionMismatch`，管线返回 `abstain` 且 `failure_type=dimension_mismatch`，reason 明确提示「切回该索引的模型，或用当前模型重建索引（会自动落到新分表）」，而不是 500。

这意味着**换嵌入模型不需要 Alembic 迁移**：新模型的索引自动落到新表，旧表与旧索引版本原样保留，激活指针原子切换即可；不同向量空间绝不混用，门控阈值仍按各自空间标定。

### 2.4 为什么没有 MinIO / S3

判断依据（联调前代码核对）：旧 `S3ObjectStore.get` **全仓零调用**，唯一写入发生在摄取时，既没有原件回取端点也没有重解析路径——一条只写不读的链路，却要额外维护一个容器、一组密钥、一次健康检查和 boto3 依赖。而可溯源所需的定位信息（原文文本 + `page_no` / `char_start` / `char_end` / `heading_path` / `bbox`）已经在 `chunks` 与 `evidence` 里。

现在的做法：`document_blobs(tenant_id, sha256, content bytea, size_bytes)`，`Store.save_document` 在**同一事务**里 upsert 原件与 `documents` 元数据，`sha256` 既是去重主键也是寻址键；该表启用 FORCE RLS，`GET /v1/documents/{id}/content` 回取原始字节并带 `X-Content-Sha256`。大值由 PostgreSQL TOAST 外置，备份/恢复只需一个 `pg_dump`；`/health/ready` 也从「PG / Redis / MinIO」收敛为「PG / Redis」。

代价与回引条件：`YOUJU_MAX_UPLOAD_BYTES`（默认 20 MiB）同时是单个原件上限。当原件总量超出单库承载（经验阈值：数百 GB）或需要跨区域分发、生命周期管理时，再新增 `BlobStore` 端口 + S3 适配器，领域层与 API 一行不动——这是有意的延后，不是遗漏。

### 2.5 多租户与权限

- 所有业务表带 `tenant_id`；`knowledge_bases / documents / document_blobs / index_versions / chunks / runs / audit_log` 启用 **RLS**，策略为 `tenant_id = current_setting('app.tenant_id', true)::uuid`。
- 每个事务通过 `SELECT set_config('app.tenant_id', :tid, true)` 注入租户上下文（`PostgresStore.tenant_session`）。忘了加 WHERE 也读不到别人的数据。
- **应用角色不能是 superuser**：superuser 会绕过 RLS（即使 `FORCE`），`FORCE` 只约束 owner。所以角色拆成两个：`youju`（owner，只跑迁移）与 `youju_app`（非 superuser、`NOBYPASSRLS`，应用读写）。`youju_app` 需要 `CREATE ON SCHEMA public` 是因为运行时要建 `chunks_<hash>` 动态分表，另外需要 `REFERENCES` 让分表外键能引用迁移建的表。
- **部署姿势是配置的一部分，不只是文档**：`docker-compose.yml` 的 `app` 用 `youju_app`，迁移单独一个 `migrate` 服务（`profiles: ["tools"]`，用 owner），`docker/postgres-init.sh` 首次初始化时创建受限角色与默认授权。`tests/adapters/test_postgres_store.py` 有断言守住这条：当前角色必须是 `youju_app`、`rolsuper=false`、`rolbypassrls=false`、未设租户上下文时 `COUNT(*) = 0`。
- **密码只有一个来源**：`docker-compose.yml` 里 `postgres` 的 `POSTGRES_PASSWORD`、受限角色的 `YOUJU_APP_PASSWORD`、`app` 与 `migrate` 的 DSN 全部取 `${YOUJU_DB_PASSWORD}`。初始化脚本 `docker/postgres-init.sh` 用环境变量建角色（幂等），不再硬编码密码——否则改了环境变量，全新部署会认证失败。
- **已有数据卷要手动跑一次角色升级**（`docker-entrypoint-initdb.d` 只在数据目录为空时执行）：

  ```bash
  docker compose exec -e YOUJU_APP_PASSWORD="$YOUJU_DB_PASSWORD" postgres \
    sh /docker-entrypoint-initdb.d/10-app-role.sh
  ```
- 现场演示跨租户隔离（本机原生服务，两个租户各持一把 Key）：

  ```bash
  # 1) 租户 A 上传文档；租户 B 用 A 的 document_id 取原件 → 404（不是 403，不泄露存在性）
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

生产模式启动校验会**拒绝** `model_backend=ollama`——它不是生产后端。所有调用共用 `httpx.AsyncClient`，带超时、重试退避与维度/条数强校验。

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

两条容易出错的边界（联调实测发现并修复）：

- 模型按契约返回 `{"claims": []}` 是**明确判定证据不足**，直接拒答（`ModelAbstained`），不能降级成「从证据里抄一句」——否则库外问题会被误答；只有模型调用失败或输出格式非法（`GenerationError` / `ModelError`）才降级抽取式。
- 事实级「属性↔数值绑定」必须按**连续词**抽取数字前的属性（如「营业收入」），按单字切分会放过「毛利率为 100 万元」这类张冠李戴。

**第三个边界（2026-11-15 补）：通过引用校验 ≠ 回答了问题。** 两行都被引用支撑、校验全过，用户却没拿到答案，有两种形态，各有一道闸：

| 问法 | 只交相关事实的表现 | 运行时判定 |
|---|---|---|
| 「增长多少 / 相差 / 增长率」 | 只返回两期原文，没算差值 | `check_request_coverage`：必须给出对应类型的派生结论，且**方向**与问法一致（问增长算出负数 → 未完成） |
| 「可以…吗 / 是否 / 能否」 | 问「能否结转」却答「有 5 天年假」 | `check_answer_shape`：答案必须含判定词（可以/不可以/需要/不需要/允许/禁止/有效/无效…） |

两者都归 `incomplete_answer`（**不是** `verification_failed`）：前者是「没答到点上」，后者是「引用了不存在的东西」，处置方式不同。`check_answer_shape` 还带一道**主题地板**：答案有 ≥12 个汉字却一个问题里的内容词都不出现，说明答的是另一件事（`key_terms` 与检索共用 `tokenize`，同一份切分口径）。少于 12 字不做这个检查——「不可以」「需要」这类直接判定本来就不重复问题里的名词，要求它们包含关键名词只会制造误拒。

**是非题有三种合法答复，第四种才拒**：

| 答复形态 | 例子 | 判定 |
|---|---|---|
| 给判定 | 「年假不得结转至下一年」 | ✅ 通过 |
| 明说文档没规定 | 「文档未明确规定能否结转」 | ✅ 通过，**但要求被引用的证据里确实没有规定**（强情态动词或任何「不 + 动词」都算规定），否则就是拿它当挡箭牌 |
| 短答案 / 普通事实题 | 「不可以。」「上限 600 元」 | ✅ 豁免（`< 12` 汉字不做主题覆盖） |
| 只陈述同一条款的相关事实 | 问「能否结转」答「有 5 天年假」 | ❌ `incomplete_answer` |

「明说没规定」这条走的是**覆盖率豁免**：它陈述的是文档的沉默，天然无法与原文做字面重合，所以跳过覆盖率校验，但引用仍必须有效、数值仍要逐条核对。

**为什么不「把相关条款全部返回」**（真实数据给出的答案）：那一次失败（问「年假能否结转」答「有 5 天年假」）的 `runs` 快照里，证据只有一条 133 字的父块，内容同时包含「5 天年假」「年假当年有效」「试用期三个月」「加班优先调休」——**同一节该有的条款本来就在同一条证据里**，`/v1/runs/{id}` 随时可查。问题不在「B 没返回」，而在「B 也不回答能否结转」：文档只写「当年有效」，没有任何一句说结转。把 A、B 一起返回，只会得到一个**看起来答了、实际仍没答**的结果——那比拒答更糟，因为用户不会再去看证据。

所以取舍是：**证据层始终全量返回父块（A、B、C 都在），断言层只允许「同一片段内与问题直接相关的条款并列」（提示词第 7 条，不整段照抄）**，并保留拒答时把「哪条证据提到了关键词、但没给判定」写进 `reason`。要让「无条件全返回」变划算，前提是**断言级淘汰**（逐条校验、剔除不成立的断言、保留其余），而现在是一条断言不成立就整盘拒答——多返回只会更容易被一条坏断言拖死，所以暂不做，写在这里作为已知取舍。

**为什么不做 NLI / 蕴含判断**（这是刻意的取舍，不是没做）：① 每个请求多一次模型调用，而这一轮的目标是收紧正确性、不是加组件；② 蕴含判定不可复现（同输入可能翻转），而校验结论要落 `runs` 快照、要能回放，门禁也要能复算；③ 裁判模型与被测模型同源时，NLI 会系统性地偏向自己那套说法。所以选择「问题问什么形态，断言就得是什么形态」的确定性判定：可单测、可解释、零额外调用。代价明确——只认句式稳定的问法，认不出来就不加限制（宁可少拦，不凭空拒答）；真正的语义相关性（例如「答了同一节的相邻条款」）仍然拦不住。

数值校验也从「数字出现在原文里」升级为**数值 + 单位 + 关系词**三件套：

| 情况 | 结果 |
|---|---|
| 答案 `160 万元`，引用 `1600000 元` | 通过（显式换算，货币按元归一） |
| 答案 `160 元`，引用 `160 万元` | 拒（同一串数字、不同量纲） |
| 答案 `32.5%`，引用 `32.5 个百分点` | 拒（百分比与百分点是两种量纲） |
| 答案 `1120`（省了单位），引用 `1120 万元` | 拒（单位无法确认，宁可不放行） |
| 答案 `不超过 600 元`，引用 `不低于 600 元` | 拒（关系词相反；`最多` 与 `不超过` 视为同类，不误杀） |
| 答案 `1160 万元`，引用 `160 万元` | 拒（完整数字边界，不做子串匹配） |

关系词只覆盖 `不超过 / 不低于 / 至少 / 禁止 / 允许 / 超过 / 低于` 这几类句式稳定的明确关系，**不假装做语义否定**——「并非所有」「除非」这类没有覆盖，写进限制清单。

`derived_spec` 显式标记哪些行是算出来的：`{"kind":"delta","left_citation":"S1","right_citation":"S2","left_value":"100","right_value":"90"}`。校验器会确认左右取值确实存在于对应引用片段，再重算 `100-90=10` 并比对答案里的数——**不做字面匹配**。

每次问答落 `runs` 表并写 `audit_log`，`X-Trace-Id` 贯穿日志、OTel span 与运行记录，`/v1/runs/{id}` 可完整重放。

**缓存命中也要「可溯源」**（三处曾经都是窟窿，现在有用例守着）：

| 曾经 | 现在 |
|---|---|
| 命中返回 `evidence=()`，只有一个答案 | 缓存里存**完整证据快照**，命中后还原成同样的 `evidence[]`（引用、页码、字符区间、分层分数都在） |
| 命中返回上一次的 `run_id`，回放看到的是别人的记录 | 命中照样落一条 `runs`（`usage.cache=hit`）+ `audit_log`，`run_id` 与 `trace_id` 属于本次请求，延迟按实测记录 |
| 文档更新后旧答案继续命中（增量导入不换索引版本） | 缓存键带**内容指纹** `索引版本:内容代数`；每次块写入 +1，同名文档更新还会替换旧行与旧倒排 |

缓存键带**整条链路的配置摘要**（`answer_fingerprint`）：嵌入模型、chat 模型、`top_k` / 候选数 / RRF 与 BM25 参数、精排开关与候选数、改写开关、门控阈值、校验覆盖率阈值、派生容差，外加**提示词本身的摘要**（直接对 `SYSTEM_PROMPT` 取 sha256）。

少一项就是一个坑：只带嵌入模型和 `top_k` 时，把校验阈值调高、换 chat 模型、开关精排或改写，旧缓存仍会命中「成功」，甚至被记成新模型的产出。提示词进指纹是同一道理——改提示词却忘了清缓存，等于用旧行为解释新配置。用例 `test_cache_key_covers_chat_model_and_verifier_threshold` 守着这条。

**嵌入模型身份也要校验，不能只看维度。** 两个 1024 维模型（`qwen3-embedding:0.6b` 与另一个 1024 维模型）产出的向量落在完全不同的空间，余弦相似度没有意义，而门控阈值正是按余弦标定的——混用等于让「答 / 拒答」判定随机化。检索前比对 `index_versions.embedding_model` 与当前配置，不一致直接 `abstain` + `failure_type=model_mismatch`（先比模型再比维度，否则报错会误导排查）。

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
                     门控：按检索最终顺序 + gate_score（精排 sigmoid 优先，否则余弦）
```

**六个决定，都是踩过坑之后选的：**

1. **词法不用 `tsvector`，自己做 BM25。** Postgres 的 `simple` 配置把一串汉字当一个词元，`to_tsvector('simple','营业收入')` 与「营业收入同比增长」是**两个互不相干的词**——中文语料下这一路等于整串字面匹配。现在词表由 `domain/retrieval.tokenize` 在应用层切（CJK 二元组 + 拉丁词/数字），写入倒排（`chunk_postings`）与查询展开调用**同一个函数**，索引与查询不可能各说各话。
2. **df 按「单元」去重，不按子块计数。** N 是检索单元（父块/单级块）数；若 df 按子块统计会出现 `df > N`，于是 `ln(1+(N−df+0.5)/(df+0.5))` 变负、BM25 分数整体翻转。这个错误被契约用例（「查询词与原文措辞不同也必须命中」）当场抓住，也是全表排序失真的根因。
3. **父子检索：子块被匹配，父块被引用。** 子块短、主题集中，向量与 BM25 都更准；父块上下文完整，模型不至于只看到半句话。代价是存储翻倍，收益是召回与作答同时变好（nDCG@5 `0.7157 → 0.8947`、Recall@5 `0.9219 → 1.0`，主要由这一点与 BM25 共同贡献）。父块不写倒排、只做上下文；子块的 `parent_id` 指向父块，检索时用 `COALESCE(parent_id, id)` 统一成「单元」，单级块数据也能走同一条 SQL。
4. **RRF 在应用层做，SQL 只按通道取前 N 名。** 融合是纯函数，能被单元测试钉死「谁排第一」；在 SQL 里拼多路加权融合既难读也难测。
5. **精排分数必须归一。** TEI/bge-reranker 回的是 logits（大致 ±10），与余弦不同量纲，直接套 `0.20` 阈值等于瞎猜；适配器统一 sigmoid 归一到 `(0,1)`，门控阈值才有可解释的基线（换 reranker 仍要重标定——归一化只解决量纲，不解决分布）。
6. **门控不再按 `dense_score` 重排。** 旧实现把 RRF 与精排的排序丢掉：纯词法命中的片段 `dense_score = 0`，一重排就被判低分拒答。现在排序权归检索，门控只做判定，分数取 `gate_score`（精排优先，否则余弦），并在原因里写清用的是哪个信号。

**可复现性也是检索质量的一部分。** 同一查询连跑两次必须给出同样的名次，否则评测门禁就是在测噪声。三处加固：块 id 由「文档 + 序号 + 文本」推导（不用随机 uuid）；通道内同分按 `MIN(文本)` 决定性打破；BM25 分数先 `ROUND(…,6)` 再排名（`SUM` 的浮点累加顺序随堆内物理顺序变化，同分项会因 1e-9 差异互换名次）。加固前实测同一条用例在两次运行间 `faithfulness` 会 60/64 ↔ 61/64 抖动。

**多租户共享 HNSW 图的代价（明确写出来）：** 分表按「模型 + 维度」建，图里混着所有租户、所有索引版本的向量，`WHERE index_version_id = ...` 是**后过滤**——图越大、被过滤掉的邻居越多，候选越不稳。当前用 `hnsw.ef_search`（按候选数自动推导）+ pgvector 0.8 的 `iterative_scan = strict_order` 兜住（`relaxed_order` 会返回未按距离排序的邻居，反而更不稳）；规模上来后应按租户/索引版本物理隔离（分区或独立 collection）。

参数见 `.env.example`：`RETRIEVE_TOP_K=8`、`RETRIEVE_CANDIDATES=40`、`RRF_K=60`、`RRF_WEIGHT_DENSE/_LEXICAL=1.0`、`BM25_K1=1.2`、`BM25_B=0.75`、`RERANK_CANDIDATES=30`、`HNSW_EF_SEARCH=0`（自动）。

**查询改写默认关闭，开关由数据决定**：打开会多一次模型调用（固定开销 + 更长尾延迟），收益必须用同一套评测量化——`make eval` 与 `make eval-rewrite` 对比后再决定。现有夹具下测到的方向是正的：nDCG@5 `0.8947 → 0.9539`、faithfulness `0.9375 → 0.9531`（Recall 已是 1.0 无空间）。但那是**确定性假改写**（去掉「是多少」这类疑问尾巴）跑出来的，只证明链路接得通、信号有用，真实模型值不值得开还得用同一个命令复测——所以默认仍然是关。

改写失败只记日志、退回原问句，绝不阻断作答。

已知限制（改动检索时优先处理）：

- 词法是二元组：错别字、同义词、跨语言靠 dense 兜；没有同义词表与拼写纠错。
- 门控阈值 `0.20 / 0.10` 按余弦标定；换嵌入模型、开精排、改 `ef_search` 都要重新标定。
- 时间 / 型号约束仍是字面子串匹配（只查 top3 证据文本），写法略变就会误拒。
- rerank 依赖外部 TEI 服务（compose 未内置），未配置时门控退化为余弦。
- Redis 缓存命中时直接返回答案且 `evidence=()`，引用细节只能凭 `run_id` 回放。

### 3.3 文档摄取

```text
① 准备（不碰已有索引）  原件 → document_blobs + documents(status=pending)
                        → 解析 → 父块/子块切分 → 批量嵌入
② 发布（单事务）        旧同名版本 superseded（不删行）→ 写新块/倒排
                        → 新文档 ready → 重算统计 → 内容代数 +1
```

- 内置解析器：纯文本 / Markdown / PDF(pypdf 按页) / DOCX / HTML；扫描件明确报错。
- **切块是两级**：`parent_target_chars`（默认 1600）切父块，父块内按句界再切 `child_target_chars`（默认 400）的子块。子块进向量与倒排，父块只做返回上下文；`level` / `parent_id` 落库，`parent_target_chars=0` 可退回单级块。父块窗口的边界优先落在换行 / 句号 / 分号上，子块按需重叠（`chunk_overlap_chars`）。
- 倒排与块同事务写入（`chunk_postings`：`(chunk, term) → tf`），删除按 `document_id` 一起清；`index_versions.unit_count / avg_unit_tokens` 每次写入后重算，BM25 的 N 与 avgdl 因此永远与数据一致。
- 企业脏文档接 `YOUJU_PARSER_URL`（Docling / MinerU），返回带 bbox 的结构化块，不改任何上层代码。
- 索引版本化：先写 `building`，激活时把旧版本置 `inactive` 并更新知识库指针，全程单事务；失败不会留下半成品。
- **导入 = 同步增量优先**：同模型 / 同维度时 `publish_document_chunks` 只换这一份文档的块，其他文档与激活指针原样不动；首次导入或换嵌入模型才做「版本化全量重建」（从 `document_blobs` 取全部 ready 文档重新嵌入，整批写入新索引版本，**激活与本次文档晋升同事务**）。超过 7 天的 `inactive` 版本会被清理，动态分表外键 `ON DELETE CASCADE` 连带清块。
- **更新是「先准备、后发布」**：解析与嵌入都在数据库写之前完成，失败就回滚到「旧版本继续服务」。旧实现把「删旧文档/旧块/旧倒排」放在解析之前——一旦新文件解析失败或模型超时，会同时出现四个问题：旧索引已删、新内容未就绪、内容代数没动（缓存继续命中旧答案）、历史证据里的 `document_id` 回取不到原件。现在失败只会把这次上传标成 `failed`，HTTP 返回 **503**（不是 400，也不是静默成功），响应里明确写「旧版本仍在服务」。
- **文档状态机**：`pending`（准备中）→ `ready`（参与检索与重建）→ `superseded`（被同名新版本替换）/ `failed`（准备失败）。`superseded` **只降级不删行**，原件 blob 也保留——已经出过的答案必须还能按 `document_id` 翻回原文，否则「可溯源」会随时间失效。
- **同名并发更新**用事务级 advisory lock（租户 + 知识库 + 文件名）串行化：第二个请求等第一个提交后再让位，最终只有一份 `ready`、没有重复块。`list_documents` 只取 `ready`，`pending` / `superseded` 不会被重建带进新索引。
- **没有后台任务队列**：摄取耗时随文档与模型变化，当前采用同步返回；成功发布后才承诺新版本可查；没有批量导入 / 削峰 / 重试需求时不引入 arq / worker / 任务状态端点。批量场景再评估。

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

成功响应里每行带 `[S1]`，`evidence[]` 含 `source.page_no / char_start / char_end`，以及分层分数 `dense_score`（余弦）/ `lexical_score`（BM25）/ `fused_score`（RRF）/ `rerank_score`（精排，未启用为 null）/ `gate_score`（门控实际用的信号）与 `level`（parent / flat）——审计时能一眼看出这条证据是被哪一路召回的；拒答响应带 `reason` 与 `failure_type`，`run_id` 可在 `/v1/runs/{id}` 回查。导入是**同步增量**的：返回 200 时原件与索引都已可用；文件类型不支持 → 400；模型/解析服务不可用 → **503**（旧版本仍在服务，响应里写明原因），响应含 `mode`（`incremental` / 换模型时的 `rebuild`）、`chunk_count`、`document_count`、`content_sha256` 与 `stored_bytes`。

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

本地测试默认连接 `127.0.0.1:55432/youju` 和 `127.0.0.1:56379/0`。可通过 `YOUJU_TEST_DATABASE_URL`、`YOUJU_TEST_REDIS_URL` 指向独立测试服务。本机便携服务和数据可放在已忽略的 `.integration/`，不作为仓库分发内容。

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

无 Make/Bash 的环境使用 [PowerShell 演示步骤](docs/demo.md#在-powershell-复现)。演示必须分别展示正常回答、未完成回答拦截和更新失败后旧索引继续服务；替身协议验证与真实模型效果分开报告。最终验证输出见 [回归记录](reports/verification/closeout-checks-2026-11-16.md)，固定实现与证据标签见演示手册。

### 5.4 生产验收边界

已有证据覆盖受限角色/RLS、原件回查、更新失败保留旧版、缓存与独立 run、容器 HTTP 及重启持久化。上线前仍需在目标环境验证实际 OTLP 导出、监控采集、备份恢复及 RTO/RPO、资源配额、真实模型容量与业务验收。这些是待执行的生产验收项，不能从本机协议测试推导为已完成。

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

CI 的 `container-final` 依赖 `static`、`test` 通过，使用独立 Compose 项目和 `docker-compose.ci.yml`：构建镜像 → 依赖健康等待 → 迁移 → production app → 受限角色检查 → HTTP 摄取/问答/缓存/原件/run 回查 → 重启持久化 → 上传诊断 → 清理独立卷。`contract-model` 是确定性 HTTP 替身，只验证部署协议，不代表真实推理效果。远端 Actions 的结果须以对应提交运行记录为准。

本地完整执行证据见 [容器记录](reports/verification/closeout-container-2026-11-16.md)。已有镜像时可用 `make container-verify` 复现基础链路；完整流程以工作流为准。

网络受限时可向构建命令添加镜像参数：`--build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ --build-arg UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ --build-arg PYPI_PACKAGES_MIRROR=https://mirrors.aliyun.com/pypi/packages`。wheel URL 重写只影响镜像内副本，不修改 `uv.lock`。

## 6. 测试与质量门禁

| 层 | 位置 | 用例 | 依赖 |
|---|---|---|---|
| 单元 | `tests/unit/` | 143 | 无外部依赖：门控五条路径（含「不重排」与「精排优先」）、五阶段校验（含单位/关系词绑定、请求完成度、问题形态）、派生 delta/percentage 重算与方向判定、**是非题三种答复（判定 / 明说没规定 / 拒答）、未明确规定护栏、关键词主题地板**、失败归因、受约束生成与 `ModelAbstained`、抽取式降级、解析与版面 bbox、**分词口径 / 加权 RRF / 改写收敛 / 精排重排与三条降级分支**、模型 HTTP 契约与重试、**依赖边界（运行时不许出现 ragas/langchain/langgraph）**、生产 fail-fast、门禁判定 |
| 适配器契约 | `tests/adapters/` | 31 | 真实 PG+pgvector / Redis：FORCE RLS（含 `document_blobs`、`chunk_postings`）、原件去重与 bytea 往返、按模型分表与 `vector(N)`、维度不匹配、增量索引、**BM25 中文命中与 IDF、父子层级与父块返回、多查询融合、排序可复现、块 id 内容推导、`ef_search`/`iterative_scan` 生效、同维不同模型拒绝、运行时角色非 superuser 且无 BYPASSRLS**、缓存限流 |
| API 契约 | `tests/api/` | 8 | TestClient + 真实依赖：200/201/401/404/413/429、OpenAPI、探针、原件下载响应头与越权 404、`X-Trace-Id` 与 run 回放 |
| E2E 回归 | `tests/e2e/` | 31 | 8 个可溯源验收用例 + **缓存契约 4 例（证据随响应返回 / run 归属本次请求 / 文档更新后失效 / 配置指纹覆盖 chat 与阈值）** + **文档生命周期 6 例（准备失败不留空窗、相同原件重传失败保留 ready、重建旧文档失败正确归因、历史原件可回取、同名并发发布）** + **派生完成度 4 例（只交原文判未完成 / 方向反判未完成 / 正确差值通过 / 百分比必须带 %）** + **是非题 4 例（只陈述相关事实判未完成 / 同义改写判定放行 / 文档沉默时允许说没规定 / 文档有规定时禁说没规定）** + 真实 Ollama `live` 冒烟 + 80 题 / 4 库 golden set |

| 可选负载 | `tests/performance/` | 1 | 外部真实 HTTP 部署；未指定地址时跳过，复用 `tests/eval/load.py` |

**共 214 用例：常规 212 条、可选 performance 1 条、live 1 条**。固定实现 `fb94e12` 的回归结果为 **212 passed / 1 skipped / 1 deselected，覆盖率 93.53%**（门槛 85%），输出见 `reports/verification/closeout-checks-2026-11-16.md`。另有固定合成语料 **80 题 / 4 知识库回归集**，其正向门禁通过、故意劣化会阻断；这不是大规模真实准确率。模型使用确定性端口（`tests/support.py`），PG/Redis 使用真实实例；CI 用 `-m "not live"` 排除真实模型用例。可选负载未指定地址时跳过，不计为通过的性能验收。

`tests/e2e/golden.py` 生成 **80 题 / 4 知识库 / 8 文档**（每题数值全局唯一）。`tests/eval/baseline.json`（version 2）锁定 7 个指标（容差 0.005）：

| 指标 | 基线 | 口径 |
|---|---|---|
| `recall_at_5` | `1.0000` | gold 片段落在 Top-5 的比例 |
| `ndcg_at_5` | `0.8947` | 按位次折损的排序质量 |
| `lexical_hit_rate` | `1.0000` | 命中的 gold 片段里 BM25 通道真的贡献过的比例（只涨 dense 不涨词法 = 倒排是摆设） |
| `faithfulness` | `0.9375` | **独立复核**：只读公开响应里的「结论行 + [Sx]」，再用同一套校验器重算引用支撑/数字/属性绑定 |
| `citation_support_rate` | `0.9375` | 答案的每个引用都能在证据集中解析 |
| `hallucination_rate` | `0.0000` | 出现证据之外数字的比例（越低越好） |
| `abstention_precision` | `1.0000` | 库外问题被正确拒答的比例 |

**指标退化、删用例或删知识库**都会阻断。`--degrade` 用真实链路劣化（查询换无关扰动，不改数字）：Recall `0.7344`、nDCG `0.4438`、`lexical_hit_rate` / `faithfulness` / `citation_support` 全 `0`，输出 `GATE_BLOCKED` 并 exit 1。

**两套评测的分工（别混着说）**：

| 入口 | 模型 / 语料 | 用途 | 是否阻塞 CI |
|---|---|---|---|
| `make eval`（`tests/eval/gate.py`） | 确定性 fake 模型 + 模板语料 80 题 | 回归门禁：改坏了就红，指标可复现 | ✅ |
| `make eval-report`（`tests/eval/report.py`） | **真实模型 + 自写业务文档 20 题**，产 `reports/eval-*.md` | 效果抽检：正确 / 误答 / 误拒 / 越界作答逐题留痕，失败案例带 `run_id` 可回放 | ❌ |
| `make eval-ragas`（`tests/eval/ragas_suite.py`） | 裁判模型（需自备端点） | 用外部框架交叉验证忠诚度 | ❌ |

报告工具的判定是**规则式**（答案须包含预期片段、不可答题须拒答），既不引裁判模型、也不把「抽取式兜底」算成模型成绩——`report.py` 启动时先预检模型可用性，不可用就直接退出，避免报告变成「兜底路径的成绩单」。语料是自写的中文业务文档（员工手册 / 差旅报销 / 财务简报 / SLA / 合同评审），**不是客户数据**，因此只能说明「在这个小语料上表现如何」，不能当成业务效果。

报告现在逐题记录**生成方式**（`grounded` / `extractive` / `abstained`）与降级原因，并分组统计——`extractive` 是「模型调用失败后抄原文」，把它算进模型成绩是自欺欺人。判定也加严了：派生题要求**方向 + 数值 + 单位**同时成立（只查 `160` 会让 `-160` 过关）。

最近一次真实模型抽检（20 题，`qwen3:4b` + `qwen3-embedding:0.6b`，本机运行）：15 道可答题正确完成 13 道，另外 2 道因未完成被系统拒答（问「增长多少」算出负数；问「能否结转」只答「有几天」），返回的答案中误答 0；5 道不可答题均拒答，p50/p95 29.8 s / 56.8 s。13 条成功回答均为 `grounded`，本次规则判定 13/13 正确；这是经过检索、门控及运行时校验筛选后的子集，不能代表生成模型整体能力。报告中的「误拒 0」仅指未归入「未完成」的其他拒答，不表示可答题没有被拒答。**该次未保留同期硬件卸载观测，不能据此断言 CPU/GPU 方式，也不能当在线低延迟服务宣传。** 固定版本的逐题样例见 `reports/samples/eval-2026-11-15-qwen3-4b.md`，固定实现的回归与门禁输出见 `reports/verification/closeout-checks-2026-11-16.md`。

**正确率 ≠ 成功作答率。** 15 道可答题里 13 道完成、2 道未完成，正确数是 13；被拦住的这两例原本是误答，所以这是**可靠性提升，不是准确率提升**，不能写成「准确率 100%」。准确表述是：**将两类已知错误输出（属性错配、派生方向错误）转为明确拒答，并保留证据与失败归因。**

**降级标签必须如实回写。** 模型输出未通过校验、改用抽取式回答时，运行时会把 `generation` 置为 `extractive` 并写入 `degraded_reason`；否则报告会把「抄原文」算成 `grounded`，`grounded-only` 统计随之失真。该修复由 `test_wrong_attribute_binding_falls_back_to_verbatim_evidence` 守住。

两例「未完成」的拒答原因都是**可执行的**，不是黑箱：

```text
问题问的是「是否/能否」，但答案只陈述了相关事实、没有给出判定（…）
（证据 S1 提到了相关关键词，但里面没有可直接引用的判定表述；
  若文档确实没规定，应明确写「未明确规定」而不是陈述相邻条款）
```

`qwen3:4b` 仍只答了天数、没有用「文档未明确规定」这条出口（所以仍判未完成）——出口本身由单测与 e2e 覆盖。**没有走出口就被拒答，比走出口说错要好。** 报告只做抽检、不做门禁；`gate.py` 才是「改坏了会红」的那道闸。

**忠诚度为什么有两套口径**：`faithfulness` 用确定性规则在 CI 里守（不花钱、不抖动），`make eval-ragas` 用 Ragas 的 `Faithfulness` / `LLMContextPrecisionWithReference` / `LLMContextRecall` 加裁判模型做交叉验证（需要 OpenAI 兼容端点）。两套对不上，说明其中一套有问题——这比只看一个数更可信。Ragas 只在 `eval` extra 里（`ragas>=0.4.4,<0.5`；0.2/0.4.3 会因 `langchain-community` 0.4 移除了 `chat_models.vertexai` 而导入失败），`src/` 导入它会被依赖边界测试挡下。

Ragas 通路的实测状态（2026-11-15）：

- 安装、数据集构造（`user_input / response / retrieved_contexts / reference`）、指标实例化、结果渲染全部跑通；`llm_context_precision_with_reference` 在本地 Ollama 裁判下给出 `1.0`。
- `faithfulness` / `context_recall` 在本地 `qwen3:4b` 裁判下**返回 NaN**：思考型小模型把输出预算耗在推理上，NLI 的 JSON 被截断（`IncompleteOutputException`）。此时工具**以退出码 3 明确失败**并提示换裁判，绝不把 NaN 当成「分数」——否则交叉验证就成了自欺欺人。
- 结论：这条链路是「人工评测」而不是门禁，裁判需要非思考模型或托管大模型；给出数字必须注明裁判是谁。

**真实模型 HTTP 负载抽检**：`tests/eval/load.py` 是唯一实现，`tests/performance/test_load.py` 只是可选 pytest 入口。先创建真实知识库并上传文档，再分别测唯一问句（未命中回答缓存）和已预热的重复问句。每阶段记录样本数、实际吞吐、nearest-rank p50/p95/max、HTTP 错误、业务状态、缓存命中、grounded 数量和简单取值正确数；超出预算、冷查询误命中缓存或热请求未命中时以非 0 退出。预热失败直接失败，拒答不算业务成功。

本机 2026-11-16：Docker production 模式 / 两个 uvicorn worker / 真实 OpenAI-compatible 端点 / qwen3:4b + qwen3-embedding:0.6b。实测两模型均为 **100% GPU offload（RTX 3060 Laptop 6 GiB）**，不可沿用旧报告的 CPU 假设。并发 1 / 2，各 4 次冷查询和 4 次热查询，共 16 次计时请求；冷 p95 为 31.295 / 78.398 秒，热 p95 为 0.0757 / 0.0399 秒，HTTP 错误 0、简单取值正确 16/16。原始结果见 `reports/verification/load-2026-11-16.json`。样本很小、单文档两问题、闭环发压，上传/预热不计时；这是**本机生产配置抽检，不是客户生产流量、长稳或容量认证**，不能宣传 50 QPS 或稳定 p99。宿主机同时有测试服务，结果也不用于跨机器性能比较。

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

CI 顺序：`static`（compileall 含 tests / ruff / mypy / 配置 / 密钥扫描）→ `test`（services 起 `pgvector/pgvector:pg16` + `redis:7-alpine`，建非超管 `youju_app`、迁移授权、`pytest --cov-fail-under=85`、评测门禁、劣化必须红）→ `container-final`（完整容器化验证，见 §5.5）。命令：`make test` / `make eval` / `make eval-update`（基线变更须人工 review）/ `make eval-rewrite`（量化改写收益）/ `make eval-ragas`（可选，需裁判模型）/ `make perf`（性能测试，可选）。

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

## 8. 项目边界与扩展方案

本项目提供单次知识库问答、强制引用/数值/完成度校验及 run 回查，不扩展用户业务、交易支付、社交、地理检索、多 Agent 编排或多轮会话。`clarify` 表示当前请求需要澄清，不是持久化会话。Redis 的结果缓存与限流属于基础能力，不扩展成独立缓存平台。

- **精排**：保留可选 HTTP 适配器及失败降级。尚无真实服务消融结果，不作为效果亮点；存储先按 top_k 截断，配置 `rerank_candidates=30` 不意味着会拿到 30 个父块。需要先修正候选池契约，再比较 nDCG、可答率、误答率和新增 p95。
- **HNSW 图隔离**：当前按模型/维度分表，同模型租户与索引版本共享图。RLS 保证行可见性，不保证物理图隔离；已有 ef_search/iterative_scan 补偿后过滤。只有高过滤选择性、租户倾斜与规模基准证明必要时，再比较租户分区或独立图，并报告索引体积、建索引时间与运维成本。

面试叙事与可采用的简历表述集中在 [演示与面试手册](docs/demo.md)，不将上述扩展方案写成已落地成果。
