# 项目演进记录

> 本文把此前分散在 `optimization/`（6 份）、`decisions/`（3 份）、`design/vector-store/`（5 份）里的
> 过程记录合并为一份，回答四个问题：**每步做了什么、为什么这么做、结果是多少、还剩什么没做。**
>
> 长期有效的设计说明不在这里，见 [README.md](README.md) 的导航。

## 0. 一句话概览

一个「可溯源知识库问答」项目，从双包（检索引擎 + ReAct 服务）起步，经过**企业级治理 → 生产化 → 加前沿模块 → 按简历规模裁剪 → 源码瘦身 → 工具链固化**六轮演进，
最终稳定在 **16,615 行源码 / 572 项测试 / 端到端 20 题全绿**，所有非功能能力（错误契约、可观测、并发、缓存、数据库、安全）都有对应实现与测试。

## 1. 演进时间线

| 阶段 | 做了什么 | 关键结果 |
|---|---|---|
| **S1 基线** | 双包结构成型：`packages/rag`（检索/门控/推理/校验）+ `packages/agent`（ReAct/MCP/API/CLI） | 893 项测试（RAG 564 / Agent 329），RAG 覆盖率 91%、Agent 83% |
| **S2 企业级治理** | 十维度差距清单 → P0/P1 逐项落地：异常分层与错误码、配置治理、会话 TTL、结构化日志、缓存、并发、数据库、算法、安全、文档 | 修复**混合检索信号清零**（RRF 被 dense 覆盖、rerank keyword 恒 0）；新增 197 项专项测试；RAG 511 / Agent 245 |
| **S3 生产化** | Docker 多阶段镜像 + compose、`runtime.py` 启动校验、`/health/live` `/health/ready` 分离、演示数据门禁、`ops.py` 跨平台门禁 | 生产配置不合格**拒绝启动**并一次列全；本机无 `make` 的坑被 `ops.py` 兜住 |
| **S4 加前沿模块** | `evaluation.py`（任务/执行/指标/汇总/回归对比）+ `memory.py`（写入/检索/更新/过期/维度隔离） | 新增 62 项测试；顺带把 `tenacity`、`json.raw_decode` 等自实现替换为标准库 |
| **S5 按简历规模裁剪** | 砍"第二套入口"：OpenAI 兼容层、内置 UI、RAG 独立 HTTP 面、ragas 脚手架、LLM 反思；演示库 4→2、用例 48→20 | 源码 18,398 → 17,385；测试 893 → 572；锁包 ~150 → 98 |
| **S6 源码瘦身 + 工具链** | 机器审计 17k 行是否有水分 → 删死代码与重复实现；引入 6 个减负工具并接入 CI | 17,385 → 16,615；覆盖率反升（RAG 85% / Agent 72%）；`make audit` 成为门禁 |
| **S7 产品化** | 定名「有据（Youju）」并确立定位（有依据才答）；新建单页界面（`web/index.html`，Operate 模式，纸墨视觉）；挂载 `/`、`/ui` 307 兼容、`/og.svg`；CLI/文档清除 `/v1`、四库等残留；显式化 agent 对 rag 的运行期依赖（doctor 检查 + 缺包可操作提示） | 界面静态检查 0 FAIL / 0 WARN；真实 SSE 链路验证通过（答案带 `[S1]`、`evidence.preview` 可展开） |

## 2. 关键变更清单

### 2.1 P0 · 正确性与安全底线

| 变更 | 问题 | 修法 |
|---|---|---|
| **混合检索信号清零**（最重要） | `_fuse_hits` 重建 `RetrievalHit` 时只传 `dense_score`/`rank`，丢掉 `bm25_score`/`fused_score`/`rerank_score`，RRF 排序被 dense 覆盖、`max_keyword` 恒 0，违反架构声明的"fused_score 是 RRF 分"不变量 | 完整保留全部信号字段；同一 chunk 多轮命中取各信号最优；有融合信号按 `fused_score` 降序、否则 `dense_score`；`chunk_id` 稳定 tie-break |
| **统一异常体系** | 429/409 死分支（`BudgetExceeded`/`SessionBusyError` 被转成别的异常，导致 429/409 永不触发）；`/v1/chat/completions` 错误恒返回 HTTP 200；`classify_error` 靠 `"DEEPSEEK_API_KEY" in message` 这类字符串匹配；未知异常把 `str(exc)` 原样回吐（含 URL/密钥） | `AgentError`/`RagError` 基类带 `code`/`http_status`/`public_message`；`classify_error` 改纯 `isinstance` 分类；未知识别 500 + 通用提示 + trace_id |
| **配置治理** | 导入期 `os.environ["CHAT_URL"] = ...` 伪造必需项绕过自身校验；`SESSION_TTL_SECONDS` 是死配置（`budget.py` 硬编码 3600）；`Settings.to_dict()` 明文导出 API Key | 删导入期 hack，必需项延迟到真正发请求时校验；死配置接入真实路径；密钥字段 `***REDACTED***` + `SecretStr` |
| **会话 TTL 与内存泄漏** | `MemoryStore.expire()`/`SqliteStore.expire()` 是空实现，匿名 session_id 无限生成 → 内存无界增长 | 实现 deadline 惰性淘汰 + `session_max_keys` LRU；Redis 客户端按 URL 缓存复用 |
| **上传/请求体防护** | `await file.read()` 无上限；仅按扩展名白名单，无 magic bytes、无页数上限、无控制字符清洗 | 流式分块累计越限即 413；PDF `%PDF-`、DOCX `PK\x03\x04` 嗅探；清洗 C0/C1、零宽、bidi 覆盖字符 |

### 2.2 P1 · 可观测、缓存、并发、数据库、算法

| 主题 | 落地 |
|---|---|
| 日志与追踪 | `ContextVar` trace_id 贯穿 + `X-Trace-Id` 响应头；level 分级；值级递归脱敏（`sk-`、Bearer、`?key=`） |
| 缓存 | 统一 `TTLCache`（OrderedDict + RLock，LRU + TTL 惰性淘汰）；修复 embedding 客户端每次查询新建导致**跨查询零命中**；查询结果缓存键纳入召回策略 |
| 并发 | httpx 单例双重检查锁 + lifespan 关闭；`asyncio.shield` 保证取消时 `release_lock` 一定执行；`/v1/*` 纳入全局并发闸门 |
| 数据库 | 线程本地长连接复用；`schema_migrations` 版本化迁移；新增 5 个覆盖索引；4 处 N+1 → 批量 IN；删除改为单事务 |
| 算法 | BM25 前向 Counter → **倒排 posting list**（O(N·Q) → O(Σ\|posting(t)\|)，64 项等价性测试证明分数逐位一致）；`argpartition` O(N) TopK；`heapq.nsmallest` |
| 安全 | `hmac.compare_digest` 常量时间比较；令牌桶限流；请求体上限；CORS 白名单；提示注入防护（XML 分隔 + sanitize + 严格 schema） |

### 2.3 新增能力（前沿方向）

| 模块 | 能力 | 关键设计 |
|---|---|---|
| `agent/evaluation.py` | 可配置任务、指标记录、结果汇总、回归对比 | 门禁**双判据**（逐用例无回归 + 整体通过率跌幅 ≤ 容差）——只看整体会漏掉"修好一条、坏了另一条"的等量替换 |
| `agent/memory.py` | 写入 / 检索 / 更新 / 过期清理 / 会话与任务维度隔离 | 隔离在**数据选择阶段**完成（先按 scope + owner 取候选再打分），内容相同也不会跨会话串味；upsert-by-key 防副本堆积 |
| `rag/vector_store.py` | `VectorIndex` 端口 + Exact / IVF 两种后端 | 一期一文件 `.npz`（禁用 pickle）；文件缺失静默回退精确扫描；`nprobe=nlist` 时与精确检索逐值一致 |
| `rag/query_rewrite.py` | 归一化 / 去疑问词 / 同义扩展 / 季度归一 / 并列拆分 | 五条**确定性**策略带标签、有上限、原文永不进 variants；不用 LLM 是因为第一跳上 LLM 会让延迟翻倍且评测不可复现 |
| `rag/chunking.py` | 父子分块（父块给上下文、子块给检索） | 复用同一套边界寻找逻辑（标题 > 段落 > 列表 > 句子 > 子句），两级切分偏好一致；子块区间 ⊂ 父块区间 |

## 3. 关键决策与代价

| 决策 | 结论 | 理由 | 代价（如实记） |
|---|---|---|---|
| 是否引入向量数据库 | **不引入**，做成可插拔索引层 | 实测瓶颈不在相似度计算：5 万 chunk 时余弦扫描 1.6 ms、JSON 解析 5 s（**ANN 只优化总耗时的 0.04%**）；改 BLOB 编码可得 86× 收益且零依赖 | 大语料（>1e6）仍走 exact；ANN 需后续接真实引擎（端口已对齐 FAISS/Qdrant 语义） |
| 按简历规模裁剪 | 砍第二套入口，保留一条链路 | 支持 OpenAI 协议/内置 UI 的信息量远低于"RRF 怎么定标、门控怎么拒答" | 覆盖率 RAG 91→83、Agent 83→70；CI 门槛同步下调并在文档写明这是口径变更 |
| 源码瘦身到 16.6k | 停在 16.6k | 机器审计证明**零复制粘贴冗余**（765 函数仅 1 组重复）、零死模块；有效代码仅 10,879 行（注释 22%） | 要继续减必须牺牲能力（三档清单见 §6.2） |
| 复杂度不设阻断 | radon 只报告 E 级 | `EvidenceGate.evaluate`(36) 是十几个判定分支串成的决策链，拆碎更难读 | 复杂度靠 review 把关，机器不拦 |
| MCP 进程边界 | 保留 | "知识库不可用"是可观测状态而非异常，且两包可独立部署 | 多一个子进程与 250 行客户端 |

## 4. 最终状态（可复现）

```bash
uv run pytest packages/rag/tests -q           # 423 passed
cd packages/agent && uv run pytest -q          # 149 passed
uv run ruff check . && uv run ruff format --check .   # 全绿，117 文件
uv run mypy packages/rag/src/evidence_reflective_rag packages/agent/src/text_react_agent  # 59 源文件 0 错误
uv run python scripts/ops.py audit             # 死代码/重复/依赖/分层 四项门禁
uv run python scripts/ops.py eval              # 20/20（路由/答案/引用/原因）
```

| 指标 | 数值 |
|---|---|
| 源码 | 16,615 行（RAG 9,4xx / Agent 7,2xx） |
| 有效代码占比 | 63%（docstring 18%、空行 16%、注释 4%） |
| 测试 | 572 项（RAG 423 / Agent 149） |
| 覆盖率 | RAG 85% / Agent 72% |
| 端到端评测 | 20/20（可答 16/16、拒答 4/4） |
| 依赖 | 锁包 ~104（运行时仅 pydantic / numpy / langgraph / mcp / 文档解析） |
| 门禁 | ruff · mypy · pytest(覆盖率) · 密钥扫描 · 配置校验 · deptry · vulture · duplicate-code · import-linter |

## 5. 遗留问题与已知边界

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| 1 | **端到端评测只跑了确定性嵌入那一遍** | 语义嵌入路径未在本机验证（Ollama 未启动，`WinError 10061`） | 启动 Ollama 后按 README 复跑第二遍 |
| 2 | Docker 镜像**未在 CI 实跑构建** | 本机无 Docker，`Dockerfile` 按 uv workspace 写但未经构建验证 | CI 加一个 `docker build` job（只 build 不 push） |
| 3 | `EvidenceGate.evaluate`(36) / `build_index`(33) 复杂度偏高 | 修改这两处的回归风险较高 | 保留为已知热点，改动时必须先补测试 |
| 4 | 单进程部署、SQLite 单写者 | 多 worker 需改用 redis/sqlite 会话后端；评测与 serve 共用同一库，**跑评测前先停 serve** | 已在 `usage.md` 写明；水平扩展需拆存储 |
| 5 | 没有分布式追踪 | 只有单机 `X-Trace-Id` 串联 | 跨进程需 OpenTelemetry（属新依赖，需审批） |
| 6 | `memory` 默认关闭（`MEMORY_ENABLED=false`） | 能力存在但默认不生效 | 按需开启，`enabled` 为默认安全值 |
| 7 | 大语料（>1e6 chunk）未做容量规划 | exact 扫描 + JSON 编码会成为瓶颈 | 按 §6.1 的触发条件启动存储层演进 |

## 6. 附录

### 6.1 未实施的方案：检索存储层（RSL）演进

**结论：技术可行，但现在不做。** 分场景判定：

| 场景 | 结论 |
|---|---|
| 个人/小团队本地部署（**当前定位**） | 不做——缓存命中后扫描 0.6 ms |
| 单机 10 万–100 万 chunk | 只做"接口抽象 + BLOB 编码"（零依赖，实测 86–98×） |
| 多进程/多机共享索引 | 做，优先嵌入式（FAISS/Chroma），别上独立服务 |
| 已有 PostgreSQL | 做 pgvector（同库同事务，一致性最简单） |

若未来启动，四阶段顺序不可颠倒：**端口抽象 → BLOB 编码 → 可选 ANN（默认关）→ 双写与对账**。
核心不变量：SQL 是唯一事实源、向量库只是派生索引、一个索引版本一个集合、激活前 count 校验、
`vector_backend=exact` 必须一键回退。最大风险不是性能而是**质量静默退化**——ANN 漏掉的 top-1
会翻转证据门控的"答/拒答"判定，而阈值是按精确余弦标定的，因此必须把 recall 与门控翻转率纳入回归门禁。

### 6.2 如果还要继续瘦身（三档，每档的代价）

| 档 | 还能减 | 代价 |
|---|---|---|
| 一 | ~600（config 改 pydantic-settings + mcp 样板）+ 测试 1,200 | 覆盖率降到约 80%/65% |
| 二 | ~1,500 | 必须删 `multihop`+区间比较（答不了"比上季增长多少"）、或 MCP、或 CLI |
| 三 | 到 ~8k | 七项能力全砍，项目退化为普通 RAG demo |

### 6.3 技能与工具引入记录

**技能（3 个）**：代码简化、重复代码自动重构、代码重构拆分。
**工具（6 个，全在 dev 依赖）**：vulture（死代码）、pylint `duplicate-code`（重复）、deptry（依赖）、
import-linter（分层契约）、radon（复杂度）、pyupgrade（语法）。

实测价值：pylint 抓到 `delta._item_for` 与 `multihop._find_value` 的五层嵌套循环重复（已合并为
`comparison.find_item`）；vulture 唯一告警是误报（`thread_local` 为对齐 redis-py 签名的兼容参数）；
deptry 在配好 workspace 规则后 **DEP002 = 0**（无"声明了不用"的依赖）。

**误报处理原则**：先 reporting → 看误报 → 调阈值 → 再把稳定的提升为阻断。每条 `ignore` 都写明理由。

### 6.4 面试相关材料

知识点↔模块映射与简历表述已独立成篇，见 [interview/](interview/knowledge-map.md)。
