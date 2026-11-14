# 03 · 面试高频知识点 ↔ 项目模块对应关系

> 这份文档回答一个问题：**「简历上写的知识点，在代码里到底在哪一行、为什么非用不可、
> 面试官追问时怎么展开」**。所有落点都指向本仓库真实文件，可直接 `grep` 验证。
>
> 配套阅读：[01 · 差距与方案](../history.md) · [02 · 关键变更说明](../history.md) ·
> [04 · 简历亮点与面试讲解](resume-highlights.md)

---

## 0. 一张图看懂：一次问答请求穿过的知识点

```text
客户端
  │  HTTP / SSE / OpenAI 兼容协议                ← 网络：HTTP 状态码语义、SSE 背压、keepalive
  ▼
[Agent] security.py  鉴权 / 令牌桶 / 体长限制     ← 安全：常量时间比较、限流算法
  │  middleware 生成 trace_id                    ← 并发：ContextVar 上下文传播
  ▼
[Agent] api.py  asyncio.Semaphore / 有界队列      ← 并发：信号量、生产者-消费者、背压
  ▼
[Agent] agent.py  ReAct 主循环                    ← 设计模式：策略 / 模板方法 / 注册表
  │  ├─ usage.py  ContextVar 用量记账             ← 并发：协程上下文隔离
  │  ├─ budget.py  TTL LRU + 会话锁               ← 缓存 + 并发：淘汰策略、取消安全
  │  ├─ tools.py   TTLCache(mtime 校验)           ← 缓存：失效策略、缓存一致性
  │  └─ errors.py  异常分层 + 稳定错误码          ← 工程化：错误契约、信息不泄露
  ▼  stdio MCP（进程间通信）                      ← 操作系统：管道、子进程、环境变量隔离
[RAG] graph.py  LangGraph 状态机
  │  ├─ retrieval.py  Dense + BM25 + RRF          ← 算法：倒排索引、argpartition、RRF 融合
  │  ├─ cache.py      embedding / 查询缓存        ← 缓存：LRU+TTL、击穿/雪崩、失效联动
  │  ├─ db.py         WAL / 迁移 / 线程本地连接   ← 数据库：事务、索引、连接池、N+1
  │  ├─ verifier.py   引用与数值确定性校验        ← 算法：字符串匹配、集合运算
  │  └─ observability.py  trace_id + 耗时         ← 可观测性：结构化日志、调用链
  ▼
答案 + [S1] 引用 + 可重算数值 + 失败归因
```

面试官问「你项目里用到了哪些知识点」时，不要背清单，**沿着这条链路讲一遍**，
每个点都能落到文件、能说出「不用会怎样」。

---

## 1. 数据结构与算法

| 知识点 | 落点模块 | 具体实现 / 为什么在这个场景用 | 面试追问与回答要点 |
|---|---|---|---|
| **倒排索引 posting list** | `packages/rag/src/evidence_reflective_rag/bm25.py` | 原实现是「每文档一个 `Counter`」的前向列表，`scores()` 遍历全部 N 个文档，复杂度 **O(N·Q)**。改为 `dict[term, list[(doc_id, tf)]]`，查询只遍历命中词的 posting list，复杂度 **O(Σ\|posting(t)\|)**。语料越大收益越明显 | 「一致性怎么保证？」IDF 公式 `ln(1+(N-df+0.5)/(df+0.5))`、长度归一化 `k1*(1-b+b*len/avg)` 完全不动，只改**访问路径**；用参数化测试与朴素参考实现逐值比对浮点分数与 `ranked_indices()` 顺序 |
| **TopK：`argpartition` 替代全量排序** | `retrieval.py` | 全量 `np.argsort(-scores, kind="stable")` 是 O(N log N)，但只需要 TopK。改为 `np.argpartition` **O(N)** 取候选，再对 K 个元素稳定排序；等价性由测试钉住 | 「为什么不直接用堆？」numpy 场景 `argpartition` 是 C 层 introselect，比 Python `heapq` 更快；`heapq.nsmallest` 用于纯 Python 的 RRF 融合路径 |
| **RRF（Reciprocal Rank Fusion）** | `retrieval.py::_hybrid_hits` | Dense 与 BM25 分数量纲不同（余弦 0~1 vs BM25 无上界），不能直接加权相加。RRF 只用**名次**：`Σ 1/(k + rank)`，k=60 抑制头部垄断 | 「k 怎么选？」k 越小越偏头部；本项目 k 可配（`RAG_RRF_K`），消融实验对比过命中率 |
| **哈希 / 内容寻址** | `rag/documents.py::content_sha256`、`rag/ingestion.py::ObjectStore` | 用 SHA-256 作对象存储键（`sha256[:2]/sha256` 分目录），天然去重、防篡改、避免单目录文件数过多；文件名与内容哈希解耦 | 「为什么分两级目录？」避免单目录 inode 线性查找退化；这是文件系统层面的常见优化 |
| **LRU + TTL 双策略** | `agent/src/text_react_agent/cache.py`、`rag/.../cache.py` | `OrderedDict` + `RLock`：`move_to_end` 实现 LRU，记录 deadline 实现 TTL，**惰性删除**（读时淘汰）避免后台线程 | 「为什么要两个策略？」TTL 保证数据新鲜度，LRU 保证内存有界；只做其中一个都会出问题（见 §3） |
| **bigram Jaccard 近重复** | `rag/answer.py`、`rag/verifier.py` | 中文无分词器时，字符 bigram 集合的 Jaccard 相似度用于答案句去重与引用支撑判定，阈值 0.85 | 可讲「为什么不用编辑距离」：O(mn) 太慢，集合 Jaccard O(m+n) 且对中文短句更稳健 |
| **字符串/数值解析与确定性重算** | `rag/comparison.py`、`rag/delta.py`、`rag/factcheck.py` | 从原文抽「属性 ↔ 数值」，差值和百分比由执行器从引用片段**重新计算**校验，不让模型算数 | 这是项目最核心的业务知识点：**把不确定性收敛到确定性执行器** |

---

## 2. 并发

| 知识点 | 落点模块 | 实现要点 | 面试追问 |
|---|---|---|---|
| **`contextvars.ContextVar` 协程隔离** | `agent/usage.py`（用量记账）、`agent/logger.py` + `rag/observability.py`（trace_id） | `ContextVar` 在每个 `asyncio.Task` 里有独立副本，比 `threading.local()` 更适合 async 场景；`set/reset(token)` 支持嵌套恢复 | 「和 ThreadLocal 区别？」ThreadLocal 按线程隔离，一个线程里并发跑多个协程会串账；ContextVar 按上下文隔离 |
| **`asyncio.Semaphore` 全局并发闸门** | `agent/api.py`、`agent/openai_compat.py` | 原来 `/v1/chat/completions` 直接调 `run_agent` **绕过**信号量，形成无上限 LLM 成本放大；改造后所有入口统一纳管 | 可讲「为什么不用线程池限流」：Semaphore 是协作式、可与 `async with` 组合、取消时自动释放 |
| **生产者-消费者 + 有界队列 + 背压** | `agent/api.py::stream`、`agent/openai_compat.py::_stream_agent` | `asyncio.Queue(maxsize=N)` + `wait_for(put, timeout)`；超时**丢非关键事件**但必须保留最终结果（用 `agent_task.result()` 兜底），keepalive 注释保活，断连 `cancel()` + `gather(return_exceptions=True)` | 「丢事件不会丢答案吗？」这正是原实现的 bug：OpenAI 流式只依赖队列里的 `final_answer`，被丢就返回空答案。改造加了任务结果兜底 |
| **`asyncio.shield` 与取消安全** | `agent/agent.py`（会话锁获取） | `await asyncio.to_thread(budget.acquire_lock)` 期间被取消时，工作线程仍会拿到锁但协程已进入不了 `try/finally` → **锁泄漏**。用 `shield` 包裹或补偿释放，保证 `release_lock` 一定执行 | 这是很能体现功力的点：**异步取消不是「立刻停」，跨线程边界尤其危险** |
| **双重检查锁（DCL）** | `agent/agent.py::get_http_client`、`rag/retrieval.py`（embedding client 复用） | `threading.Lock` + 两次判空，避免每次请求加锁，又保证单例只创建一次 | 「Python 里需要 volatile 吗？」GIL 保证引用的原子性，但**复合检查仍需锁**防止重复创建 |
| **`asyncio.to_thread` 卸载阻塞 IO** | `agent/agent.py`、`agent/tool_dispatch.py` | 同步文件/SQLite/锁操作统一卸载到默认 executor，避免阻塞事件循环 | 反面案例：`rag/ingestion.py::build_index` 声明 `async` 但整段同步 CPU/IO，**伪 async 照样卡死事件循环** |
| **跨进程通信** | `agent/mcp_client.py` ↔ `rag/mcp_server.py` | stdio MCP 管道；子进程用 `get_default_environment()` 白名单传环境变量，避免把 API Key 全量透传 | 可讲管道、stdin/stdout 帧、进程崩溃隔离 |

---

## 3. 缓存

| 知识点 | 落点模块 | 实现要点 | 面试追问 |
|---|---|---|---|
| **缓存三大问题** | `rag/cache.py`、`agent/cache.py` | **穿透**：空结果也短 TTL 缓存 / 参数校验前置；**击穿**：同 key 用锁或 `Future` 合并请求；**雪崩**：TTL 加随机抖动，避免同一时刻集体失效 | 「你的项目里怎么防雪崩？」TTL 抖动 + 惰性淘汰分散失效时点；不设统一固定过期时间 |
| **缓存粒度与键设计** | `rag/models.py::CachedEmbeddingClient`、`rag/retrieval.py` | 键含 `provider \| model \| sha256(text)`（改造后补齐 `base_url`/`dim`），查询结果键含 `index_id + query + top_k + 融合参数` | 「切换模型后旧向量怎么办？」键里带模型与维度，天然隔离；索引版本变化时 `invalidate_cache()` 联动失效 |
| **缓存失效联动** | `rag/retrieval.py::invalidate_cache`、`rag/ingestion.py` | 原实现 `invalidate_cache()` **没有任何生产调用点**；改造后在索引构建/激活时触发，避免长驻进程复用陈旧快照 | 可讲「缓存一致性」的三种策略：主动失效、TTL、版本号；本项目用「版本号（index_id）+ 主动失效」双保险 |
| **缓存为什么曾形同虚设** | `rag/retrieval.py:107` → `rag/models.py` | 缓存是 **client 实例字段**，而每次 `retrieve()` 都新建 client → 跨查询零命中。修复：按后端配置缓存 client 实例 | 这是很好的排查故事：**监控命中率为 0 → 定位对象生命周期错配 → 提升缓存层级** |
| **文件读缓存一致性** | `agent/tools.py` | 原 `@lru_cache(maxsize=32)` 无 TTL，外部改文件后读旧内容。改为 TTLCache，key 含 `(path, mtime_ns, size)`，写入时只失效对应 key 而非全量 `cache_clear()` | 「为什么不用 inotify？」跨平台成本高；mtime+size 是性价比最高的乐观校验 |
| **向量矩阵快照** | `rag/retrieval.py::_VectorSnapshot` | 把 SQLite 里的 JSON embedding 解析成**行归一化 float32 矩阵**缓存，检索从「每次解析全表」变成一次矩阵点积 | 可讲 float64→float32 的内存减半、`np.linalg.norm` 预归一化把余弦退化为点积 |

---

## 4. 数据库

| 知识点 | 落点模块 | 实现要点 | 面试追问 |
|---|---|---|---|
| **WAL 与写者串行化** | `rag/db.py` | `PRAGMA journal_mode=WAL`、`busy_timeout=30000`、`BEGIN IMMEDIATE` 抢写锁；读写并发，写仍单串 | 「为什么 SQLite 只能单写？」WAL 允许一写多读，但写事务仍需排他锁；本项目文档把「单写者」写成部署约束，代码层用 busy_timeout 兜住 |
| **连接管理** | `rag/db.py` | 原实现 `execute/fetch_*` **每次操作新建并关闭连接**，一次问答开关十余次。改为线程本地连接复用 + 显式 `close_all()` 生命周期钩子 | 「为什么不直接用连接池？」SQLite 连接不是线程安全，线程本地是最简单正确的复用模型；同时保留 `check_same_thread=False` 的兼容路径 |
| **B+ 树索引与覆盖索引** | `rag/db.py::SCHEMA` | 新增 `trace_events(run_id, stage)`、`runs(knowledge_base_id, created_at)`、`index_versions(knowledge_base_id, status, created_at)` | 「加索引的代价？」写放大 + 存储空间；按查询模式（按 run 查 trace、按 KB 查 runs）反推，不做无脑加索引 |
| **N+1 查询消除** | `rag/repositories.py` | `list_knowledge_bases` / `list_index_versions` / `replace_index_chunks` 原本对每个对象单独查询；改为单条 SQL 或批量 `IN (?)` | 「动态 IN 占位符会不会 SQL 注入？」占位符数量由代码生成、值全部参数化，SQL 文本不含用户输入 |
| **事务边界** | `rag/repositories.py::delete_knowledge_base` | 原来「查统计 → 查孤儿 → DELETE」跨多次独立连接，中途失败留脏数据；改为单个 `transaction()` 内原子完成 | 可讲 ACID 里的原子性、以及 `ON DELETE CASCADE` 外键级联的取舍 |
| **版本化迁移** | `rag/db.py::schema_migrations` | 原来只有「补两列」的幂等 `ALTER TABLE`；改为带版本号、只执行一次、记录 `applied_at` 的迁移框架 | 「为什么不用 Alembic？」项目只有 SQLite、迁移极少，自建 30 行框架比引入 ORM 依赖更合适 |
| **JSON 列与 schema 演进** | `rag/db.py::SCHEMA` | `embedding`/`source_json`/`config_json` 存 TEXT；`embedding_dim` 单独成列便于校验 | 可讲「什么时候该拆表」：需要按字段过滤/索引时才拆，纯读取的 payload 用 JSON 更灵活 |

---

## 5. 网络

| 知识点 | 落点模块 | 实现要点 | 面试追问 |
|---|---|---|---|
| **HTTP 状态码语义** | `agent/errors.py`、`agent/openai_compat.py` | 原来 `/v1/chat/completions` 所有错误 **HTTP 恒 200**，`type` 恒 `invalid_request_error`；改造后 400/401/409/429/502/503/504 各归其位 | 「为什么 SSE 里错误不能改状态码？」响应头已发出，只能在事件流里带 status；这是协议约束，要讲清楚两类接口差异 |
| **SSE 协议与背压** | `agent/api.py::stream` | `text/event-stream`、`Cache-Control: no-cache`、`X-Accel-Buffering: no-cache`、`: keep-alive` 注释、断连取消 | 「SSE 和 WebSocket 怎么选？」单向推送 + 复用 HTTP 基础设施选 SSE；需要双向/二进制才上 WebSocket |
| **连接池与优雅关闭** | `agent/agent.py::get_http_client` + `agent/api.py::lifespan` | `httpx.AsyncClient` 单例原本永不关闭；在 FastAPI lifespan 的 `finally` 里 `aclose()`，避免 FD 泄漏 | 可讲 keep-alive、连接复用对 TLS 握手成本的节省 |
| **CORS 与安全响应头** | `agent/security.py` | 仅显式配置白名单时挂载 `CORSMiddleware`；禁止 `*` 与 credentials 同用；`nosniff` / `X-Frame-Options` / `Referrer-Policy` | 「为什么默认不开 CORS？」本地单进程部署不需要跨域；宽松 CORS 是常见越权来源 |
| **超时 / 重试 / 熔断** | `agent/agent.py`（`tenacity`）、`errors.py` | 区分 ConnectError / Timeout / 401 / 429，重试只针对瞬态错误且受 `llm_max_retries` 限制 | 「原来有什么坑？」LLM 失败后把错误当 user 消息 `continue`，最多再跑 `max_steps` 次付费调用，成本放大且污染历史 |

---

## 6. 操作系统

| 知识点 | 落点模块 | 实现要点 | 面试追问 |
|---|---|---|---|
| **进程 / 线程 / 协程模型** | 全局 | 两进程（Agent + MCP 子进程）+ 线程池（`to_thread`）+ 事件循环；`--workers=1` 是硬约束 | 「为什么必须单 worker？」MCP 子进程与 SQLite 写者都是进程内状态，多 worker 会各自持有一份 |
| **文件描述符与资源生命周期** | `agent/api.py::lifespan`、`rag/main.py::lifespan` | httpx client、SQLite 连接、MCP 子进程统一在 lifespan `finally` 关闭 | 可讲「没有关闭钩子会怎样」：长驻进程 FD 泄漏、连接耗尽 |
| **文件系统与路径安全** | `agent/tools.py::safe_path`、`rag/documents.py::safe_filename` | `resolve()` + `is_relative_to()` 防符号链接逃逸；Windows 下额外处理盘符 / UNC 路径；`PurePath.name` 规范化上传文件名 | 「TOCTOU 怎么防？」`resolve()` 与 `open()` 之间仍有窗口；工程上用目录白名单 + 打开后 `fstat` 校验，或直接用 `dir_fd` 相对打开 |
| **环境变量与子进程隔离** | `agent/mcp_client.py` | 用 `get_default_environment()` 白名单而非 `os.environ` 全量透传，避免 API Key 泄漏给子进程 | 可讲 `fork/exec` 环境变量继承、最小权限原则 |
| **内存管理** | `agent/budget.py`、`rag/retrieval.py` | 默认内存后端的会话键原本无淘汰 → OOM；向量缓存用 `vector_cache_max_chunks` 限界、float32 矩阵减半 | 「怎么定位内存泄漏？」先看无界容器（dict/list）、再看缓存缺失淘汰、最后用 tracemalloc/objgraph |

---

## 7. 设计模式

| 模式 | 落点模块 | 说明 |
|---|---|---|
| **策略模式** | `rag/container.py` `evidence_gate_for(backend)`、`agent/budget.py` 三后端 | 同一接口按配置/后端切换实现；原本 `deterministic_gate` 与语义门控并存就是策略的实际应用 |
| **工厂 / 依赖注入容器** | `rag/container.py::Container`、`rag/models.py::embedding_client_for_index` | 纯手工 DI 按 6 步组装整条流水线；改造后补上 `close()` 生命周期 |
| **模板方法** | `agent/budget.py::_CounterBudget::consume` | 三个后端共享「自增 → 续期 → 超限抛错」骨架，后端只提供 redis-like 客户端 |
| **装饰器** | `rag/models.py::CachedEmbeddingClient`、`rag/observability.py::timed` | 在不改原接口的前提下叠加缓存与计时 |
| **适配器** | `agent/knowledge_backend.py`、`rag/mcp_server.py::_shape_result` | 把 MCP 返回折叠成 Agent 需要的稳定契约；把内部状态映射成对外 `status` |
| **注册表** | `agent/tools.py`、`agent/tool_dispatch.py` | 工具条目集中注册，提示词由注册表生成（单一事实来源） |
| **状态机 / 编排** | `rag/graph.py`（LangGraph `StateGraph`） | `retrieve → gate → generation/reflection → verification → finalize` |
| **观察者（事件）** | `agent/agent.py::on_event` + `api.py` SSE 队列 | Agent 只发事件，传输层决定怎么消费，解耦业务与协议 |
| **分层架构 / 防腐层** | `rag/repositories.py`（唯一写 SQL 处）、`agent/errors.py`（统一错误契约） | 改造重点就是**消除跨层直连**：CLI 不再直读 RAG 的 SQLite、编排层不再直连持久层 |

> 面试切忌只背模式定义。讲法应该是：「这里**遇到了什么问题** → 如果硬写会怎样 →
> 用了哪个模式 → 付出的代价是什么」。例如策略模式的代价是「多一层间接、阈值要集中管理」，
> 这正好引出配置治理。

---

## 8. 性能优化

| 优化点 | 落点 | 量化 / 判据 |
|---|---|---|
| 倒排索引 | `rag/bm25.py` | 复杂度 O(N·Q) → O(Σ\|posting(t)\|)，语料越大收益越大 |
| `argpartition` TopK | `rag/retrieval.py` | O(N log N) → O(N) 选 TopK；等价性测试保证结果不变 |
| 向量矩阵预归一化 | `rag/retrieval.py::_VectorSnapshot` | 余弦退化为点积；float32 矩阵内存减半；避免每次查询解析全表 JSON |
| embedding / 查询缓存 | `rag/models.py`、`rag/retrieval.py`、`rag/cache.py` | 修复「跨查询零命中」；命中时跳过 embed 与打分 |
| 连接复用 | `rag/db.py` | 一次问答从「开关连接十余次」降到线程内复用 |
| N+1 → 批量 IN | `rag/repositories.py` | 列表类接口从 O(n) 次 SQL 降到 O(1) 次 |
| Redis 连接池复用 | `agent/budget.py` | 原本每请求 `redis.from_url()` 新建池，改为按 URL 缓存客户端 |
| 单价配置缓存 | `agent/usage.py` | 每次 `estimate_cost()` 读 env → 解析一次 + 显式失效接口 |
| 伪 async 修正 | `rag/ingestion.py` | 大语料建库不再阻塞事件循环（CPU/IO 密集段卸载到线程） |
| 日志异步化 | `agent/logger.py`、`rag/observability.py` | 避免 `print(flush=True)` 与 `sha256` 在事件循环上同步阻塞 |

**性能方法论（面试可讲）**：先建立可复现基线（本项目 559 项测试 + 延迟/覆盖率基线）
→ 用 profiling 找热点（本项目热点是「每次查询解析全表 embedding」与「BM25 全量扫描」）
→ 优化 → **用等价性测试证明结果没变** → 再谈数字。没有等价性证明的性能优化是耍流氓。

---

## 9. 安全防护

| 风险 | 落点 | 防护手段 |
|---|---|---|
| 未授权访问 / LLM 成本放大 | `agent/security.py` + 所有端点 | 可选 API Key 鉴权（默认关，保持本地零配置）、`/v1/*` 纳入并发闸门、令牌桶限流 |
| 时序攻击 | `agent/security.py`、`rag/api.py` | `hmac.compare_digest` 常量时间比较，不用 `==` 比密钥 |
| DoS / OOM | `agent/security.py`（请求体上限）、`rag/security.py`（上传上限） | 流式分块累计到上限即 413；`max_upload_bytes`、PDF 页数上限 |
| 文件类型伪装 | `rag/security.py::sniff_suffix` | magic bytes 校验（`%PDF-`、`PK\x03\x04`）+ UTF-8 可解码性，不只看扩展名 |
| 路径穿越 | `agent/tools.py::safe_path`、`rag/documents.py::safe_filename` | `resolve()` + `is_relative_to()`、Windows 盘符/UNC、符号链接 |
| 提示注入 | `rag/reflection.py`、`rag/security.py::sanitize_text` | 分隔符隔离用户输入、严格 pydantic 输出校验、去 C0/C1 控制字符与零宽/bidi 字符（Trojan Source） |
| 密钥泄露 | `rag/config.py::to_dict`、`agent/logger.py` | `SecretStr` / 脱敏快照；日志按键名 + 值模式双重脱敏；不再把 `str(exc)` 原样回吐（可能含 URL） |
| 信息泄露 | `agent/errors.py`、`rag/errors.py` | 稳定错误码 + 可安全公开的提示 + 服务端记录内部细节；`/health` 不回显绝对路径 |
| 子进程环境隔离 | `agent/mcp_client.py` | 环境变量白名单，不把 `.env` 里的 API Key 全量透传给 MCP 子进程 |
| 证据门控（业务安全） | `rag/mcp_server.py::_shape_result` | 只有 `status == success` 才带 `answer`/`citations`，**代码级**保证未校验答案不外泄，不靠提示词 |

> 面试里最值得展开的是最后一条：**「安全约束必须下沉到代码，不能只写在提示词或文档里」**。
> 本项目原先把「无鉴权 / 单写者」写在 README 的「已知边界」，这属于文档约定而非代码保证；
> 改造把它们变成了可配置、可测试、可观测的代码行为。

---

## 10. 工程化实践

| 实践 | 落点 | 说明 |
|---|---|---|
| 类型化配置 + 启动校验 | `agent/config.py`（frozen dataclass）、`rag/config.py`（pydantic-settings） | 单一入口、边界校验、枚举白名单、消除「校验了但不生效的死配置」与导入期副作用 hack |
| 阈值外置（12-factor） | `rag/thresholds.py` | 门控阈值、rerank 权重、答案选择权重、覆盖率阈值原先各写各的字面量；收敛为单一事实来源，组件保留无参默认构造（测试友好），由 `Settings` 提供 env 覆盖 |
| 统一异常体系与错误码 | `agent/errors.py`、`rag/errors.py` | 异常继承树 + 稳定 `code`/`http_status`/`public_message`，替代字符串匹配分类 |
| 结构化日志 + trace_id | `agent/logger.py`、`rag/observability.py` | JSON 单行、level、trace_id、耗时、脱敏；跨进程用 `X-Trace-Id` 串联 |
| 生命周期钩子 | `agent/api.py::lifespan`、`rag/main.py::lifespan` | 启动初始化、关闭释放 client/连接/子进程 |
| 测试金字塔与回归护栏 | `packages/*/tests/` | 559 项基线 + 新增专项测试；**等价性测试**（倒排索引/TopK）、**契约测试**（HTTP 状态码/错误码）、**竞态测试**（TTL/锁） |
| 静态检查与类型检查 | 根 `pyproject.toml`、`.pre-commit-config.yaml` | ruff（lint + format）、mypy；收窄 `BLE001` 忽略范围 |
| CI 质量门禁 | `.github/workflows/ci.yml` | lint → format → 两套测试 → 覆盖率门槛 → 类型检查 → 密钥扫描；任一红灯阻断合并 |
| 配置即文档 | `.env.example` + `docs/usage.md` | 环境变量命名统一、模板与默认值由测试钉住一致性 |
| 变更可追溯 | `docs/history.md` | 时间线、关键变更、决策代价、遗留问题形成闭环 |

### 10.1 新增模块带来的知识点（`evaluation.py` / `memory.py`）

| 知识点 | 落点 | 能讲什么 |
|---|---|---|
| 依赖注入 + 纯函数 | `EvalRunner(agent=...)`、`compare_reports()` | 为什么评测引擎只依赖一个可调用对象：离线可测、可换真实 LLM、对比逻辑成为无副作用纯函数 |
| 统计口径统一 | `metrics.percentiles` ↔ `EvalReport.summary` | 分位算法（最近秩、O(n log n)）为什么必须只有一份实现 |
| 回归门禁 | `assert_no_regression` + `ComparisonReport.gate_passed` | 逐用例回归 vs 整体通过率的互补；`tolerance` 只吸收抖动、不掩盖用例回归 |
| 幂等写入 | `remember(key=...)`、`record_run` | upsert-by-key：为什么「记忆越写越乱」的根因是没有幂等键 |
| 二维隔离 | `scope`（session/task/user）+ `owner_id` | 隔离在**数据选择**阶段完成而非分数过滤，内容相同也不串味 |
| 免词典分词 | `memory.tokenize`（CJK 二元组 + NFKC） | 中文无空格场景的召回折衷：召回足够、零依赖、索引项变多（空间换召回） |
| 检索打分 | `idf × saturating tf` + 覆盖率 + 重要度 + 半衰期衰减 | 为什么词频要饱和、IDF 为什么用 `log(1+(N-df+0.5)/(df+0.5))`、时间衰减为什么用 `0.5**(age/half_life)` |
| 惰性过期 + LRU | `SqliteMemoryStore._enforce_capacity` | 单条 DELETE + 子查询完成淘汰，不把全表读进内存 |
| 轻量迁移 | `PRAGMA user_version` | 比自建 `schema_migrations` 表更轻的向前迁移，何时够用、何时不够 |
| 提示注入防御 | `enrich_task` 的边界说明与字符上限 | 记忆是「二手结论」，注入要可审计、可关闭、有上限，不能变成不可质疑的指令源 |

---

## 11. 使用建议

1. **面试前**：按 §0 的链路图，从「客户端请求」讲到「答案 + 引用」，任选 3 个知识点深挖；
2. **被追问细节时**：直接报文件路径 + 函数名，并说「有对应测试」，比背概念可信得多；
3. **被问「为什么这么改」**：统一回答框架 —— 现象 → 根因 → 方案 → 权衡 → 验证 → 回归护栏；
4. **不要说**：「用了微服务 / 高并发 / 分布式缓存」这类与实际形态不符的词。
   本项目是**本地单进程、离线可用**，把单机工程做扎实本身就是亮点，硬凹分布式反而露怯。
