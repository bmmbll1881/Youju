# 高级检索能力：向量索引 · 父子分块 · 查询重写 · 多路召回

> 本文说明「主流 RAG 技术栈」在本项目里的落地方式：选型理由、数据流转、模块边界与开关。
> 与存储演进方案（是否换成外部向量数据库）的关系见
> [history.md §6.1](../history.md)：本文实现的是**可插拔的向量索引与召回编排**，
> 外部向量库只是 `VectorIndex` 端口的一个未来 adapter。

---

## 1. 一张图看数据怎么流

```text
导入期（ingestion）
  document ──parse──> sections
      │
      ├─ chunk_strategy=flat ────────> ChunkDraft(level=flat)
      └─ chunk_strategy=parent_child ─> 父块(parent, 上下文单元)
                                       └> 子块(child, 检索单元, parent_id 指向父块)
      │
      ├─ embedding（批量、可复用旧向量）
      ├─ SQL 事务：DELETE + INSERT chunks（事实源）
      └─ retrieval_engine=ivf ─────> data/vectors/<index_version>.vector.npz（派生索引）

查询期（retrieval）
  question
      │
      ├─ query_rewrite（确定性）──> [原查询, 归一化, 去疑问词, 同义扩展, 季度归一, 并列拆分]
      │
      └─ 对每个变体：
             ├─ Dense：向量索引（IVF）或精确矩阵 → TopK 候选（level 由 retrieval_unit 决定）
             └─ BM25：内存倒排索引 → 全量词法分
                   ↓ RRF（每路各自定名次）
             多份结果 ──_fuse_hits──> 统一评分（同 chunk 取各信号最优，chunk_id 稳定 tie-break）
                   ↓
             _attach_context：child 命中 → 父块全文；parent 命中 → 最相关子块原文
                   ↓
             rerank → 证据门控 → 答案抽取 → 校验
```

---

## 2. 为什么是这四件事（选型理由）

| 能力 | 解决的真实问题 | 为什么选这个实现 | 否决了什么 |
|---|---|---|---|
| **向量索引（IVF）** | 语料变大后「整表读回 JSON + 全量扫描」冷启动到秒级 | numpy 手写 IVF-Flat：零新增依赖、可落盘共享、行为可测（`nprobe=nlist` 时与精确检索逐值一致） | FAISS/Chroma：额外 wheel 与重依赖；Qdrant：+1 运维面（见 vector-store 方案 ADR-006） |
| **父子分块** | 小子块召回准但上下文碎；大块上下文全但向量被稀释 | 同一份文本两种粒度：子块做检索单元，父块做上下文单元；区间可对齐、可回归验证 | 单一大块（召回不准）/ 纯小子块（答案断章取义）/ 重叠滑窗（双倍存储仍无层级） |
| **查询重写** | 用户措辞与文档措辞不一致（营收 vs 营业收入、第三季度 vs Q3） | **确定性规则**：归一化/去疑问词/同义扩展/季度归一/并列拆分；可单测、零延迟抖动 | 第一跳就上 LLM 重写：延迟与成本翻倍、评测不可复现（LLM 重写保留在 `reflection.py` 的第二跳） |
| **多路召回 + 统一融合** | 单查询单通道必然漏；多通道分数不可比 | 每路先排自己的名次，再用 RRF 合并（跨通道分数无需求同量纲），`dense_score` 始终是真实余弦供门控 | 加权分数相加：需要跨模型校准分数，换嵌入模型即失效 |
| **重排** | RRF 只保证「多路都靠前」，不保证「语义最相关」 | 复用既有 `rerank.py` 四路加权（dense/bm25/fused/coverage） | 引入 cross-encoder 模型：新依赖 + 延迟 |
| **缓存** | 嵌入与检索重复计算 | 嵌入客户端跨查询复用（按向量空间做键）+ 查询结果 TTL 缓存（键含召回策略）+ 索引实例 LRU | 只缓存查询结果：换索引版本就串味 |
| **异步** | 多查询变体串行嵌入会放大延迟 | 变体一次性批量嵌入；`retrieve_many` 用 `asyncio.gather` 并发；索引加载加锁且不阻塞事件循环 | 逐个 `await`：延迟线性叠加 |

---

## 3. 模块划分与边界

| 模块 | 新增/修改 | 职责 | 明确不做 |
|---|---|---|---|
| `vector_store.py` | 新增 | `VectorIndex` 端口 + `ExactVectorIndex` + `IVFVectorIndex`；`stable_top_k_order` 的唯一实现；`.npz` 存取 | 不读配置、不碰 SQL、不知道索引版本状态 |
| `query_rewrite.py` | 新增 | 确定性查询改写，输出带 `strategy` 标签的变体 | 不调 LLM、不排序、不去重跨通道结果 |
| `chunking.py` | 新增函数 | `chunk_parent_child()`：父块 + 子块，`parent_ordinal` 对齐，区间可回溯 | 不做嵌入、不碰数据库 |
| `db.py` | 迁移 v3 | `chunks.level` / `chunks.parent_id` + `(version, level, ordinal)` 覆盖索引 | 不做业务判断 |
| `repositories.py` | 改 | `replace_index_chunks` 一次事务内解析父子链接；`load_dense_chunks(level=)`；`load_children` | 不决定分块策略 |
| `ingestion.py` | 改 | 按策略切块 → 写 SQL → 落盘派生索引（失败补偿删文件） | 不做检索 |
| `retrieval.py` | 改 | 召回编排：改写变体 × 通道 → RRF → 上下文回填 → 缓存 | 不实现打分细节（交给 `vector_store`）、不实现重排/门控 |
| `config.py` | 改 | 8 项配置 + 跨字段校验（父块 > 子块、`nprobe ≤ nlist`） | — |

依赖方向：`retrieval → vector_store → numpy`，`retrieval → query_rewrite → textutil`；
`vector_store` / `query_rewrite` **不反向依赖** 检索或仓储（与 vector-store 方案 R1–R3 一致）。

---

## 4. 检索结果如何同时表达两种粒度

`RetrievalHit` 只**新增**字段（默认值保证旧调用方无感），因此「召回粒度」与「阅读粒度」可以同时存在：

| 字段 | 含义 | child 召回模式 | parent 召回模式 |
|---|---|---|---|
| `text` | 检索单元原文（**引用与校验只认它**） | 子块文本 | 父块文本 |
| `context_text` | 供答案补全的上下文 | 父块全文 | 最相关子块原文 |
| `chunk_level` | `flat` / `child` / `parent` | `child` | `parent` |
| `parent_chunk_id` | 子块所属父块 | 有值 | `None` |
| `channels` | 哪些通道召回（`query` / `bm25` / `rewrite:synonym`…） | 用于观测与调参 | 同左 |

**关键不变量**：`dense_score` 永远是真实余弦相似度，`fused_score` 只用于排序。
证据门控的阈值（0.12 / 0.20、margin 0.06 / 0.14）是按 `dense_score` 标定的，
一旦被 RRF 分覆盖，门控会整体失准——这是上一轮修复过的 P0 缺陷，本改造继续钉住。

---

## 5. 配置与开关（默认全部保持既有行为）

| 配置 | 默认 | 说明 |
|---|---|---|
| `RAG_CHUNK_STRATEGY` | `flat` | `flat`（旧行为）/ `parent_child` |
| `RAG_PARENT_CHUNK_CHARS` / `RAG_CHILD_CHUNK_CHARS` | `2400` / `400` | 两级粒度；父块必须更大（启动即校验） |
| `RAG_CHILD_CHUNK_OVERLAP` | `60` | 子块重叠 |
| `RAG_RETRIEVAL_UNIT` | `child` | `child`（small-to-big）/ `parent`（父块召回） |
| `RAG_ENABLE_PARENT_CONTEXT` | `true` | 是否回填 `context_text` |
| `RAG_RETRIEVAL_ENGINE` | `exact` | `exact` / `ivf` / `auto`（有索引文件就用） |
| `RAG_IVF_NLIST` / `RAG_IVF_NPROBE` | `32` / `4` | 桶数与探测数；`nprobe` 越大越准越慢 |
| `RAG_ENABLE_QUERY_REWRITE` | `false` | 查询重写纳入多路召回 |
| `RAG_QUERY_REWRITE_MAX_VARIANTS` | `3` | 变体上限（噪声与延迟的闸门） |
| `RAG_ENABLE_MULTI_QUERY_FUSION` | `true` | 多变体结果是否 RRF 融合 |

体验高级能力（不动默认）：

```bash
# 建库：父子分块 + IVF 派生索引
RAG_EMBEDDING_PROVIDER=deterministic RAG_CHUNK_STRATEGY=parent_child \
RAG_RETRIEVAL_ENGINE=ivf uv run python packages/rag/demo/seed_demo.py --data-dir data/rag

# 查询：打开重写多路召回 + 父块上下文
RAG_CHUNK_STRATEGY=parent_child RAG_RETRIEVAL_ENGINE=ivf RAG_ENABLE_QUERY_REWRITE=true \
uv run react-agent ask "营业收入是多少" --session-id s1
```

---

## 6. 质量与工程护栏

| 护栏 | 位置 | 断言内容 |
|---|---|---|
| 精确等价 | `test_advanced_retrieval.py` | 精确索引 vs 暴力余弦逐值一致；`nprobe=nlist` 时 IVF 与精确逐值一致 |
| 召回可测 | 同上 | 小 `nprobe` 下 clustered 数据 recall ≥ 0.9（量化损失，不假装无损） |
| 区间可回溯 | 同上 | 子块文本 == 父块文本的连续切片；子块区间 ⊂ 父块区间 |
| 重写可控 | 同上 | 去重、上限、原文永不进 `variants`、`max_variants=0` 时零变体 |
| 上下文语义 | 同上 | child→父块全文；parent→子块原文；关闭开关后为 `None` |
| 派生索引可缺 | 同上 | 删掉 `.npz` 后自动回退精确扫描，不报错 |
| 旧契约不变 | 同上 | `load_dense_chunks(index_id)` 单参调用仍可用 |
| 默认零改动 | 同上 | `flat` + `exact` 不产生 level/parent 结构、不写索引文件 |

回归基线：`packages/rag` **545 passed**（原 511 + 34），端到端 `react-agent eval` **48/48** 保持不变。

---

## 7. 已知边界

1. **IVF 是有损的**：`nprobe < nlist` 时召回不再是 100%，因此默认引擎仍是 `exact`；
   开启 IVF 后建议同时打开 `RAG_ENABLE_QUERY_REWRITE` 以补偿召回。
2. **父块召回模式的 `context_text` 用词面重合度挑子块**（非语义），只作"指到具体句子"的线索，
   不参与引用与校验。
3. **重写是同义词表驱动**，覆盖的是财报/合同场景的常见短形式；新领域需要扩表（集中在一处）。
4. **父子分块会让 embedding 次数翻倍**（父块也嵌入）。语料大且用付费嵌入时，
   可把 `retrieval_unit` 固定为 `child` 并只嵌入子块（后续项，未实现）。
5. 索引文件与 SQLite 在同一 data 目录，**备份要整目录**；单文件丢失可重建（SQL 是事实源）。
