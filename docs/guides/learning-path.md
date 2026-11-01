# 学习路径

面向"要在这个仓库上改东西"的人：按**依赖顺序**分 9 个阶段，每阶段给出重点文件（含行号）、
需要的背景知识、可执行的验证动作与预期产出。预计总投入 **10–14 天**（每天 3–4 小时）。

先读这一句：**不要从 `react_agent_cli.py`（947 行）或 `api.py` 开始**。它们是胶水代码，
读完只会知道"命令怎么进来"，不会知道"答案怎么产生"。正确入口是
[RAG 流水线](../design/architecture.md) 和「检索 → 门控 → 生成 → 校验」这条主链。

## 0. 三条路线

| 路线 | 时间 | 覆盖阶段 | 适合 |
|---|---|---|---|
| 速通 | 1 天 | 阶段 0 + 1 + 2（精读 `graph.py`、`evidence.py`） | 只想改检索/门控参数 |
| 标准 | 10–14 天 | 阶段 0–8 | 要独立加功能（推荐） |
| 局部深挖 | 2–3 天/域 | 0 + 目标域所在阶段 | 只改推理层 / 只改 Agent |

## 1. 全景：依赖是分层的

按模块内部 import 关系实测（`from .x import ...`），仓库天然分成 7 层。
**从下往上读**，任何时候只在"已读过的层"里跳，就不会被循环引用式的困惑打断。

```text
L6  入口          main.py  mcp_server.py
L5  装配          container.py                     ← 所有组件在这里被构造并注入
L4  服务          ingestion.py   retrieval.py
L3  领域对象      evidence.py    models.py
L2  流水线/策略   graph.py  answer.py  verifier.py  comparison.py  multihop.py
                  delta.py  reflection.py  failure_attribution.py  repositories.py  rerank.py
L1  契约          schemas.py     comparison.py(意图/取值类型)
L0  纯函数/工具   entities.py  factcheck.py  scoring.py  chunking.py  bm25.py  textutil.py  ids.py  config.py  db.py
```

两条容易忽略的边（都在函数内部 import，静态扫描看不到）：

- `graph.py` 在 `generation` 节点里 import `comparison` / `multihop` / `delta`；
- `evidence.py` 在门控里 import `comparison.detect` / `multihop.detect` / `delta.detect`
  来判断"这是不是需要放宽门槛的问题"。

这意味着**推理层是流水线的下游依赖**：阶段 2（门控）会用到阶段 4（推理层）的 `detect` 函数，
但那时只需知道"它识别问句类型"，不需要读懂极值计算。

## 2. 阶段划分

### 阶段 0 · 先让它跑起来，建立"正常"的样貌

| | |
|---|---|
| 目标 | 亲手跑通四条执行路径，知道正确结果和拒答分别长什么样 |
| 预计 | 半天 |
| 前置 | 无 |

**动作**

```powershell
uv sync && Copy-Item .env.example .env      # 填 LLM_API_KEY
uv run react-agent doctor --full
uv run react-agent serve
# 另开窗口，各问一次：
#   取值  "根据财务报告回答：2025年第三季度营业收入是多少？"
#   比较  "根据季度经营数据回答：哪个季度毛利率最高？"
#   两跳  "根据季度经营数据回答：毛利率最高的季度，营业收入是多少？"
#   算术  "根据季度经营数据回答：第三季度比第二季度营业收入增长多少？"
#   拒答  "根据财务报告回答：2027年第一季度营业收入是多少？"
uv run react-agent eval --filter quarterly --verbose
```

**重点文件**（只读，不深究）：`docs/requirements.md` 的四类路径表、`docs/progress.md` 的踩坑表。

**背景知识**：RAG 的基本流程、什么是"抽取式答案"、什么是"引用"、余弦相似度。

**验证**：不看文档，画出"问题 → 检索 → 门控 → 回答"的草图，并说明"拒答时 `reason` 从哪来"。

**预期产出**：一张自己的速查卡（四类问题各一条命令与典型输出）。

---

### 阶段 1 · 数据地基：从文件到可检索的片段

| | |
|---|---|
| 目标 | 说清"一份 Markdown 如何变成带向量的 chunk，并被检索到" |
| 预计 | 2 天 |
| 前置 | 阶段 0 |

**重点文件**

| 文件 | 读什么 |
|---|---|
| `packages/rag/src/evidence_reflective_rag/chunking.py`（156 行） | 全文件：切分优先级（标题 > 段落 > 列表 > 句子 > 子句）与长度上限 |
| `ingestion.py:55`（`ObjectStore`）、`:107`（`IngestionService`） | 内容哈希去重、`accept_upload` → `build_index` 的流程 |
| `db.py`（203 行） | 表结构、`_apply_migrations` 为什么需要（`CREATE TABLE IF NOT EXISTS` 不加列） |
| `repositories.py`（574 行） | 只看 `resolve_active_index`、`load_dense_chunks`、`get_ready_documents` 三个方法，其余按需 |
| `retrieval.py:57`（`DenseRetriever`）、`bm25.py`、`rerank.py` | 两路召回 + RRF 融合；`dense_score` 与 `fused_score` 的分工 |
| `config.py`、`container.py`（L5） | 配置项如何变成组件；阈值为什么"跟随索引记录的嵌入后端" |
| `entities.py:198`（`extract`）、`textutil.py` | 只读签名与返回类型，细节留到阶段 4 |

**背景知识**：BM25 与倒排索引、RRF（`Σ 1/(k+rank)`）、嵌入与向量空间、朴素余弦的归一化。

**验证**

1. 跑 `python -m demo.seed_demo --data-dir demo/data`，用 `sqlite3` 打开库，数出四个知识库的 chunk 数。
2. 把 `.env` 的 `RAG_RETRIEVE_TOP_K` 从 6 改成 10，观察证据条数与答案行数的变化。
3. 在 `packages/rag/tests/test_retrieval.py` 里加一条用例：同一 query 下关键词命中但语义分低的片段应被 RRF 排到前面。

**预期产出**：一张"文件 → 对象 → 文档 → 片段 → 向量 → 索引版本"的数据流图，
外加一句能说清的话：*为什么门控用 `dense_score` 而不是 `fused_score`*。

---

### 阶段 2 · 流水线：六个节点与三次分支

| | |
|---|---|
| 目标 | 能默写 `graph.py` 的状态机，并解释每个路由函数的选择 |
| 预计 | 2 天 |
| 前置 | 阶段 1 |

**重点文件**

| 位置 | 内容 |
|---|---|
| `graph.py:61`（`build_rag_graph`） | 全文件骨架；节点注册在 412 行附近 |
| `graph.py:68` `initialize` | 解析知识库、校验索引与向量空间一致 |
| `graph.py:80` `retrieve` | 检索深度如何被问题类型放大（`retrieval_top_k:41`） |
| `graph.py:133` `evidence_gate` + `evidence.py:46`（`EvidenceGate`） | 门控四道检查：时间约束、值型检查、分差门槛、比较类豁免 |
| `graph.py:155` `reflection` + `reflection.py` | 反思重写与重试预算 |
| `graph.py:359` `finalize` | `route` / `failure_type` / `detail` 如何生成 |
| `graph.py:391` `gate_route` / `:404` `verification_route` / `:407` `reflection_route` | 三个条件边 |

**背景知识**：LangGraph 的 StateGraph 与条件边、状态字典的增量更新、重试预算（避免无限反思）。

**验证**

1. 把 `gate_route` 的三个分支各触发一次（正常问句、库外问句、缺时间），在 `_trace` 里打出 `decision`。
2. 临时把 `evidence.py` 的分差门槛调到 0.9，看有多少正常问句变成 `RETRY`——体会阈值的作用方向。
3. 用 `pytest packages/rag/tests/test_workflow.py -q` 跑通，读这三个用例的构造方式（它们是"最小可跑流水线"的样板）。

**预期产出**：手绘状态图（含三个条件边与两种终止状态），并能回答
*"为什么 `generation` 里先试 delta，再试 multihop，最后才抽取式生成"*。

---

### 阶段 3 · 生成与三道校验

| | |
|---|---|
| 目标 | 理解"答案为什么长这样"，以及校验能抓什么、抓不到什么 |
| 预计 | 2 天 |
| 前置 | 阶段 2 |

**重点文件**

| 位置 | 内容 |
|---|---|
| `answer.py:90`（`AnswerSelector`）、`:248`（`ExtractiveAnswerClient`） | 四路打分（coverage / BM25 / 时间约束 / 片段语义分）挑整句；并列诉求按要素各取一句 |
| `factcheck.py` | `normalize_numbers:132`（中文数字）、`attribute_before:202`（属性-数值配对）、`extract_facts:238` |
| `verifier.py` | `AnswerParser:115` → `FormatVerifier` → `ClaimCitationVerifier` → `NumericConsistencyVerifier` → `DeltaClaimVerifier` |
| `verifier.py:142`（`_cited_hits`） | 派生结论重算时如何取两侧引用 |
| `scoring.py` | `rows_of:39`、`citations_complete:57`、`answer_matches:63`：判分与回归共用的口径 |
| `docs/design/answer-contract.md` | 规则原文，作为读代码的对照表 |

**背景知识**：字符 bigram 覆盖率、正则与中文数字归一的坑、为什么"字面匹配"对派生数值失效。

**验证**

1. 在 `verify()` 前手动构造一条"数字都对、属性配错"的答案（`毛利率为8万元`），确认 `verification_failed`，且 `issue.reason` 指出属性错配。
2. 把 `scoring.answer_matches` 的"事实多重集"改成"整串相等"，跑 `test_demo.py`，观察多少条因排序差异假失败——然后改回来。
3. 回答：*为什么比较明细行需要特殊待遇，而不是"放宽校验"？*

**预期产出**：一份"校验能抓 / 抓不到"清单（例如：能抓属性错配，抓不到"引用片段只是主题相关"）。

---

### 阶段 4 · 推理层：四个确定性执行器

| | |
|---|---|
| 目标 | 掌握 `entities → comparison → multihop → delta` 的协作方式，能加一种新问句 |
| 预计 | 3 天（这是本项目的技术核心，值得慢） |
| 前置 | 阶段 1、3（需要 `factcheck.extract_facts` 与 `entities`） |

**阅读顺序（严格按依赖，别跳）**

| 顺序 | 文件 | 关键点 |
|---|---|---|
| 1 | `entities.py:198` `extract`、`:247` `tokens`、`:252` `label_for`、`:265` `primary` | 四类实体；产品两级比对（型号 + 品牌）；品牌前缀剥离的副作用 |
| 2 | `comparison.py:100` `detect`、`:113` `detect_direction`、`:124` `parse_value`、`:155` `label_for` | 比较意图识别、按单位分组、极值 + 明细行渲染 |
| 3 | `multihop.py:108` `detect`、`:138` `ambiguous`、`:154` `_time_conflict`、`resolve` | 拆解条件（保守）、第二跳的实体约束、失败原因分层 |
| 4 | `delta.py:187` `detect`、`:164` `_select_pair`、`_outcome`、`compute_ranked`、`verify_line` | 区间/排名比较，边界表（零基期、负基期、个百分点、单位不同） |
| 5 | `graph.py:185` `generation` | 四者的调用优先级与 `derived_claims` 的用途 |

**背景知识**：正则与中文里"第/季/年"的写法变体、为什么"取数与计算不能交给模型"、
百分比指标与"百分点"的区别（`35% vs 32%` → 3 个百分点、相对增幅 9.38%）。

**验证**

1. 加一个季度/产品到演示文档，补一条比较用例，`eval --filter <新 id>` 通过。
2. 构造三个必拒的输入并确认原因具体：同实体比较（"第三季度比第三季度"）、冲突时间（"…2024 年的营收"）、复合极值（"毛利率最高、净利润最低的季度"）。
3. 在 `tests/test_reasoning.py` 里为新加的一条边界写用例（例如基期为负）。

**预期产出**：一张"问句类型 → 执行器 → 输出形态 → 拒答条件"的对照表；
并且能解释 *为什么 `delta` 的派生行必须显式标记（`derived_claims`），不能靠文本特征猜*。

---

### 阶段 5 · 对外契约：MCP 与 HTTP

| | |
|---|---|
| 目标 | 说清"内部 `route` 如何变成对外 `status`"，以及失败原因怎么透出 |
| 预计 | 1 天 |
| 前置 | 阶段 2、3 |

**重点文件**

| 位置 | 内容 |
|---|---|
| `mcp_server.py:104` `_resolve_knowledge_base`、`:137` `_answer_citations`、`knowledge_search` | 别名解析优先级、返回契约装配 |
| `schemas.py` + `models.py` | `Run` / `FailureReport`（`root_cause` 与 `detail` 的分工） |
| `failure_attribution.py` | 8 个失败类型如何归类 |
| `api.py`（RAG 侧） | `/v1/query`、`/v1/runs/{id}` |
| `docs/design/architecture.md` §8 | 契约的权威定义 |

**验证**

1. 直接跑 `python -m evidence_reflective_rag.mcp_server`，用 MCP 客户端（或 `demo/run_demo.py` 的调用路径）调一次 `knowledge_search`，比对返回 JSON 与文档。
2. 改一个字段名（例如把 `reason` 改成 `detail`），跑 `pytest packages/rag/tests/test_serving.py`，观察哪些断言会红——这就是"契约测试"的意义。
3. 找到一处"非 success 但仍有 answer"的可能路径，确认代码里确实杜绝了它。

**预期产出**：能画出"内部四值 route → 对外五值 status"的映射表，并说明为什么要多这一层。

---

### 阶段 6 · Agent 侧：ReAct 循环与工具分派

| | |
|---|---|
| 目标 | 掌握"模型 → 解析 → 工具 → observation → 再决策"的闭环 |
| 预计 | 2 天 |
| 前置 | 阶段 5（需要知道 `knowledge_search` 返回什么） |

**重点文件**

| 位置 | 内容 |
|---|---|
| `agent.py:111` `call_llm`、`:171` `_retry`、`:182` `HistoryManager` | LLM 调用、重试、历史管理 |
| `agent.py:560` `run_agent` | 主循环：步数上限、事件发射、`[系统约束]` 注入点、`finally` 里汇总用量 |
| `parser.py:68` `parse_response` | ReAct 文本协议解析（含 JSON 提取与兜底） |
| `tools.py` | 工具注册表：一条注册项同时供提示词与执行器使用 |
| `tool_dispatch.py:81` `execute_tool_async`、`:51` `constraint_for`、`:170` `format_observation`、`:153` `_fit_skeleton` | 异步分派、状态约束、observation 收缩（预算不足时保留哪些键） |
| `knowledge_backend.py` | `Mcp` / `Stub` / `Null` 三种后端，测试如何不依赖子进程 |
| `mcp_client.py:64` `RagMcpClient` | stdio 会话复用、启动超时 |

**背景知识**：ReAct 范式、为什么工具执行链必须 async（`to_thread` 返回 coroutine 的坑）、
observation 体积控制（历史里必须是合法 JSON）。

**验证**

1. 加一个本地工具（例如 `count_lines`），只改 `tools.py` 注册表，确认提示词里自动出现、且能被模型调用。
2. 把 `MAX_OBSERVATION_CHARS` 调到 200，观察 observation 逐级收缩到只剩标量字段。
3. 故意让知识库返回 `abstain`，确认下一轮历史里出现 `[系统约束]`，且模型没有编答案。

**预期产出**：一张时序图（用户 → API → 主循环 → 分派 → MCP → 回填 → 再决策），
外加"加一个工具需要改几个文件、改哪几行"的答案。

---

### 阶段 7 · 会话、预算、上下文与可观测

| | |
|---|---|
| 目标 | 理解长会话与多后端约束，能读懂 `/metrics` 的每一段 |
| 预计 | 1 天 |
| 前置 | 阶段 6 |

**重点文件**

| 位置 | 内容 |
|---|---|
| `budget.py` | `LocalBudget` / `RedisBudget` / `MemoryStore` / `SqliteStore`；锁的粒度 |
| `context.py:91` `compress_conversation`、`:75` `_align_to_user_turn` | 摘要压缩、保留窗口对齐、节流 |
| `usage.py` + `agent.py` 的 `finish` 汇总 | contextvar 如何把用量归属到当前 run |
| `metrics.py` | `snapshot()`：路由、延迟分位、`knowledge` 段 |
| `api.py:44` `lifespan`、`:156` `invoke`、`openai_compat.py` | MCP 生命周期、SSE、OpenAI 兼容层 |

**验证**

1. `SESSION_BACKEND=sqlite` 起服务，重启进程后继续追问，确认历史接续。
2. 把 `CONTEXT_TOKEN_LIMIT` 调到极小值，触发压缩，检查摘要里"已确认的结论"是否保留 `[S1]` 与数字。
3. 连问 3 次后看 `/metrics` 的 `knowledge.by_reason`，确认拒答原因已归一统计。

**预期产出**：能解释 *为什么 `--workers` 必须为 1*、*为什么 eval 与 serve 不能同时跑*。

---

### 阶段 8 · 扩展实战（毕业验收）

| | |
|---|---|
| 目标 | 在不破坏不变量的前提下加一个能力 |
| 预计 | 3 天 |
| 前置 | 阶段 4、6 |

三个候选任务，按难度递增，任选其一即可毕业：

| 任务 | 落点 | 难度 | 需要同时改 |
|---|---|---|---|
| A. 序列/趋势执行器（"第一到第四季度连续增长吗"） | 新增 `trend.py`，模仿 `delta.py` 的结构 | 中 | `graph.generation` 优先级、门控豁免、用例、文档 |
| B. 拒答原因中文化 | RAG 侧原因映射表 | 低 | `failure_attribution`、MCP 契约、Agent 提示词 |
| C. 新增一个知识库 + 5 条用例 | `demo/documents/`、`cases.json`、别名配置 | 低 | `seed_demo` 的增量补齐、`test_demo` 溯源校验 |

**验收标准**（缺一不算完成）

1. `pytest packages/rag/tests packages/agent/tests` 全绿；
2. `react-agent eval` 仍是 100%，且新增用例在其中；
3. `docs/design/architecture.md` 的关键不变量清单未被打断（尤其：拒答不退回"最相关的一句"、派生数值必须可重算）；
4. `docs/progress.md` 追一条阶段记录，`CHANGELOG.md` 若可被使用者感知则补一条；
5. `ruff check .` 与 `ruff format --check .` 全过。

## 3. 阶段依赖关系

```text
0 跑通
└─ 1 数据与检索
   └─ 2 流水线与门控 ─────────┐
      └─ 3 生成与校验         │
         ├─ 4 推理层 ─────────┤（4 依赖 1 的 entities/factcheck）
         │                     └─ 8 扩展实战（需 4 + 6）
         └─ 5 对外契约
            └─ 6 Agent 侧
               └─ 7 会话与观测
```

硬依赖只有三条：**2 之前必须有 1**（否则不知道证据从哪来）、**4 之前必须有 3**（否则不知道数值怎么校验）、
**6 之前必须有 5**（否则不知道工具返回什么）。5 与 4 之间没有依赖，可以交换顺序。

## 4. 常见错误路径

| 错误 | 后果 | 正确做法 |
|---|---|---|
| 从 `react_agent_cli.py` 开始 | 947 行参数解析，读完仍不知道答案怎么来 | 先读 `graph.py` 的 `build_rag_graph` |
| 先读 `repositories.py`（574 行） | SQL 细节淹没主线 | 只读 `resolve_active_index` / `load_dense_chunks` |
| 跳过 `entities.py` 直接读 `multihop` | 卡在"为什么实体匹配能容忍写法差异" | 先读 `extract` + `same` |
| 试图"总结所有配置项" | 60+ 配置记不住也用不上 | 只记与当前阶段相关的 3–5 个 |
| 只看代码不跑 | 阈值、降级、拒答原因全是抽象概念 | 每阶段至少跑一次端到端 |

## 5. 自检清单

读完每一阶段，用一句话回答，答不上就回去补：

- [ ] 阶段 0：五类输入（取值/比较/两跳/算术/拒答）各自的输出形态？
- [ ] 阶段 1：`dense_score` 与 `fused_score` 分别给谁用？
- [ ] 阶段 2：门控的四道检查分别拦什么？哪类问题豁免？
- [ ] 阶段 3：三道校验各能抓到什么？抓不到什么？
- [ ] 阶段 4：四个执行器的优先级与各自拒答条件？
- [ ] 阶段 5：内部 `route` 与对外 `status` 的映射，为什么要分开？
- [ ] 阶段 6：加一个本地工具需要改哪些文件？
- [ ] 阶段 7：为什么单进程、为什么评测不能与 serve 同时跑？
- [ ] 阶段 8：你能说出自己那次改动的"代价"吗？

## 6. 配套读物

| 想知道 | 看 |
|---|---|
| 系统全貌与不变量 | [design/architecture.md](../design/architecture.md) |
| 答案为什么必须长那样 | [design/answer-contract.md](../design/answer-contract.md) |
| 某个取舍的代价 | [design/decisions.md](../design/decisions.md) |
| 命令、配置、排障 | [guides/usage.md](usage.md) |
| 怎么加用例、怎么判分 | [guides/testing.md](testing.md) |
| 历史上踩过哪些坑 | [progress.md](../progress.md#每个阶段踩到并修掉的真实问题) |
