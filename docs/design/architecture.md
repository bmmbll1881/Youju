# 系统设计

## 1. 分层与进程边界

```text
┌─────────────────────────── 用户入口 ───────────────────────────┐
│  Web UI (/ui)    HTTP POST /invoke /stream    OpenAI 兼容 /v1   │  CLI: serve / ask / ingest / doctor / kb / reindex
└───────────────────────────────┬────────────────────────────────┘
                                │
                    ┌───────────▼────────────┐
                    │  packages/agent        │  ReAct 主循环 + 工具白名单 + 会话预算
                    │  （进程 1，单 worker） │  本地文件工具 / knowledge_search
                    └───────────┬────────────┘
                                │  stdio MCP（一个子进程）
                    ┌───────────▼───────────────────────────────┐
                    │  packages/rag                             │  检索 → 门控 → 生成 → 校验 → 归因
                    │  （进程 2，SQLite 单写者）                 │  LangGraph 状态机
                    └───────────────────────────────────────────┘
```

**为什么保留进程边界**：RAG 侧有独立的依赖、索引与数据目录，且它的崩溃不应带崩 Agent。
代价是每进程只能起一个 MCP 子进程、SQLite 只能单写者——这两条作为部署约束写进
[usage.md](../usage.md#9-并发与部署约束)，不做"看起来能扩展"的假支持。

Agent 与 RAG 之间只暴露 **一个** 稳定工具 `knowledge_search`。工具多了会让模型在选工具上出错，
也会让"证据不足必须拒答"的约束难以集中施加。

### 1.1 两条链路，别混为一谈

| 链路 | 入口 | 进程模型 | 跨边界方式 |
|---|---|---|---|
| 问答 | `serve` / `ask`、`/invoke`、`/stream`、`/v1`、Web UI | **2 进程**：Agent → stdio MCP → 知识库引擎 | 只调 `knowledge_search`，返回稳定契约 |
| 管理 | `ingest` / `kb` / `reindex` / `eval` / `doctor` | **1 进程**：CLI 直接 import 引擎的 `Container` / `Settings` | 无 MCP、无模型，操作同一个 `data/rag/` |

管理命令直连不是"绕过 MCP 的例外"：导入、重建索引、自检都不需要模型决策，也不需要进程隔离，
直连更简单。代价是两条链路共享同一个 SQLite 单写者，管理写入期间不要并发跑问答写入。

Agent 按「工具」粒度决策（模型选一个工具 → 一次 observation），引擎按「节点 / 执行路径」粒度
决策（7 节点状态机、4 条确定性路径）。把整条引擎压成一个工具是**有损折叠**：
内部的 `failure_type` + `detail` 只能折成契约里的 `reason` 再靠提示词转述，
Agent 也无法表达「只检索不生成」这类 `rag_retrieve` 级意图——尽管引擎本身支持。
这是刻意取舍（见 [constraints.md](constraints.md) C01），不是待补的功能缺口。

### 1.2 治理后的横切层（企业级优化专项）

业务分层不变，新增的四个**横切关注点**各自独立成模块，两个包各有一套、互不 import，
避免为了复用把两个本来靠 MCP 解耦的进程重新编译期耦合：

```text
                    ┌──────── 接入层（api / openai_compat / CLI / mcp_server）────────┐
                    │  鉴权 · 限流 · 请求体上限 · 错误码映射 · trace_id 注入          │
                    ├──────────────────────────────────────────────────────────────┤
                    │  编排层（agent.py ReAct / graph.py StateGraph）                 │
                    ├──────────────────────────────────────────────────────────────┤
                    │  领域层（检索 / 门控 / 确定性推理 / 校验 / 归因）               │
                    ├──────────────────────────────────────────────────────────────┤
                    │  基础设施层（db / repositories / ObjectStore / MCP client）     │
                    └──────────────────────────────────────────────────────────────┘
       横切：errors.py（异常与错误码）· config.py（类型化配置）· observability.py / logger.py
             （结构化日志与计时）· cache.py（TTLCache）· security.py（安全边界）
             · thresholds.py（阈值单一事实来源，仅 RAG 侧）
```

依赖方向规则（由 code review 与 CI 共同约束）：

1. **横切层不依赖领域层**：异常、配置、日志、缓存只依赖标准库；
   改造前 `errors.py` 反向 import `agent.py` 的依赖关系已消除（异常类定义在 `errors.py`，
   业务模块 re-export 别名保持兼容）。
2. **接入层负责协议转换**：HTTP 状态码、SSE 事件、OpenAI `type` 只在接入层决定；
   领域层只抛带错误码的异常，不知道自己被哪个接口调用。
3. **基础设施层不感知业务语义**：`db.py` 只提供连接/事务/序列化原语，
   所有 SQL 集中在 `repositories.py`；编排层通过 `container.py` 注入依赖，不自己造客户端。
4. **生命周期统一在 lifespan**：HTTP 客户端、SQLite 连接、MCP 子进程的关闭钩子只有一处。

逐项落地与验证见 [演进记录 §2](../history.md)。

## 2. RAG 流水线（LangGraph 状态机）

```text
START → initialize → retrieve → evidence_gate ─┬─(够)→ generation → verification ─┬─(过)→ finalize → END
                                ▲              │                                   │
                                │              └─(不够, 可重试)→ reflection ────────┘
                                └──────────────────────────────────────────────────┘
                                     (重试上限内回到 retrieve；超限→ finalize，写入失败报告)
```

| 节点 | 职责 | 关键产出 |
|---|---|---|
| `initialize` | 解析知识库、校验索引与向量空间一致 | `index_version_id`、`embedding provenance` |
| `retrieve` | 混合检索 + 融合排序，比较/两跳/区间按需加深候选 | `EvidenceSet` |
| `evidence_gate` | 时间约束、产品实体约束、值型检查、分差门槛、比较类豁免 | `EvidenceDecision`（ANSWER / RETRY / ABSTAIN） |
| `reflection` | 用 LLM 把问题改写后重检索（受重试预算约束） | 新 query |
| `generation` | 确定性推理层优先，其次抽取式生成 | `answer`、`derived_claims` |
| `verification` | 三道校验 + 派生结论重算 | `VerificationReport` |
| `finalize` | 落库、失败归因、返回契约 | `run_id` / `route` / `failure_type` / `detail` |

状态里有一个容易被忽略的字段 `derived_claims`：它**显式标记哪些行是算出来的**。没有它，
校验器只能靠文本特征猜"这行是不是派生结论"，而原文里也可能出现"较上年增长 10%"。

## 3. 生成阶段的优先级

`generation` 按「越确定越优先」的顺序尝试，前一步成功就不再往下走：

```text
1. 区间比较（delta.resolve：排名比较 → 普通区间比较）   纯算术，失败则拒答
2. 两跳（multihop.detect/resolve）                     比较 + 定实体取值
3. 歧义检查（multihop.ambiguous）                      一句挑两个极值 → 拒答
4. 跨片段比较（comparison.compare）                    极值 + 全部候选明细
5. 抽取式生成（generator.generate）                    按要素取整句
```

顺序不能倒：把抽取式生成放在前面，它会"挑一条最相关的句子"直接作答，
比较题就会被答成某个季度的数字而不是"最高"。

## 4. 推理层（确定性执行器）

这四件事都是**取数与计算**，不交给模型——数字一旦出自模型，"可回查 + 可重算"就不成立。

| 模块 | 识别什么 | 输出 | 失败行为 |
|---|---|---|---|
| `comparison.py` | 「哪个/哪一」+「最高/最低/最大/最小」 | 极值原句（`[Sx]`）+ 全部候选明细行 | 可比取值 < 2 → 拒答 |
| `multihop.py` | 前半句极值 + 后半句「多少/什么」 | 第一跳结论 + 第二跳取值，各一行 | 任一步缺证据 → 拒答 |
| `delta.py` | 「A 比 B 增长/下降多少」、「…比第二名高多少」 | 两条原句 + 一行差值与百分比 | 单位不同/同实体/多指标 → 拒答 |
| `entities.py` | 季度、年份、机构、产品 | 归一后的实体 token 与展示标签 | 识别不出 → 退化为整串匹配 |

三条共同的设计原则：

1. **答案由原句组成**：每个结论行都是原文整句，只有差值与百分比是派生的；
2. **凑不齐就拒答**：不用"最相关的一句"顶替，也不退回单跳答案冒充完整回答；
3. **失败原因要具体**：`detail` 写清"缺哪个属性 / 哪个时间冲突"，而不是统一一句"证据不足"。

### 4.1 比较：为什么答案有两行

只给一个数字，读者无法判断"最高"是怎么得出来的。因此第一行是极值所在原句（可溯源），
第二行是全部候选的排序明细（可复核）：

```text
2025年第三季度毛利率为35%。 [S3]
比较明细（毛利率，从高到低）：第三季度 35%，第二季度 32%，第四季度 31%，第一季度 29%。 [S3][S2][S4][S1]
```

明细行是**组合出来**的，不可能逐字出现在文档里，因此事实级校验对它的要求退一步：
每个数值必须原样存在于源文档（见 [answer-contract.md](answer-contract.md#52-明细行与派生行的例外)）。

### 4.2 两跳：为什么只检索一次

比较类问题已把候选加深到 `RAG_COMPARISON_TOP_K`（默认 12），极值所在片段通常就在里面，
所以第二跳不需要再检索一次，只在候选里按实体过滤取值。好处是延迟可控、结果可复现；
代价是当两个指标分处很远的片段时可能取不到——这时按规则拒答，而不是扩大检索掩盖问题。

第二跳的取值范围有三级约束：

```text
实体匹配的片段（同一实体分散在多个片段时，第一跳胜出的片段优先）
  └─ 实体抽不出来 → 只读第一跳命中的那个片段
       └─ 第二跳写了冲突时间（2024 年 vs 2025 Q3）→ 拒答，不拿胜出实体的值顶上
```

### 4.3 区间比较：派生数值只能重算

```text
2025年第三季度营业收入为100万元。 [S3]
2025年第二季度营业收入为90万元。 [S2]
第三季度营业收入较第二季度增长10万元，增幅11.11%。 [S3][S2]
```

第三行不在任何原文里，字面匹配必然判错，所以校验方式不同：从被引用的片段里重新取两个值、
重新算一遍，对不上就 `verification_failed`（`verifier.DeltaClaimVerifier`）。
这是本仓库"生成与校验成对设计"的样板：**算出来的数，只能用重算来验**。

## 5. 检索策略

```text
query ─┬─ Dense（余弦，字符 n-gram / 真实 embedding）─┐
       └─ BM25（CJK bigram 切词，零新依赖）───────────┴─ RRF 融合 ─ 重排 ─ Top-K ─ 证据门控
```

| 设计点 | 做法 | 原因 |
|---|---|---|
| 融合 | `score = Σ 1/(rrf_k + rank)`，`rrf_k` 默认 60 | 两路同时命中者得分更高 |
| 分量保留 | `dense_score` 恒为真实余弦，RRF 分写进 `fused_score` | 门控阈值作用于语义分，不被 RRF 量纲（约 1/61）污染 |
| 门控口径 | 看 **rank-1** 的语义分 | "全部命中的最高分"会被另一条字面重合的无关片段抬高，库外问题也能过门控 |
| 阈值自适应 | 按**索引记录的**后端取值（确定性 0.12 / 语义 0.20） | 两种向量空间量纲不同；且配置改过但索引没重建时以索引为准 |
| 分差门槛 | Top-1 与其余候选的平均分差下限 | 拒绝"都沾边但都不对题" |
| 比较类豁免 | 比较/两跳/区间**不看分数门槛**，且豁免分差门槛 | 这类问题带泛化词，分数天然偏低；归一化余弦甚至可能为负，任何正阈值都会误杀 |
| 关键词无命中 | 自动退化为纯 Dense | 行为与未启用混合检索一致 |
| 向量缓存 | 按索引版本缓存向量矩阵与 BM25 索引 | 20k 片段实测 9.8s → 127ms |

> 存储形态（向量以 `chunks.embedding` JSON 存放、何时该换二进制或引入 ANN）与「候选生成后端
> 可插拔」的分层与触发条件，见 [演进记录 §6.1](../history.md)。

### 5.1 高级召回（可选，默认关闭）

| 能力 | 开启方式 | 作用点 |
|---|---|---|
| 父块上下文 / 子块检索 | `RAG_CHUNK_STRATEGY=parent_child` | 分块两级粒度；命中子块回填 `context_text` |
| 父块召回 | `RAG_RETRIEVAL_UNIT=parent` | 检索单元换成父块，子块作为精确上下文 |
| 向量索引（IVF） | `RAG_RETRIEVAL_ENGINE=ivf` | 候选生成走 `.npz` 倒排桶索引，缺失自动回退精确扫描 |
| 查询重写 × 多路召回 | `RAG_ENABLE_QUERY_REWRITE=true` | 归一化/去疑问词/同义/季度/并列拆分，各自检索后 RRF 统一融合 |

不变量不变：`dense_score` 仍是真实余弦（门控用它），`fused_score` 只用于排序；
默认配置（flat + exact + 关重写）与改造前逐位一致。实现与选型见
[advanced-retrieval.md](advanced-retrieval.md)。

## 6. 答案生成与校验

生成：抽取式，从命中片段里挑**回答问题所需的最少整句**（coverage / BM25 / 时间约束 /
片段语义分四路打分）。单诉求 1 句；并列诉求按要素各取 1 句，各自带引用。

校验三道（`verifier.py`），全部确定性：

| 校验 | 检查内容 | 典型漏检场景 |
|---|---|---|
| 引用格式 | 有无 `[Sx]`、编号是否在当前证据集内、有无无引用断言 | — |
| 引用支撑 | 断言与引用片段的字符 bigram 覆盖率 | 引用对但不支撑结论 |
| 事实级数字 | 数字**是否属于该属性**（`factcheck.py`） | 数字都在证据里但配错属性；中文数字（三年/三十日）未检查 |

事实级数字校验要抓的错误：

```text
证据：2025年第三季度毛利率为35%。研发费用为8万元。
答案：2025年第三季度毛利率为8万元。 [S1]      ← 只查"数字在不在证据里"会放过这条
```

属性词抽不准时**退回存在性检查**——宁可漏报也不误报，48 条用例验证过不会把正确答案判失败。

## 7. 数据与存储

```text
<data_dir>/
├── evidence_reflective_rag.sqlite3   # 知识库、文档、片段、索引版本、run、trace、失败报告
├── objects/<sha256>                  # 原始文件内容，按内容哈希去重
└── runtime_manifest.json             # 别名 → 知识库 ID / 索引版本（demo 与 eval 共用）
```

| 约束 | 处理 |
|---|---|
| 同一份内容导入两个库 | 共享 `objects/<sha256>`；删除只删没人引用的对象 |
| 索引重建 | 按「文本哈希 + 向量空间一致」复用旧向量，只算新增/改动块 |
| 表结构演进 | `CREATE TABLE IF NOT EXISTS` 不会给已有表加列，故有 `_apply_migrations` 幂等补列 |
| 删除知识库 | 外键级联删记录 + 清 manifest 条目，否则 eval 还会去找已删的库 |

### 7.1 三处运行时目录

| 目录 | 归属 | 内容 | 入库 |
|---|---|---|---|
| `<data_dir>/`（默认 `data/rag/`） | 知识库引擎，问答与管理两条链路共享 | `evidence_reflective_rag.sqlite3`（库 / 文档 / 片段 / 索引版本 / run / trace）、`objects/<sha256>`、`runtime_manifest.json` | 否 |
| `data/agent_sessions.sqlite3` | 问答服务，仅 `SESSION_BACKEND=sqlite` | 会话历史与步数预算 | 否 |
| `workspace/` | 问答服务的文件工具沙箱 | `read_file` / `write_file` 可读写的文件 | 否 |

三者职责不重叠：知识库是**可检索的证据源**，会话库是**运行状态**，workspace 是**临时材料**。
`ALLOWED_SUFFIXES` 只约束 workspace 内的读写，不决定哪些文件能进知识库；
workspace 里的文件也不会自动被检索。

## 8. 对外接口

### 8.1 MCP 工具（`packages/rag/src/evidence_reflective_rag/mcp_server.py`）

| 工具 | 用途 | 是否进入 ReAct 决策 |
|---|---|---|
| `knowledge_search` | 面向 Agent 的主工具：按别名/名称/ID 作答，返回稳定契约 | **是，唯一挂载** |
| `rag_health` | 数据目录与各知识库就绪状态 | 否，`doctor` 自检用 |
| `rag_query` | 低级问答，需显式 `knowledge_base_id` | 否，排障用 |
| `rag_retrieve` | 只检索不生成 | 否，调试与评测用 |
| `rag_run_detail` | 完整 Run、Trace 与失败报告 | 否，失败归因用 |

Agent 侧的 `REQUIRED_TOOLS` 只校验 `knowledge_search` 存在。其余 4 个是调试类入口，
不注册进工具注册表，模型看不到也不会选；它们只在集成 demo、离线评测与排障时被直接调用。
不把它们挂给 Agent 是 C01 的一部分：工具一多，模型会在选工具上出错，
"证据不足必须拒答"也无法集中在一个返回契约上。

`knowledge_search` 返回契约（只有 `success` 带 `answer` 与 `citations`）：

```json
{
  "status": "success | clarify | abstain | verification_failed | error",
  "knowledge_base": "contract",
  "answer": "任一方提前终止合同，应按照合同约定承担违约责任。 [S1]",
  "citations": ["S1"],
  "route": "success",
  "run_id": "run_...",
  "failure_type": null,
  "reason": null,
  "evidence": [{"citation_id": "S1", "chunk_id": "chunk_...", "score": 0.376, "preview": "…"}],
  "message": null
}
```

`reason` 是本次失败的具体原因（缺哪条证据、哪个时间对不上）。它和 `failure_type` 分工不同：
前者给人看，后者用于聚合统计。

知识库解析优先级：`kb_` 前缀 ID → 精确名称 → 别名 → 默认库。

> **两套变量别混淆**：`RAG_MCP_KB_ALIASES` / `RAG_MCP_DEFAULT_KB` 是 **Agent 侧**配置（`.env`、
> `mcp_client.py` 读取并用于提示词生成）；启动 MCP 子进程时，Agent 会把它们转换成
> **引擎侧**的 `RAG_KB_ALIASES` / `RAG_DEFAULT_KB` 写入子进程环境（`mcp_client.py` 的环境变量白名单），
> 引擎 `Settings` 与 `mcp_server.py` 读的是后者。两套命名都有意保留，不要互相替换。

### 8.2 HTTP（Agent 侧）

| 端点 | 用途 |
|---|---|
| `POST /invoke` | 一次性问答，返回 `result` + `usage` |
| `POST /stream` | SSE，逐事件下发（`step_start` / `tool_call` / `knowledge_result` / `usage_summary` / `final_answer`） |
| `GET /health` | `{"status":"ok","mcp":"ready|error: …"}` |
| `GET /metrics` | 路由、延迟分位、错误分类、用量、知识库侧结果分布 |
| `GET /ui` | 内置聊天页 |
| `GET /v1/models`、`POST /v1/chat/completions` | OpenAI 兼容，可接 Open WebUI / Chatbox |

## 9. 观测与失败归因

```text
EvidenceDecision.reason（含问句原写法的时间短语）
  → FailureReport.detail（本次原因） + root_cause（按类型，用于聚合）
  → 落库（failure_reports / failure_report_history）
  → MCP reason → Agent knowledge_result 事件 → 提示词要求转述给用户
  → /metrics 的 knowledge.by_reason（数字归一后统计 Top N）
```

失败原因能在**每一环保留原文**，是这套设计的核心：只要有一环把它压成固定文案，
用户看到的就是"证据不足"——而原因其实早就算出来了。

## 10. 关键不变量

改动前请先确认这些仍然成立（`packages/rag/tests` 与 `packages/agent/tests` 里都有对应断言）：

1. 答案的每一行都至少带一个引用；引用编号不超出当前证据集；
2. 结论行必须是原文整句；组合行（明细）的每个数值必须原样存在于源文档；
3. 派生行（差值/百分比）只能由重算通过，不参与字面匹配；
4. 比较/两跳/区间在证据不足时拒答，不退回"最相关的一句"；
5. `dense_score` 是真实余弦，`fused_score` 才是 RRF 分；
6. 门控按 rank-1 判分，且阈值跟随**索引记录的**嵌入后端；
7. 非 `success` 状态不携带 `answer`；Agent 侧遇到非 `success` 会注入代码级 `[系统约束]`；
8. 问题里出现的具体产品型号必须能在证据中找到（型号严格相等、品牌一致），否则拒答——
   字符/语义相似度区分不开 X900 与 X300，不能靠分数门槛兜住。

## 11. 可选与调试入口（不属主链路）

以下能力确实存在于仓库，但**不计入产品主价值链路**，也不在 48 条端到端评测覆盖范围内。
保留它们是为了单独调试与离线分析；理解产品能力时不要按这份清单算。

| 入口 | 位置 | 用途 | 谁在调用 |
|---|---|---|---|
| 引擎独立 HTTP | `packages/rag/src/evidence_reflective_rag/main.py`（`/v1/query`、`/v1/runs/{id}`） | 单独运行引擎、查 Run / Trace | 仅包 README 与测试；主链路从不启动这个 app |
| 调试类 MCP 工具 | `mcp_server.py` 的 4 个工具 | 健康检查、低级问答、只检索、失败归因 | 集成 demo 与排障，不进入 ReAct 注册表 |
| 本地文件工具 | `packages/agent/src/text_react_agent/tools.py` 的 `read_file` / `write_file` | 处理 workspace 内临时材料 | ReAct 可选工具；读到的内容不得当作知识库证据 |
| 离线评测脚本 | `packages/agent/evaluation/`、`packages/rag/evaluation/` | 压力 / 验收脚本、离线指标与报告 | 手动运行，不参与质量基线 |
| 两套仓库根推导 | 两个包的 `config.py` | 各包按 `__file__` 独立推导路径 | 各包自身；不共享是因为两包可独立安装与分发 |

**主评测入口只有一个**：`uv run react-agent eval`，用例来自
`packages/rag/demo/cases.json`，48 条覆盖路由 / 答案 / 引用 / 拒答原因。
`packages/*/evaluation/` 下的脚本是额外工具，不能用来代替这条基线。
