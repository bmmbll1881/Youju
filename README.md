# react-rag-agent

**Text ReAct Agent + Evidence Reflective RAG**，合并为单一仓库（uv workspace）。
Agent 通过 stdio MCP 把可追溯 RAG 当作一个工具使用；答案只采用带 `[S1]` 引用、
且通过引用校验的抽取式结果，拒答/存疑状态由运行时约束注入历史，防止模型自行编造。

> 本仓库合并自两个独立项目：`text-ReAct-agent` 与 `evidence-reflective-trace-rag`。
> 两端源码以 `git archive` 完整迁移，现分别位于 `packages/agent` 与 `packages/rag`。

## 为什么合并成单仓库

| 合并前 | 合并后 |
|--------|--------|
| 两个仓库、两个 venv、两份 lock | 一个仓库、**一个 venv**、一份 `uv.lock` |
| `.env` 里写死 `E:\PycharmProjects\...` 绝对路径 | 路径按仓库结构**自动推导**，换机器/换盘符零改动 |
| 在线模式必须先装/起 Redis | 默认**进程内内存会话后端**，零外部依赖 |
| 启动要记多条命令 | `react-agent serve` **一条命令**，首跑自动初始化演示数据 |
| 只有 demo 文档，无法导入自己的资料 | `react-agent ingest` 导入自己的 md/txt 建库 |

## 目录结构

```text
react-rag-agent/
├── pyproject.toml            # uv workspace 定义（成员 + 统一 dev 依赖组）
├── uv.lock                   # 唯一锁文件
├── .env.example              # 配置模板（复制为 .env，.env 永不入库）
├── .gitignore
├── README.md                 # 本文件（总入口）
├── data/                     # 运行时数据（SQLite/索引，gitignore；自动生成）
├── workspace/                # Agent 文件工具的工作区（gitignore）
└── packages/
    ├── agent/                # Text ReAct Agent（扁平模块，py-modules 打包）
    │   ├── react_agent_cli.py    # react-agent 命令：serve / ask / ingest / doctor
    │   ├── config.py             # 配置 + 路径自动推导 + 会话后端选择
    │   ├── budget.py             # 会话预算/历史/锁：memory（默认）/ sqlite / redis
    │   ├── metrics.py            # 进程内运行指标（/metrics）
    │   ├── usage.py              # token 计量与成本估算（contextvar 归属当前 run）
    │   ├── context.py            # 长会话压缩：结构化摘要 + 引用保留 + 节流
    │   ├── api.py / agent.py / tools.py / mcp_client.py ...
    │   ├── demo/  docs/  evaluation/  tests/
    │   └── README.md
    └── rag/                  # Evidence Reflective RAG（src 布局）
        ├── src/evidence_reflective_rag/   # mcp_server.py 等
        ├── demo/             # cases.json（两端共用测试数据）+ seed_demo.py
        ├── evaluation/  tests/
        └── README.md
```

## 快速开始（个人使用，免 Redis）

需要 Python 3.11+ 与 [uv](https://docs.astral.sh/uv/)。

```powershell
# 1. 一次安装：两端运行时 + 测试 + 评测依赖，装进同一个 .venv
uv sync

# 2. 配置：复制模板，至少填 DEEPSEEK_API_KEY（在线问答需要）
Copy-Item .env.example .env
#   编辑 .env，填 DEEPSEEK_API_KEY=... ；其余保持默认即可

# 3. 自检（含首跑自动初始化演示知识库 + 实测拉起 RAG 子进程）
uv run react-agent doctor --full

# 4. 启动服务（首跑会自动 seed；单 worker，MCP 子进程生命周期要求）
uv run react-agent serve
#   -> http://127.0.0.1:8000  健康检查 GET /health
```

调用：

```powershell
curl -X POST http://127.0.0.1:8000/invoke -H "Content-Type: application/json" -d '{\"task\":\"根据财务报告回答：2025年第三季度营业收入和净利润分别是多少？\",\"session_id\":\"demo-1\"}'
curl -N -X POST http://127.0.0.1:8000/stream -H "Content-Type: application/json" -d '{\"task\":\"合同是否约定提前终止时需要承担违约责任？\",\"session_id\":\"demo-2\"}'
```

不想起服务，直接问一句（自动拉起 RAG 子进程）：

```powershell
uv run react-agent ask "合同是否约定违约金比例？" --session-id cli-1
```

## Web UI 与 OpenAI 兼容接口

服务启动后自带一个聊天页面，直接用浏览器打开即可（无需额外前端）：

- 内置 UI：<http://127.0.0.1:8000/ui>
- 同时提供 OpenAI 兼容接口，可接入 Open WebUI / Chatbox / NextChat 等任意 OpenAI 客户端：

```powershell
# 模型列表（多数前端启动时会拉取）
curl http://127.0.0.1:8000/v1/models

# 非流式
curl -X POST http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" ^
  -d '{\"model\":\"deepseek-chat\",\"messages\":[{\"role\":\"user\",\"content\":\"合同是否约定违约金比例？\"}]}'

# 流式（stream=true，SSE）
```

在 Open WebUI 里填：API Base URL `http://127.0.0.1:8000/v1`，API Key 任意（本服务不校验）。

约定：

- 会话 id 取请求体 `user` 字段，其次 `X-Session-Id` 头；都没有则视为新会话。
- ReAct 的推理过程以 `reasoning_content` 流式下发（前端渲染为"思考中"）。
- RAG 引用信息放在自定义字段 `react_agent`（`citations` / `run_id` / `status`），
  兼容前端会忽略，内置 UI 会展示；流式结束还会带 `elapsed_ms`。
- `usage` 的 token 数暂为 0（LLM 的 token 统计目前只写日志，未回流到事件流）。
- **多轮对话**：同一会话内每轮提问都会写进历史，模型能看到完整上下文；省略式追问
  （"那净利润呢""这个条款呢"）会先补全成独立问题再检索。实测：

  ```text
  [轮1] 2025年第三季度营业收入是多少？ -> 2025年第三季度营业收入为100万元，净利润为20万元。 [S1]
  [轮2] 那净利润呢？                  -> 2025年第三季度净利润为20万元。 [S1]
  ```

## 运行指标

```text
curl http://127.0.0.1:8000/metrics
```

返回进程内快照：`requests_total`、按路由与状态码分类的计数、延迟分位（p50/p95/p99/max）、
`in_flight`、`error_kinds`（缺 Key / 鉴权失败 / 限流 / 网络不可达…）、`usage`
（累计 tokens 与成本），以及 `config`（MCP 状态、会话后端、并发上限）。

还有一段 `knowledge`：知识库侧的结果分布（`by_status` 答了还是拒了、
`by_failure_type` 失败类型、`by_reason` 拒答原因归一后的 Top N）。
HTTP 200 只说明"服务正常"，看不出**答了还是拒了**——而拒答原因正是回答质量的那一半
（缺哪条证据、哪个时间对不上）。RAG 服务在另一个进程里，它的 trace 这里看不到，
Agent 拿到的 `status` / `failure_type` / `reason` 就是最省事的观测口径。

两点说明：`/metrics` 自身不计数（避免看指标污染指标）；**多 worker 时指标按进程独立**，
与 sqlite 会话锁同理——要汇总需要各 worker 各自暴露，或改用 Redis 后端。

## 用量与成本

每次问答的 token 与成本会同时出现在四处，口径一致：

| 位置 | 内容 |
|---|---|
| SSE 事件 `/stream` | 每步 `llm_token_usage`（含累计），结束 `usage_summary` |
| `/invoke` 响应 | `usage`：tokens / calls / `cost_cny` / `cost_display` |
| `/v1/chat/completions` | 标准 `usage`；末尾 chunk 也带 usage（`stream_options.include_usage` 的约定） |
| `/metrics` | `usage` 累计（含失败请求——失败同样烧 token） |

实测一次知识库问答：

```json
{"prompt_tokens": 1565, "completion_tokens": 119, "total_tokens": 1684,
 "calls": 2, "cost_cny": 0.004082, "cost_display": "¥0.004082", "duration_ms": 5342.8}
```

单价可配（默认 deepseek-chat 标准价，**会随官方调价过时**）：

```text
LLM_PRICE_PROMPT_PER_MTOK=2.0      # 输入，元/百万 tokens
LLM_PRICE_COMPLETION_PER_MTOK=8.0  # 输出，元/百万 tokens
```

实现要点：用量通过 **contextvar** 归属当前 run，并发请求各记各的账；`call_llm` 的返回类型
仍是字符串（不破坏既有调用方），计量器跟着协程上下文走；`run_agent` 在 `finally` 里汇总，
失败请求的成本同样可见。

## 导入自己的文档

```powershell
# 导入单个文件或整个目录到指定知识库（别名或名称）
uv run react-agent ingest .\my_docs\报告.md --kb financial_report
uv run react-agent ingest .\my_docs --kb contract
# 导入到全新知识库
uv run react-agent ingest .\notes --kb mykb
uv run react-agent ask "部署口令是什么？"     # 需把 .env 的 RAG_MCP_DEFAULT_KB 设为 mykb，或提问时指明
uv run react-agent serve                       # 导入后重启服务加载新索引
```

- 支持 `.md` / `.markdown` / `.txt`；重复导入（文件名 + 内容哈希相同）自动跳过。
- **增量索引**：重建时按"文本哈希 + 向量空间一致"复用旧向量，只给新增/改动的块算 embedding；
  `reindex` 在内容未变时是秒级（实测 22 个片段全部复用、0 次嵌入调用）。
- 导入时会按**当前嵌入配置**（默认 Ollama qwen3-embedding:0.6b）建向量；换模型后记得
  `react-agent reindex`，否则新文档与旧索引不在同一向量空间。

## 管理知识库

```powershell
uv run react-agent kb list              # 名字、别名、文档数、活跃片段数、向量空间
uv run react-agent kb info contract     # 文档明细 + 索引版本（* 标记当前活跃）
uv run react-agent kb delete mykb       # 预览：会删什么
uv run react-agent kb delete mykb --yes # 确认删除
```

`kb list` 实测：

```text
NAME               ALIAS              DOCS CHUNKS  VECTOR SPACE
财务报告           financial_report      1      9  ollama / qwen3-embedding:0.6b / 1024d
合同条款           contract              1     13  ollama / qwen3-embedding:0.6b / 1024d
```

删除的语义（都验证过）：

- **不加 `--yes` 只预览**，返回码非 0，数据不动；
- DB 记录靠外键级联删除（文档、片段、索引版本、问答与失败报告）；
- **对象文件只删没人引用的**：两个知识库导入同一份内容时共享 `objects/<sha256>`，
  删其中一个不会动那份文件；
- 同步移除 `runtime_manifest.json` 里的条目，否则 `eval` 与联调 Demo 还会去找已删的库；
- `CHUNKS` 显示的是**活跃索引**的片段数（历史版本仍在库里，`kb info` 会单独标出总数）。

## 长会话

超过 `CONTEXT_TOKEN_LIMIT` 时，早期对话会被压成结构化摘要，保留最近 `CONTEXT_KEEP_RECENT_MESSAGES` 条原文。

摘要按小节组织，其中 **"已确认的结论"要求保留原文引用编号**（如 `[S1]`）与数字——否则压缩后
模型会忘掉答过什么，或者重复检索同一个问题。

三个实现细节（都踩过坑）：

- 参数**强制关键字传**。早期调用方把 `system_msg` 与初始任务传反了，压缩后系统提示词变成
  一条 user 消息、任务变成 system 提示词——只在长会话触发，日志看不出异常，模型行为却跑偏。
- 保留窗口**向前对齐到用户提问**。按条数硬切会让窗口以 assistant 或工具输出开头，
  模型读到没有提问的残句。
- 压缩**有节流**：压缩本身是一次 LLM 调用，刚压过、消息没长多少时跳过。
  实测一次 3 步问答曾触发 3 次压缩，成本里近一半是重复的摘要费。

## 检索策略（Dense + BM25 + RRF）

默认开启**混合检索**：同一份 chunks 上并行跑两路召回，再用 RRF 融合排序。

| 路 | 作用 | 实现 |
|----|------|------|
| Dense | 语义相似（字符 n-gram / 真实 embedding） | 余弦相似度，全量打分 |
| BM25 | 关键词精确命中（条款号、金额、专有名词、年份季度） | `bm25.py`，CJK bigram 切词，零新依赖 |

- 融合公式 `score = Σ 1/(rrf_k + rank)`（`RAG_RRF_K`，默认 60）：被两路同时命中的片段得分更高。
- **`dense_score` 始终是真实余弦值**，RRF 分只写进 `fused_score` —— 证据门控的 0.20 阈值仍然作用于语义分，
  不会因为 RRF 量纲（约 1/61）而失效。
- 证据门控改为取**全部命中中的最高语义分**，避免"关键词命中但语义很弱"的片段排在第一位时误判拒答。
- 关键词一路没有命中时自动退化为纯 Dense 排序，行为与改造前一致。

- **值型问题必须有值**：问"比例是多少／地址是什么"时，**最相关的那条**证据里必须出现数字、
  地址要素或百分号，否则直接拒答（语义相似只能说明"主题相关"，不能说明"答到了"）；
  "是否约定…金额"这类是非问句不套用该规则。
- **门控阈值跟着"实际使用的向量空间"走**：字符 n-gram 的余弦只有 0.05–0.5，语义向量在
  0.4–0.9，共用一个绝对值必然误判（实测库外问题在 n-gram 下最高 0.112，故确定性阈值取 0.12）。
  注意这里的依据是**索引记录的后端**，不是当前配置：`.env` 写着 ollama、索引却是确定性建的
  时候，仍按确定性阈值判，否则正确证据会被判成"不足"。
- **并列诉求不吃分差门槛**："毛利率和研发费用分别是多少"本来就需要多个片段同时相关，
  分数天然接近（实测 0.409/0.408/0.408），按"谁一枝独秀"判会误拒答；这类问题交给
  句子级要素选择来兜底。
- **嵌入不可用自动降级**：远端（Ollama/云端）取不到向量时，查询与片段一起改用本地确定性向量，
  本次检索标记 `degraded_embedding` 并写进 trace 与 MCP 返回；质量下降但服务不中断。
- 关闭方式：`RAG_ENABLE_HYBRID_SEARCH=false`（回退纯 Dense）。

> `RAG_RETRIEVE_TOP_K` 默认 6。生成器只输出**回答问题所需的最少整句**：
> 单诉求问题 1 句；"毛利率和研发费用分别是多少"这类并列诉求按要素各取 1 句（最多 2 句），
> 每句各自带引用。Demo 用例固定 top_k=1 是为了让单引用答案可比。

## 跨片段比较（多跳的一类）

「哪个季度毛利率最高」这类问题不是"找一句最相关的话"，而是**在多个片段间比较取值**：

```text
证据：Q1 29%、Q2 32%、Q3 35%、Q4 31%（四个独立片段）
答案：2025年第三季度毛利率为35%。 [S3]
      比较明细（毛利率，从高到低）：第三季度 35%，第二季度 32%，第四季度 31%，第一季度 29%。 [S3][S2][S4][S1]
trace：compared 4 candidates on percent: 第三季度 35%(S3)、第二季度 32%(S2)、第四季度 31%(S4)、第一季度 29%(S1)
```

答案分两行：**第一行是极值所在的原文整句**（保证可溯源），第二行是**全部候选的明细**。
只给一个数字，用户无从判断"最高"是怎么得出来的——明细行让每个候选都能回查，
而且明细里的每个数值仍来自原文，事实级校验照旧生效（不因为"可读化"放宽证据要求）。

做法是确定性的，不用 LLM 分解：

1. 识别比较意图：必须同时有「哪个/哪一」和「最高/最低/最大/最小」——
   「最高值是多少」只是普通取值问题，不会误触发；
2. 比较类问题自动加深候选（`RAG_COMPARISON_TOP_K`，默认 12），并且这个深度**同时**作用于检索与融合
   （只放大检索、融合时又按 `retrieve_top_k` 截断的话，等于没放大）；
3. 在候选片段上抽「属性 ↔ 数值」对，只保留属性出现在问题里的那些，按单位分组
   （百分号与金额不可混比，万元/亿元会折算）；
4. 组内取极值，把**该值所在的原文整句**配 `[Sx]` 作为答案，比较依据写进 trace；
5. 可比取值少于 2 个就**直接拒答**，不退回"挑最相关的一句"——那会把某个季度的数字说成"最高"。

两处门槛联动（都实测过）：

- 比较类问题**豁免分差门槛**：四个季度的分数天然接近（实测 0.04 分差），按"谁一枝独秀"判会误拒；
- 比较类问题用**更低的分数门槛**（确定性 0.08 / 语义 0.15）：问题里是"哪个/最高"这类泛化词，
  与具体句子的重合天然偏低。

关闭方式：`RAG_ENABLE_COMPARISON=false`。

## 两跳：先比较，再取该实体的另一个指标

「毛利率最高的季度，营业收入是多少？」是**链式**问题：一跳答不完，
而普通抽取式生成器只会挑"最相关的一句"，很容易挑到错误季度的营收。

```text
Q：毛利率最高的季度，营业收入是多少？
A：2025年第三季度毛利率为35%。 [S3]          ← 第一跳：比较定实体
   2025年第三季度营业收入为100万元。 [S3]      ← 第二跳：在该实体内取属性
trace：compared 4 candidates on percent: … | hop2: 营业收入=100万(S3) on 第三季度
```

拆解规则刻意保守（`multihop.py`）：

1. **前半句有极值词 + 后半句有「多少/什么」**才认作两跳；
   「哪个季度毛利率最高？」只是单跳比较，都不拆；
2. **并列实体**不拆（「各季度营业收入分别是多少」是多句合成的地盘），
   但**并列属性**要拆：「营业收入和净利润分别是多少」是合法的多属性第二跳，按提问顺序各出一行；
3. **一句挑两个极值**不拆（「毛利率最高、净利润最低的那个季度」）——没有唯一答案，
   直接拒答并把原因写进失败报告，不让生成器挑一句最相关的冒充结论；
4. 一次检索就够：比较类已把候选加深到 `RAG_COMPARISON_TOP_K`，极值所在片段通常就在里面；
5. 第二跳只在**实体匹配的片段与句子**里取值，实体做了别名归一
   （`Q3` / `第3季度` / `三季度` → `Q3`；`2025年` → `2025`），
   同一实体分散在多个片段时**优先读第一跳胜出的那个片段**；
   实体完全抽不出来时退化为"只读第一跳命中的片段"——绝不跨实体串值；
6. 第二跳显式写了别的时间（「…2024 年的营业收入是多少」）时**不拿胜出实体的值顶上**：
   与第一跳实体冲突就拒答；
7. 任一步凑不齐证据就**拒答**，不退回单跳答案冒充完整回答。

失败原因会分层写进 trace 与失败报告，而不是统一一句"没有句子能回答"：

```text
trace.multihop = {hop1_winner, hop2_followup, missing_attributes,
                  failure: "no evidence for 研发费用 on 第三季度" | "the follow-up asks for 2024 but the winning entity is 2025 Q3"}
```

关闭方式：`RAG_ENABLE_MULTIHOP=false`（关闭后这类问题会退回普通单跳生成）。

## 区间比较：A 比 B 增长多少（差值 + 百分比 + 可重算）

「第三季度比第二季度增长多少」既不是检索也不是极值比较，而是**算术**：

```text
2025年第三季度营业收入为100万元。 [S3]
2025年第二季度营业收入为90万元。 [S2]
第三季度营业收入较第二季度增长10万元，增幅11.11%。 [S3][S2]
```

前两行是原文（可溯源），第三行是派生结论——它**不在任何原文里**，所以校验方式也不同：
不走字面匹配，而是从被引用的片段里重新取两个值、重新算一遍，对不上就 `verification_failed`
（`DeltaClaimVerifier`）。这条路径是"生成与校验成对设计"的样板：算出来的数，只能用重算来验。

边界一次说清（`delta.py`，宁可拒答也不给一个"看起来对"的数）：

| 情况 | 处理 |
|---|---|
| 基期为零 | 不给百分比，注记「基期为零，不计增幅」 |
| 基期为负（亏损） | 不给百分比，注记「基期为负」——负基期的"增长率"没有公认口径 |
| 两期相等 | 输出「持平，差值为零」，不写 0% |
| 指标是百分比 | 差值是「**个百分点**」，相对增幅另算：`31% vs 35%` → 差 4 个百分点、相对降幅 11.43% |
| 单位不同（% vs 金额） | 拒答：百分比与金额不能相减 |
| 两侧是同一实体 | 拒答：自己减自己没有意义 |
| 问句里出现多个指标 | 拒答：不确定算哪个 |
| 任一侧取不到值 | 拒答，并指出缺哪一侧 |
| 问"增长"但数据是下降 | **按事实答下降**（不顺着提问编方向） |

### 排名区间比较：「最高的比第二名高多少」

「毛利率最高的季度比第二名高多少」是**极值 + 区间**的复合问句。它不需要交给模型拆解：
"第二名"是排序，排序正是比较器已经做过的事——取排名前两名做差即可：

```text
2025年第三季度毛利率为35%。 [S3]
2025年第二季度毛利率为32%。 [S2]
第三季度毛利率较第二季度增长3个百分点，相对增幅9.38%。 [S3][S2]
```

只在问句**没有点名具体实体**时才走这条路（"第三季度比第二名高多少"点名了第三季度，
交给普通区间比较/各自拒答，不让排名逻辑抢答）。

**为什么复合问句不交给模型？** 边界是这样划的：模型可以参与**分类与改写**
（这句话在问什么、该查哪个库），不能参与**取数与计算**——数字一旦出自模型，
"每个结论都能回查原文"的保证就没了，重算校验也失去对象。而上面这类复合问句的难点
其实是排序而不是语言，确定性原语（比较 → 排名 → 做差 → 重算）已经覆盖；
真正需要语言理解的残余部分（指代、口语化表述）由 Agent 层的改写提示词承担，
且改写结果仍要过同一套确定性执行与校验。

关闭方式：`RAG_ENABLE_DELTA=false`。

## 实体识别：时间 / 机构 / 产品（粒度匹配）

比较与两跳都要"锁定同一个实体"，而同一件事在文档与提问里写法常不同：

```text
文档：华兴科技有限公司        提问：华兴科技
文档：星辰 X200 营业收入…     提问：X200 的营业收入…
文档：2025Q3 / 第3季度        提问：第三季度
```

`entities.py` 做确定性归一：季度/年份归一成 `Q3`/`2025`；机构去掉「有限公司/股份/集团/委员会」
等后缀；产品做**两级比对**——型号必须相同，两边都写了品牌时品牌也要对得上：

```text
X200            ≡ 星辰 X200      # 提问常省略品牌
星辰 X200       ≠ 月华 X200      # 同型号不同品牌是两个产品
星辰 Air        ✓                # 没有型号的产品名：中文品牌 + 英文名
报告 Report     ✗                # "泛指词 + 英文"不是产品
```

粒度匹配允许"短的一侧是长的一侧的前缀或后缀"，但至少 3 个字符——`星辰` 太短，不算匹配。
品牌前缀里的时间词与修饰字会被剥掉（"第三季度星辰 X200" 的品牌是"星辰"），
已知代价：以比较词开头的真实品牌（如"比亚迪"）会被削成"亚迪"——两边同样削，匹配仍自洽。

识别结果是**行标签的来源**：比较明细、两跳的实体锁定都用它。
这也是"多个产品/多家公司横比"能读得懂的前提——只有年份标签时，明细行会变成一串重复的 "2025年"。

## 答案校验：引用 + 事实级数字

答案要过三道确定性校验（`verifier.py`）：

| 校验 | 检查什么 |
|---|---|
| 引用格式 | 有没有 `[Sx]`、编号是否在当前证据集内、有没有无引用的断言 |
| 引用支撑 | 断言与引用片段的字符 bigram 覆盖率 |
| **事实级数字** | 数字**是否属于这个属性**（`factcheck.py`） |

第三道是新增的，因为只查"数字在不在引用里"会漏掉两类真实错误：

```text
证据：2025年第三季度毛利率为35%。研发费用为8万元。
答案：2025年第三季度毛利率为8万元。 [S1]     ← 数字都在证据里，但配错了属性
答案：保密义务继续有效五年。 [S1]             ← 原文是"三年"，中文数字以前不检查
```

做法：在**答案与证据两侧**都抽「属性 ↔ 数值」对再按属性对齐；中文数字（三年/三十日）归一化；
`100万元` ≡ `100万` 但 `8元` ≠ `8万元`。属性词抽不准时**退回存在性检查**，
宁可漏报也不误报——48 条用例验证过没有把正确答案判失败。

## 嵌入模型（可切换，默认本机 Ollama）

检索质量主要由嵌入模型决定。四种后端都能选，改 `.env` 后执行一次 `reindex` 即可：

| 预设 | `RAG_EMBEDDING_PROVIDER` | 模型 | 维度 | 特点 |
|---|---|---|---|---|
| **默认** | `ollama` | `qwen3-embedding:0.6b` | **1024** | 真实语义、全离线；CPU 单次查询约 1.5–4.6s，首次加载约 85s |
| 高精度 | `ollama` | `qwen3-embedding:4b` | **2560** | 精度更高，显存/内存占用与延迟更大 |
| 云端 | `openai-compatible` | 任意（如 `text-embedding-3-small`） | 按模型（1536 等） | 速度快、按量计费；需 `RAG_EMBEDDING_API_KEY` |
| 离线兜底 | `deterministic` | 字符 n-gram | **384** | 零依赖、毫秒级，但只认字面重合，适合 demo/测试 |

切换步骤（**换模型必须重建索引**，向量空间不同不能混用）：

```powershell
# 1) 改 .env 里的 PROVIDER / MODEL / DIMENSIONS 三行（见 .env.example 的注释块）
# 2) 重建索引
uv run react-agent reindex              # 全部知识库
uv run react-agent reindex --kb mykb    # 只重建某个
# 3) 确认配置与索引一致
uv run react-agent doctor
```

两个安全设计：

- **查询期永远按索引记录的 provenance 建客户端**，不会用当前 `.env` 的模型去查另一个向量空间；
  维度对不上会直接报错并提示改哪个变量，而不是静默降级。
- `doctor` 会对比「当前配置」与「活跃索引」，不一致时打 `[WARN]` 并提示跑 `reindex`。
- 走 Ollama 时必须让它看到模型目录：`$env:OLLAMA_MODELS = "E:\Models"` 后再启动 `ollama serve`。

## 配置要点

所有配置集中在仓库根 `.env`（模板见 `.env.example`）。**路径类配置无需填写**：

| 配置 | 默认值 | 说明 |
|------|--------|------|
| `SESSION_BACKEND` | `memory` | 三选一：`memory` 纯内存零依赖（重启丢失）／`sqlite` 落本地库**重启仍可接着聊**／`redis` 多实例共享 |
| `SESSION_SQLITE_PATH` | `<仓库根>/data/agent_sessions.sqlite3` | 仅 `SESSION_BACKEND=sqlite` 时才需关心 |
| `RAG_MCP_ENABLED` | `true`（serve/CLI 默认） | 置 `false` 则只加载本地文件工具，便于单独调试 |
| `RAG_MCP_PYTHON` | 自动 = 当前 venv 的 `sys.executable` | 想对接外部 RAG 时才显式覆盖 |
| `RAG_MCP_PROJECT` | 自动 = `<仓库根>/packages/rag` | 同上 |
| `RAG_MCP_DATA_DIR` | 自动 = `<仓库根>/data/rag` | 首跑自动创建并 seed |
| `WORKSPACE` | 自动 = `<仓库根>/workspace` | 文件工具白名单目录 |
| `MAX_OBSERVATION_CHARS` | `2000` | 单次工具 observation 上限 |
| `LLM_PRICE_PROMPT_PER_MTOK` | `2.0` | 输入单价（元/百万 tokens），影响 usage.cost_cny |
| `LLM_PRICE_COMPLETION_PER_MTOK` | `8.0` | 输出单价（元/百万 tokens） |
| `RAG_MCP_TOOL_TIMEOUT` | `60` | 适配 RAG 内部 LLM 重写 |
| `RAG_ENABLE_HYBRID_SEARCH` | `true` | 关掉则回退纯 Dense 检索 |
| `RAG_RETRIEVE_TOP_K` | `6` | 最终证据条数；越大答案越长、引用越多 |
| `RAG_RRF_K` | `60` | RRF 融合常数，越小越偏向头部名次 |
| `RAG_EMBEDDING_PROVIDER` | `ollama`（工程默认，代码默认 `deterministic`） | 四选一，见上一节 |
| `RAG_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | 换模型后必须 `reindex` |
| `RAG_EMBEDDING_DIMENSIONS` | `1024` | 必须与模型一致（0.6b=1024、4b=2560、n-gram=384） |
| `RAG_EMBEDDING_TIMEOUT_SECONDS` | `120` | Ollama 首次加载模型约 85s |
| `RAG_ENABLE_VECTOR_CACHE` | `true` | 按索引版本缓存向量矩阵，避免每次查询重读全表 |
| `RAG_ENABLE_COMPARISON` | `true` | 跨片段比较（哪个季度最高）；关闭后这类问题退回普通生成 |
| `RAG_COMPARISON_TOP_K` | `12` | 比较类问题的候选深度（同时作用于检索与融合） |
| `RAG_ENABLE_MULTIHOP` | `true` | 两跳（先比较定实体、再取另一属性）；关闭后退回单跳生成 |
| `RAG_ENABLE_DELTA` | `true` | 区间比较（A 比 B 增长多少）；关闭后退回普通生成 |
| `RAG_EMBEDDING_FALLBACK` | `deterministic` | 远端嵌入不可用时自动降级为本地向量（`error` 则直接报错） |
| `RAG_EVIDENCE_MIN_SCORE` | 按后端自适应 | 确定性 0.12 / 语义 0.20；两种向量空间量纲不同，不能共用一个阈值 |
| `RAG_EVIDENCE_MIN_MARGIN` | 按后端自适应 | Top-1 与其余候选的平均分差下限：确定性 0.06 / 语义 0.14；用于拒绝"都沾边但都不对题" |

## 代码风格

- 注释与文档串用中文；引用中文术语统一用「」，不用英文引号包裹中文；
- 模块 docstring 写**职责 + 机制/边界**，不写"当初为什么这样做"的回顾式叙事
  （演进理由放 `CHANGELOG.md`）；
- 行内注释解释**为什么**，不复述代码在做什么；边界与反例优先写清楚；
- 面向用户的文案用陈述句，不用设问句、感叹号或"千万别"这类口语强调；
- 提交信息用 `type(scope): 摘要`，type ∈ feat / fix / test / docs / chore / refactor。

## 测试与静态检查

```powershell
uv run ruff check .            # 静态检查（全仓库）
uv run ruff format --check .   # 格式检查
uv run pytest -q               # 建议分别在 packages/agent 与 packages/rag 下运行
# 真实 MCP 子进程集成测试（默认 skip，需显式打开开关）
cd packages/agent; $env:RAG_INTEGRATION='1'; uv run pytest tests/test_mcp_bridge.py -k integration
```

质量基线（**48 条端到端用例**，路由 / 答案 / 引用 / 原因 四项指标）：

```text
uv run react-agent eval                     # 全部用例
uv run react-agent eval --filter finance --verbose
uv run react-agent eval --json              # 机器可读，便于 CI 比对
```

> 评测与服务共用同一个 SQLite 库（单写者）：**跑评测前先停掉 `react-agent serve`**，
> 否则两边抢写锁，评测会在每次写入上等 30 秒，看起来像"卡住"。

判分口径（`evidence_reflective_rag.scoring`，与 demo 回归测试共用）：答案按**事实集合**
比较——行序与引用编号允许变化（多句合成按要素顺序输出，引用编号随检索排序变化），
但每条事实必须一字不差、且各带至少一个引用（比较明细行可以覆盖多个片段）。
这样既不会因排序差异假失败，也不会漏掉真实回归。

**原因**这一项针对拒答用例：拒答不能只给一个失败类型（"证据不足"），
必须说清缺什么——用例用 `expected_failure_reason` 声明期望的原因片段，
评测会检查它确实出现在失败报告里。

当前：**48/48**（Ollama `qwen3-embedding:0.6b` 与确定性嵌入各跑一遍）；`packages/agent`
**160 passed / 1 skipped**（跳过的是需 `RAG_INTEGRATION=1` 的真集成用例），
`packages/rag` **422 passed**。

三种会话后端都有单测覆盖：`test_budget.py` / `test_lock.py` 覆盖 Redis 路径，
`test_memory_budget.py` 覆盖内存路径，`test_sqlite_budget.py` 覆盖 SQLite 路径（跨实例持久化）。

## 架构与更多细节

- Agent 侧说明：[packages/agent/README.md](packages/agent/README.md)
- RAG 侧说明：[packages/rag/README.md](packages/rag/README.md)
- MCP 集成方案：[packages/agent/docs/mcp-rag-integration-plan.md](packages/agent/docs/mcp-rag-integration-plan.md)
- 阶段汇报：[packages/agent/docs/stage-report.md](packages/agent/docs/stage-report.md)

## 故障排查

在线接口现在会把失败翻译成**可操作的原因 + 修复建议**，不再是笼统的 `500 server error`：

| 现象（HTTP） | 含义 | 处理 |
|---|---|---|
| 500 提示 `DEEPSEEK_API_KEY` / `CHAT_URL` | 配置缺失 | 在仓库根 `.env` 填写后重启 |
| 502 `HTTP 401/403` | API Key 无效或无权限 | 更新 `.env` 的 Key |
| 429 | LLM 限流或额度不足 | 稍后重试 / 检查余额 |
| 503 无法连接 LLM | 网络不可达或 `CHAT_URL` 写错 | 检查网络与 `CHAT_URL` |
| 504 调用超时 | LLM 响应慢 | 调大 `.env` 的 `LLM_TIMEOUT` |
| 429 步骤预算用尽 / 400 达到最大步数 | 任务太复杂 | 调大 `MAX_STEPS` 或拆分任务 |
| 503 RAG 知识库不可用 | MCP 子进程异常 | 跑 `uv run react-agent doctor --full` |

先用 `uv run react-agent doctor --full` 自检（依赖 / LLM 配置 / 会话后端 / 知识库 / MCP 握手），
再定位问题会快很多。

## 会话持久化（可选）

默认 `memory` 后端重启即失。想"重开窗口还能接着聊"，把 `.env` 改为：

```powershell
SESSION_BACKEND=sqlite
# 可选：指定库文件位置，默认 <仓库根>/data/agent_sessions.sqlite3
# SESSION_SQLITE_PATH=
```

已验证跨进程保留（新进程仍能读回上一个进程的对话历史）。

> 已知边界：没有成本/延迟面板（`/metrics` 只统计路由与延迟，成本随 `usage` 事件回流，
> 但没有聚合看板）；sqlite 后端的锁仅进程内有效（多实例请用 `redis`）。
> 语义嵌入默认已启用（Ollama `qwen3-embedding:0.6b`），确定性 n-gram 仅用于离线复现；
> 抽取式生成器按**要素**取句（单诉求 1 句、并列诉求各 1 句），不再是"每个命中片段各抽一句"。
> 完整的审计结论、遗留问题与阶段进度见 [`CHANGELOG.md`](CHANGELOG.md)。
