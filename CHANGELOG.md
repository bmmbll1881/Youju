# 更新记录

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 的写法，
版本号采用语义化版本。**本文件只记录对外可感知的变化**；每个阶段的目标、改动与遗留
记在 [docs/progress.md](docs/progress.md)，设计取舍记在
[docs/design/decisions.md](docs/design/decisions.md)。

## 未发布

### 变更

- **文档体系整合**：根目录只保留 `README.md` 与 `CHANGELOG.md`，深度内容迁入 `docs/`
  （需求 / 设计 / 指南 / 阶段记录四类）；
  `packages/agent/docs/stage-report.md`、`packages/agent/docs/mcp-rag-integration-plan.md`、
  `packages/rag/docs/answer-contract.md` 并入新体系，原路径不再存在。
- 根 `README.md` 从 578 行精简为门面与导航，检索策略、推理层、配置表等移到
  `docs/design/` 与 `docs/guides/`。
- 答案契约升到 **v2**：规则从"每条事实恰好一个引用"改为"至少一个引用"，
  并区分事实断言 / 组合行 / 派生行三类。

### 修复

- 修正 7 处与实现矛盾的表述：测试数（`422`/`160`/`144` → 实测 377/166）、
  门控口径（"全部命中的最高分" → rank-1）、比较类分数阈值（已删除该配置）、
  `usage` token 恒为 0（已回流）、抽取式生成"每个片段各抽一句"（已按要素取句）、
  `RAG_MCP_TOOL_TIMEOUT` 默认值、文档路径引用。

## v0.6 — 2026-11-01

### 新增

- `LICENSE`（MIT）与 GitHub Actions：`ruff check` + `ruff format --check` + 两套 pytest +
  RAG 覆盖率报告。
- `/metrics` 增加 `knowledge` 段：`by_status`（答了还是拒了）、`by_failure_type`、
  `by_reason`（数字归一后的 Top N）。
- OpenAI 兼容层的契约测试：会话解析顺序、流式 chunk 形状、usage 形状。

### 变更

- 测试按域合并：RAG 35 → 9 个文件、Agent 19 → 8 个；覆盖率不变（91% / 83%）。
- 生产代码注释规范化：中文术语统一「」，模块 docstring 只留职责与机制，口语化强调改陈述句。

### 修复

- 比较 / 两跳 / 区间问题不再套用余弦分数门槛：归一化余弦可为负（实测 -0.004），
  任何正阈值都会误杀正确证据。

## v0.5 — 2026-11-01

### 新增

- `FailureReport.detail`：记录**本次**失败的具体原因（缺哪个属性、哪个时间对不上），
  与按类型统计的 `root_cause` 分离。
- MCP `knowledge_search` 契约新增 `reason`；Agent 的 `knowledge_result` 事件同步透出，
  并在提示词与运行时约束中转述给用户。
- 拒答用例可声明 `expected_failure_reason`；`react-agent eval` 增加第四项指标「原因」。

### 变更

- 时间相关的原因引用问句原写法（"2027年第一季度"），不再只给内部 token `Q1`。

### 移除

- `Settings.enable_memory`：旧项目遗留、无消费方。

## v0.4 — 2026-11-01

### 新增

- **跨片段比较**：「哪个季度毛利率最高」输出极值原句 + 全部候选明细（各自引用）。
- **两跳**：「毛利率最高的季度，营业收入是多少」先比较定实体，再取该实体另一属性；
  支持多属性（"营业收入和净利润分别是多少"）。
- **区间比较**：「A 比 B 增长多少」输出两条原句 + 一行差值与百分比；
  `DeltaClaimVerifier` 从引用片段重算派生结论，不做字面匹配。
- **排名区间**：「最高的比第二名高多少」取比较器前两名做差。
- **实体识别**：季度/年份归一（`Q3`/`2025`）、机构去法律后缀、产品型号 + 品牌两级比对，
  支持无型号产品名（`星辰 Air`）。

### 变更

- 比较类问题的候选深度由 `RAG_COMPARISON_TOP_K`（默认 12）同时作用于检索与融合。
- 新增配置 `RAG_ENABLE_MULTIHOP`、`RAG_ENABLE_DELTA`（默认均开启）。

### 修复

- 负数未被解析（`净利润为-30万元` 读成 30 万）。
- 「…是多少」被误判为增减问句（`多/少` 命中"多少"）。
- 一句挑两个极值（「毛利率最高、净利润最低的季度」）不再由生成器挑一句作答，改为明确拒答。
- 第二跳写了冲突时间（"2024 年的营业收入"）时不再拿胜出实体的值顶上。

## v0.3 — 2026-10-31

### 新增

- 事实级数字校验（`factcheck.py`）：答案与证据两侧抽「属性 ↔ 数值」对按属性对齐；
  中文数字归一（`三年` → `3年`）。
- 答案多句合成：并列诉求按要素各取一句，各自带引用。
- 用量与成本回流：`/invoke`、SSE、OpenAI 兼容、`/metrics` 四处口径一致。
- 知识库 CLI：`kb list / info / delete`（删除前预览，只删无引用的对象文件）。
- 长会话压缩：结构化摘要保留引用编号与数字，压缩有节流。
- 嵌入自动降级：远端不可用时改用本地确定性向量，标记 `degraded_embedding`。

### 变更

- 增量索引：按「文本哈希 + 向量空间一致」复用旧向量。

### 修复

- 时间证据不匹配仍作答、值型问题无值也作答、并列诉求被分差门槛误拒。

## v0.2 — 2026-10-30

### 新增

- 合并为单仓库（uv workspace）：单 venv、单 lock、路径按仓库结构自动推导。
- 混合检索：Dense + BM25 + RRF 融合，`dense_score` 保持真实余弦。
- 真实语义嵌入（Ollama `qwen3-embedding:0.6b`）与向量缓存（20k 片段 9.8s → 127ms）。
- OpenAI 兼容接口（`/v1/models`、`/v1/chat/completions`，含 SSE）与内置 Web UI。
- `sqlite` 会话后端：重启后可续聊。
- 错误可读化：HTTP 状态码 + 可操作提示。

### 变更

- 默认会话后端改为内存，免 Redis。
- 答案生成改为按要素取最少整句。

## v0.1 — 2026-10-29

### 新增

- MCP stdio 客户端与 `knowledge_search` 最小闭环。
- 非 `success` 状态由代码注入 `[系统约束]`，禁止用常识补答案。
- SSE 增加 `knowledge_result` 事件（`run_id` / `route` / `citations` / `failure_type`）。
- `demo/cases.json` 成为两端唯一的测试数据来源。

### 变更

- 工具执行链改为异步，observation 序列化集中到 `tool_dispatch.py`。
- 工具注册表条目统一携带 `func` / `model` / `description`，提示词由注册表生成。
