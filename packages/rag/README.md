# Evidence Reflective Trace RAG

> **本包已从独立仓库迁入单仓库工作区** `react-rag-agent`。安装、配置与启动请优先阅读
> [仓库根 README](../../README.md)：`uv sync` 一次装齐两端、评测依赖（RAGAS 等）已统一在根的
> dev 组、`react-agent serve` 首跑会自动调用本包的 `demo.seed_demo` 初始化数据。
> 本文件保留 RAG 侧的模块、建库与评测细节。

面向财务报告和合同条款的可追溯问答 Demo。系统会从 Markdown 文档建索引，通过 LangGraph 完成检索、证据门控、反思重检索、抽取式回答、引用验证和失败归因。检索默认走真实语义嵌入（Ollama `qwen3-embedding:0.6b`，见仓库根 README）；离线 Demo 使用项目内的确定性字符 n-gram 特征，不需要任何外部服务。

## 安装

Python 3.11+。依赖由**仓库根**的 uv workspace 统一管理——在仓库根执行一次 `uv sync`
即可把本包与 Agent 装进同一个 `.venv`，并一并装好测试与 RAGAS 评测依赖
（详见 [根 README](../../README.md)）。若只想单独安装本包：

```powershell
python -m pip install -e .
```

## 一键本地 Demo

从本包目录（`packages/rag`）执行——`demo` 是本包内的模块，不在仓库根：

```powershell
cd packages/rag
uv run python -m demo.run_demo
```

命令会在临时数据目录中创建 SQLite 数据库、导入四份 Markdown 文档、构建索引并运行 `demo/cases.json` 中的全部用例（当前 **48 条**：财务报告 14 条、合同条款 18 条、季度经营数据 10 条、产品线数据 6 条，含成功、拒答、6 条并列多诉求、3 条跨片段比较、4 条两跳（含多属性）、3 条区间比较（含实体别名与百分点口径）、2 条排名区间（第一名 vs 第二名）与 1 条复合极值拒答）。输出包含答案、路由、Run ID、Trace 和失败报告。临时数据会在命令结束时清理。

`demo/cases.json` 是演示与测试数据的单一来源：文档定义、问题、预期路由与预期答案都在这里，`demo/seed_demo.py`、`demo/run_demo.py`、`tests/test_demo.py` 以及 Agent 仓库的联调 Demo 和集成测试都读这一份，改数据只改一处。

要保留数据库和索引：

```powershell
python -m demo.seed_demo --data-dir demo/data
python -m demo.run_demo --data-dir demo/data
```

再次运行 `seed_demo` 会复用当前 manifest 和索引。运行 `--rebuild` 会在同一组知识库内重建索引，不删除已有文档或数据库记录。修改 Demo 文档并想从空库重建时，请指定一个新的空目录，例如 `demo/data-v2`。

## 启动 API

先准备持久 Demo 数据：

```powershell
python -m demo.seed_demo --data-dir demo/data
```

在一个 PowerShell 窗口设置 API 使用同一个数据目录并启动服务：

```powershell
$env:RAG_DATA_DIR = (Resolve-Path "demo/data").Path
$env:RAG_LLM_API_KEY = ""
python -m uvicorn evidence_reflective_rag.main:app --host 127.0.0.1 --port 8080
```

在另一个窗口调用 Demo：

```powershell
python -m demo.run_demo --data-dir demo/data
```

可访问 `GET /health`；问答 API 为 `POST /v1/query`；运行详情、Trace 和失败报告分别可通过 `/v1/runs/{run_id}`、`/v1/runs/{run_id}/failure-report` 查询。

## 评测

启动 API 后，使用本地自定义指标运行基础集：

```powershell
python -m evaluation.run_eval `
  --dataset evaluation/datasets/rag_eval.jsonl `
  --output evaluation/results/baseline.json `
  --base-url http://127.0.0.1:8080 `
  --data-dir demo/data
```

扩展集：

```powershell
python -m evaluation.run_eval `
  --dataset evaluation/datasets/rag_eval_large.jsonl `
  --output evaluation/results/extended.json `
  --base-url http://127.0.0.1:8080 `
  --data-dir demo/data
```

数据集使用逻辑知识库名称，不存固定数据库 ID。评测程序从 `demo/data/runtime_manifest.json` 读取本次生成的知识库和索引 ID，再从当前索引解析参考 Chunk。若有答案样本的 `reference_contexts` 无法匹配当前 Chunk，评测会报错，不会静默跳过该样本。报告包含路由、引用验证、检索召回、有效召回样本数、Run ID 和索引版本。

本地自定义指标不需要 RAGAS、Ollama 或远程 LLM。要额外运行模型评测，先在**仓库根**执行
`uv sync`（RAGAS 等评测依赖已在工作区根 dev 组里，无需单独装 extra），再配置 evaluator：

```powershell
uv sync                                  # 仓库根，dev 组已含 ragas / datasets / pandas
uv run python -m evaluation.run_eval --with-ragas --data-dir demo/data
```

单独使用本包（不通过工作区）时才需要：`python -m pip install -e ".[evaluation]"`。

## 作为 MCP Server 使用

项目内置 stdio MCP Server，可被 ReAct Agent 或其他 MCP 客户端直接调用。
包已在工作区装进共享 venv，直接用 `uv run` 即可（无需手动设 `PYTHONPATH`）：

```powershell
$env:RAG_DATA_DIR = (Resolve-Path "demo/data").Path
$env:RAG_KB_ALIASES = "financial_report=财务报告,contract=合同条款"
$env:RAG_DEFAULT_KB = "financial_report"
uv run python -m evidence_reflective_rag.mcp_server
```

stdout 仅承载 MCP 协议消息，日志与诊断走 stderr。启动时会先校验配置并预热容器，配置错误在握手阶段就会暴露。

暴露的工具：

| 工具 | 用途 | 入参 |
| --- | --- | --- |
| `knowledge_search` | **面向 Agent 的主工具**，按知识库别名/名称/ID 作答并返回稳定契约 | `question`, `knowledge_base?` |
| `rag_health` | 报告数据目录与各知识库就绪状态 | 无 |
| `rag_query` | 低级问答，需传 `knowledge_base_id` | `knowledge_base_id`, `question` |
| `rag_retrieve` | 只检索不生成，用于调试与评测 | `knowledge_base_id`, `query`, `top_k?` |
| `rag_run_detail` | 返回完整 Run、Trace 与 failure report | `run_id` |

`knowledge_search` 的返回契约（`status` 只有 `success` 会携带 `answer` 与 `citations`）：

```json
{
  "status": "success | clarify | abstain | verification_failed | error",
  "knowledge_base": "contract",
  "knowledge_base_id": "kb_...",
  "answer": "任一方提前终止合同，应按照合同约定承担违约责任。 [S1]",
  "citations": ["S1"],
  "route": "success",
  "run_id": "run_...",
  "failure_type": null,
  "evidence": [
    {"citation_id": "S1", "chunk_id": "chunk_...", "score": 0.376, "preview": "任一方提前终止合同，应…"}
  ],
  "message": null
}
```

知识库解析优先级：`kb_` 前缀 ID → 精确名称 → `RAG_KB_ALIASES` 别名 → `RAG_DEFAULT_KB`。都匹配不到时抛错并列出可用知识库及其就绪状态；知识库存在但没有活跃索引时返回 `status=error`，不会静默拒答。

## 测试

```powershell
cd packages/rag
uv run pytest -q        # 144 项
uv run ruff check .     # 零告警（配置见 pyproject.toml）
```

`tests/test_demo.py` 会校验 `demo/cases.json` 里每条 `expected_answer` 去掉引用标记后
能在对应源文档中原样找到——文档改了却忘了改用例，测试会直接失败。

## 检索

默认**混合检索**：Dense（余弦）+ BM25（关键词，CJK bigram 切词）两路召回，用
RRF（`score = Σ 1/(rrf_k + rank)`，默认 `rrf_k=60`）融合排序。

- `RAG_ENABLE_HYBRID_SEARCH=false` 可回退纯 Dense；关键词一路无命中时也会自动退化。
- `dense_score` 始终保存真实余弦值（供证据门控/置信度使用），RRF 分写进 `fused_score`。
- 证据门控看 **rank-1 的语义分**（不是「全部命中的最高分」）：后者会被语料里另一条字面重合的无关片段抬高，让库外问题也能过门控。
- `RAG_RETRIEVE_TOP_K` 默认 6；抽取式生成器对每个片段各抽一句话，调大 top_k 会让答案变长、引用变多。

## 设计范围和限制

- 嵌入后端四选一：`ollama`（默认，qwen3-embedding:0.6b/4b）、`openai-compatible`、`deterministic`、以及通过 Ollama 暴露的本地模型。换模型必须重建索引（`react-agent reindex`），向量空间不同不可混用。
- `DeterministicEmbeddingClient` 使用带符号字符 n-gram 哈希，支持相同数据和配置下稳定复现，也能利用字符重合检索本 Demo 的短文本。它不是语义模型，无法可靠处理真正的语义改写（实测改写查询命中率 1/3，qwen 为 3/3）。
- 检索按索引版本缓存向量矩阵与 BM25 索引：20k 片段实测 9.8s（每次重读全表）降到 127ms。
- 门控阈值按嵌入后端自适应（确定性 0.12 / 语义 0.20）：两种空间的余弦量级不同，共用一个阈值必然误判。
- 远端嵌入不可用时自动降级为本地确定性向量，结果带 `degraded_embedding` 标记（`RAG_EMBEDDING_FALLBACK=error` 可关闭）。
- 端到端评测：`uv run react-agent eval`（48 条用例，路由/答案/引用三项指标，两种嵌入均 48/48）；
  判分按**事实集合**（`scoring.answer_matches`）：行序与引用编号允许变化，每条事实必须一字不差且各带引用。
- 年份和季度会在 Evidence Gate 检查；时间证据不匹配时重试并最终拒答。这个 Demo 故意用 2027 年查询匹配只有 2025 年内容的财务文档，展示时间约束检查，不把拒答计作无答案检索质量的唯一证据。
- 答案生成是句子级抽取：从命中片段里挑**最相关的整句**（coverage/BM25/时间约束/片段语义分四路打分），
  单诉求取 1 句；"A 和 B 分别是多少"会按并列要素各取 1 句，各自带引用；否定表述原样保留。
- 重建索引是增量的：按「文本哈希 + 向量空间一致」复用旧向量，只给新增/改动的块算 embedding。
- 跨片段比较（`comparison.py`）：识别「哪个 + 最高/最低」→ 按同名属性抽多个取值 → 按单位分组取极值；
  答案 = 极值所在**原文整句** + **全部候选明细**（各自引用）。明细让「最高」可复核，数值仍全部来自原文。
- 两跳（`multihop.py`）：「毛利率最高的季度，营业收入是多少」→ 第一跳比较定实体，
  第二跳在该实体的片段/句子里取另一属性；两跳任一缺少证据就拒答。关闭用 `RAG_ENABLE_MULTIHOP=false`。
  实体做别名归一（Q3/第3季度/三季度 同一实体），多属性第二跳按提问顺序逐行输出；
  第二跳写了冲突时间（2024 年 vs 2025 Q3）或一句挑了两个极值时明确拒答，不猜。
- 区间比较（`delta.py`）：「A 比 B 增长多少」→ 两条原句 + 一行差值与百分比。
  派生结论不走字面校验，改由 `DeltaClaimVerifier` **从引用片段重算**；
  基期为零/为负不出百分比、百分比指标的差值报「个百分点」、单位不同与同实体直接拒答。
  排名问句（"最高的比第二名高多少"）取比较器的前两名做差——复合问句先闭确定性，
  模型只做分类与改写，不参与取数与计算。
- 实体识别（`entities.py`）：时间（Q3/2025）、机构（去「有限公司/集团/委员会」后缀）、
  产品两级比对（型号必须同、两边都有品牌时品牌也要同；`X200` ≡ `星辰 X200` ≠ `月华 X200`；
  无型号产品名 `星辰 Air` 也认）。粒度匹配同时用于比较明细的行标签与两跳的实体锁定。
- Verifier 使用引用、词组覆盖、数字和时间规则检查，不等于 NLI 或人工事实审核。
- 默认 RAGAS 评估关闭；它需要额外模型和 embedding 配置，不能作为无网络的默认验收步骤。
