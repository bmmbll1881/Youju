# 使用说明

## 1. 前置条件

| 依赖 | 版本/说明 |
|---|---|
| Python | 3.11+ |
| [uv](https://docs.astral.sh/uv/) | 依赖与虚拟环境管理 |
| Ollama + `qwen3-embedding:0.6b` | 默认嵌入后端（可关，见 §6） |
| 在线 LLM（如 DeepSeek） | 仅 `serve` / `ask` 需要；离线 Demo 与评测不需要 |

## 2. 安装与首次自检

```powershell
# 一次安装：两端运行时 + 测试 + 评测依赖，装进同一个 .venv
uv sync

# 配置：复制模板，至少填 DEEPSEEK_API_KEY
Copy-Item .env.example .env
#   编辑 .env，填 DEEPSEEK_API_KEY=...；其余保持默认即可

# 自检：依赖 / LLM 配置 / 会话后端 / 知识库 / MCP 握手
uv run react-agent doctor --full
```

走 Ollama 时必须让它看到模型目录，否则会读默认空目录并报"模型不存在"：

```powershell
$env:OLLAMA_MODELS = "E:\Models"; ollama serve
```

## 3. 启动与调用

```powershell
uv run react-agent serve
#   -> http://127.0.0.1:8000   健康检查 GET /health
#   -> http://127.0.0.1:8000/ui  内置聊天页
```

首跑会自动 seed 四个演示知识库（财务报告 / 合同条款 / 季度经营数据 / 产品线数据）。

```powershell
# 一次性问答
curl -X POST http://127.0.0.1:8000/invoke -H "Content-Type: application/json" `
  -d '{"task":"根据财务报告回答：2025年第三季度营业收入和净利润分别是多少？","session_id":"demo-1"}'

# SSE 流
curl -N -X POST http://127.0.0.1:8000/stream -H "Content-Type: application/json" `
  -d '{"task":"合同是否约定提前终止时需要承担违约责任？","session_id":"demo-2"}'

# 不起服务，直接问一句（自动拉起 RAG 子进程）
uv run react-agent ask "合同是否约定违约金比例？" --session-id cli-1
```

### 3.1 SSE 事件

| 事件 | 何时 | 关键字段 |
|---|---|---|
| `step_start` | 每步开始 | `step` |
| `tool_call` | 模型发起工具调用 | `tool`、`tool_input` |
| `tool_output` | 工具返回（已收缩） | `status`、`truncated` |
| `knowledge_result` | 知识库调用结束 | `status`、`route`、`run_id`、`citations`、`failure_type`、`reason` |
| `llm_token_usage` | 每次 LLM 调用后 | `prompt_tokens`、`completion_tokens`、累计值 |
| `usage_summary` | 结束前 | `total_tokens`、`cost_cny`、`cost_display` |
| `final_answer` | 结束 | `answer`、`elapsed_ms` |

生产环境建议 `EMIT_THOUGHT=false`，避免把模型内心独白下发到前端。

### 3.2 OpenAI 兼容接口

可接 Open WebUI / Chatbox / NextChat 等任意 OpenAI 客户端，本服务不校验 API Key。

```powershell
curl http://127.0.0.1:8000/v1/models

curl -X POST http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" `
  -d '{"model":"deepseek-chat","messages":[{"role":"user","content":"合同是否约定违约金比例？"}]}'
```

约定：

- 会话 id 取请求体 `user`，其次 `X-Session-Id` 头；都没有则视为新会话（`oa-` 前缀）。
- 推理过程以 `reasoning_content` 流式下发（前端渲染为"思考中"）。
- RAG 元信息放在自定义字段 `react_agent`（`citations` / `run_id` / `status`），兼容前端会忽略。
- `usage` 为标准 OpenAI 形状；流式结束的 chunk 也带 usage。

## 4. 导入与管理知识库

管理命令与问答走**不同的链路**：`serve` / `ask` 是两进程 + stdio MCP，
而 `ingest` / `kb` / `reindex` / `eval` / `doctor` 由 CLI 在**单进程**内直接 import
知识库引擎的 `Container` / `Settings`，操作同一个 `data/rag/` 目录。管理操作不经过模型、
不需要进程隔离，直连更简单；代价是它与 MCP 子进程共享同一个 SQLite，
执行期间不要并发跑问答写入（详见 [系统设计](design/architecture.md#1-分层与进程边界)）。

```powershell
uv run react-agent ingest .\my_docs\报告.md --kb financial_report   # 导入单文件到已有库
uv run react-agent ingest .\my_docs --kb contract                   # 导入整个目录
uv run react-agent ingest .\notes --kb mykb                         # 导入到新库

uv run react-agent kb list              # 名字、别名、文档数、活跃片段数、向量空间
uv run react-agent kb info contract     # 文档明细 + 索引版本（* 标记当前活跃）
uv run react-agent kb delete mykb       # 预览：会删什么（返回码非 0）
uv run react-agent kb delete mykb --yes # 确认删除
```

- 支持 UTF-8 纯文本（`.md` / `.markdown` / `.txt` / `.py` / `.json` / `.yml` / `.yaml` / `.example`）与 PDF（`.pdf`）、Word（`.docx`）、HTML（`.html` / `.htm`）。`.example` 对应 `.env.example` 一类；非 Markdown 后缀按整段文本解析，不会把代码里的 `# 注释` 当成标题切分；文件名与内容哈希都相同则跳过（幂等）。
- PDF / DOCX / HTML 分别由 pypdf / python-docx / BeautifulSoup 在内存中抽成纯文本再建索引：原始字节照常入库，文件名与内容哈希不变，不产生中间文件。引用回查到抽取后的文本，**不保留页码与版式，图片不抽取**；DOCX 抽正文段落与表格（表格按行转成 `单元格 | 单元格` 文本），HTML 跳过脚本、样式与 head。扫描件 / 图片型 PDF 抽不出文本时会被拒绝，老版 `.doc` 不支持，HTML 需为 UTF-8 编码。
- **增量索引**：重建时按「文本哈希 + 向量空间一致」复用旧向量，只给新增/改动块算 embedding；
  内容未变时 `reindex` 是秒级（实测 22 个片段全部复用、0 次嵌入调用）。
- 删除语义：DB 记录靠外键级联删除；**对象文件只删没人引用的**（两个库导入同一份内容时共享
  `objects/<sha256>`）；同步移除 `runtime_manifest.json` 条目，否则评测还会去找已删的库。
- 新库要在 Agent 侧可用，需把它写进 `RAG_MCP_KB_ALIASES` 或设为 `RAG_MCP_DEFAULT_KB`，
  改完重启 `serve`。

## 5. 多轮会话与长上下文

同一会话内每轮提问都写进历史，省略式追问会先补全成独立问题再检索：

```text
[轮1] 2025年第三季度营业收入是多少？ -> 2025年第三季度营业收入为100万元，净利润为20万元。 [S1]
[轮2] 那净利润呢？                  -> 2025年第三季度净利润为20万元。 [S1]
```

超过 `CONTEXT_TOKEN_LIMIT` 时，早期对话会被压成结构化摘要，保留最近
`CONTEXT_KEEP_RECENT_MESSAGES` 条原文。摘要中"已确认的结论"会保留原文引用编号与数字，
否则压缩后模型会忘记答过什么、或重复检索同一个问题。

三个实现约束（都有测试钉住）：参数强制关键字传，避免系统提示词与任务错位；
保留窗口向前对齐到用户提问，窗口不以 assistant 或工具输出开头；
压缩有节流，避免一次多步问答反复触发压缩（压缩本身是一次 LLM 调用）。

## 6. 嵌入模型

| 预设 | `RAG_EMBEDDING_PROVIDER` | 模型 | 维度 | 特点 |
|---|---|---|---|---|
| **默认** | `ollama` | `qwen3-embedding:0.6b` | 1024 | 真实语义、全离线；CPU 单次查询 1.5–4.6s，首次加载约 85s |
| 高精度 | `ollama` | `qwen3-embedding:4b` | 2560 | 精度更高，内存与延迟更大 |
| 云端 | `openai-compatible` | 如 `text-embedding-3-small` | 按模型（1536 等） | 快、按量计费；需 `RAG_EMBEDDING_API_KEY` |
| 离线兜底 | `deterministic` | 字符 n-gram | 384 | 零依赖、毫秒级，只认字面重合 |

**换模型必须重建索引**（向量空间不同不可混用）：

```powershell
# 1) 改 .env 的 PROVIDER / MODEL / DIMENSIONS
uv run react-agent reindex              # 2) 重建（全部库）
uv run react-agent reindex --kb mykb    #    或只重建某个
uv run react-agent doctor               # 3) 确认配置与活跃索引一致
```

两个安全设计：查询期永远按**索引记录的 provenance** 建客户端（不会用当前配置的模型去查另一个
向量空间，维度不符直接报错）；`doctor` 对比配置与活跃索引，不一致打 `[WARN]`。

`deterministic` 不是语义模型：实测改写查询命中率 1/3（qwen 为 3/3）。它用于离线复现与降级，
不作为检索质量基线。

## 7. 配置项

所有配置集中在仓库根 `.env`（模板 `.env.example`）。**路径类配置无需填写**，按仓库结构自动推导。

### 7.1 Agent 侧

| 配置 | 默认 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` / `LLM_MODEL` / `LLM_TIMEOUT` | — / `deepseek-chat` / `120` | 在线问答必需 |
| `MAX_STEPS` | `10` | 单次任务最大步数 |
| `MAX_OBSERVATION_CHARS` | `2000` | 单次工具 observation 上限（超限逐级收缩） |
| `MAX_CONCURRENT_RUNS` / `MAX_QUEUE_SIZE` | `10` / `100` | 并发与排队上限 |
| `SESSION_BACKEND` | `memory` | `memory`（重启丢失）/ `sqlite`（可续聊）/ `redis`（多实例） |
| `SESSION_SQLITE_PATH` | `<仓库根>/data/agent_sessions.sqlite3` | 仅 `sqlite` 后端 |
| `SESSION_TTL_SECONDS` | `3600` | 会话过期时间 |
| `RAG_MCP_ENABLED` | `true` | 置 `false` 只加载本地文件工具 |
| `RAG_MCP_PYTHON` / `RAG_MCP_PROJECT` / `RAG_MCP_DATA_DIR` | 自动推导 | 仅对接外部 RAG 时覆盖 |
| `RAG_MCP_STARTUP_TIMEOUT` | `60` | MCP 子进程启动等待（Ollama 首次加载慢） |
| `RAG_MCP_TOOL_TIMEOUT` | 代码 `60`，模板 `180` | 单次 MCP 工具调用超时 |
| `RAG_MCP_DEFAULT_KB` / `RAG_MCP_KB_ALIASES` | `financial_report` / 四个演示库 | 别名解析 |
| `RAG_MCP_MAX_CONCURRENCY` | `2` | RAG 侧 SQLite 单锁，调高只排队不提吞吐 |
| `WORKSPACE` | `<仓库根>/workspace` | 文件工具 `read_file` / `write_file` 的沙箱目录 |
| `ALLOWED_SUFFIXES` | `.txt,.md,.py,.json,.yml,.yaml,.example` | 只约束文件工具的读写；**不是**导入格式。它是 [§4](#4-导入与管理知识库) 导入后缀的子集，PDF / DOCX / HTML 可导入但不由此工具读写 |
| `TOOL_TIMEOUT` | `30` | 本地文件工具超时 |
| `LLM_PRICE_PROMPT_PER_MTOK` / `COMPLETION` | `2.0` / `8.0` | 成本估算单价（元/百万 tokens），随官方调价更新 |

### 7.2 RAG 侧

| 配置 | 默认 | 说明 |
|---|---|---|
| `RAG_ENABLE_HYBRID_SEARCH` | `true` | 关闭则回退纯 Dense |
| `RAG_RETRIEVE_TOP_K` | `6` | 最终证据条数；越大答案越长、引用越多 |
| `RAG_RRF_K` | `60` | RRF 融合常数，越小越偏向头部名次 |
| `RAG_ENABLE_RERANK` | 见模板 | 重排开关 |
| `RAG_EMBEDDING_PROVIDER` / `MODEL` / `DIMENSIONS` | `ollama` / `qwen3-embedding:0.6b` / `1024` | 三者必须匹配 |
| `RAG_EMBEDDING_TIMEOUT_SECONDS` | `120` | Ollama 首次加载约 85s |
| `RAG_EMBEDDING_FALLBACK` | `deterministic` | 远端不可用时降级（`error` 则直接报错） |
| `RAG_ENABLE_VECTOR_CACHE` | `true` | 按索引版本缓存向量矩阵 |
| `RAG_EVIDENCE_MIN_SCORE` | 自适应（确定性 `0.12` / 语义 `0.20`） | 门控阈值，见 [architecture](design/architecture.md#5-检索策略) |
| `RAG_EVIDENCE_MIN_MARGIN` | 自适应（`0.06` / `0.14`） | Top-1 与其余候选平均分差下限 |
| `RAG_ENABLE_COMPARISON` | `true` | 跨片段比较 |
| `RAG_COMPARISON_TOP_K` | `12` | 比较/两跳/区间的候选深度（检索与融合同时生效） |
| `RAG_ENABLE_MULTIHOP` | `true` | 两跳 |
| `RAG_ENABLE_DELTA` | `true` | 区间比较 |

## 8. 观测

```powershell
curl http://127.0.0.1:8000/metrics
```

返回进程内快照：

| 段 | 内容 |
|---|---|
| `requests_total` / `requests` | 总数与按路由、状态码分类的计数 |
| `latency_ms` | p50 / p95 / p99 / max |
| `error_kinds` | 缺 Key / 鉴权失败 / 限流 / 网络不可达… |
| `usage` | 累计 tokens、成本（含失败请求——失败同样烧 token） |
| `knowledge` | `by_status`（答了还是拒了）、`by_failure_type`、`by_reason`（Top N，数字归一） |
| `config` | MCP 状态、会话后端、并发上限 |

`/metrics` 自身不计数（避免看指标污染指标）；多 worker 时指标按进程独立。

一次知识库问答的用量实测：

```json
{"prompt_tokens": 1565, "completion_tokens": 119, "total_tokens": 1684,
 "calls": 2, "cost_cny": 0.004082, "cost_display": "¥0.004082", "duration_ms": 5342.8}
```

## 9. 并发与部署约束

| 约束 | 原因 | 后果 |
|---|---|---|
| `--workers 1` | 每进程在 lifespan 拉起一个 MCP 子进程 | 多 worker = 多份子进程 + 多份 SQLite 连接 |
| RAG 侧串行 | SQLite 单锁 | `knowledge_search` 有效并发约 1–2，调大 `RAG_MCP_MAX_CONCURRENCY` 不提吞吐 |
| 会话锁仅进程内 | sqlite 后端未做跨进程锁 | 多实例请用 `redis` 后端 |
| 评测与服务不同时跑 | 共用同一个 SQLite 库（单写者） | 抢写锁，每次写入等 30s，看起来像"卡住" |

## 10. 故障排查

| 现象（HTTP） | 含义 | 处理 |
|---|---|---|
| 500 提示 `DEEPSEEK_API_KEY` / `CHAT_URL` | 配置缺失 | 在 `.env` 填写后重启 |
| 502 `HTTP 401/403` | Key 无效或无权限 | 更新 Key |
| 429 | LLM 限流或额度不足 | 稍后重试 / 检查余额 |
| 503 无法连接 LLM | 网络不可达或 `CHAT_URL` 写错 | 检查网络与 `CHAT_URL` |
| 504 调用超时 | LLM 响应慢 | 调大 `LLM_TIMEOUT` |
| 429 步骤预算用尽 / 400 达到最大步数 | 任务太复杂 | 调大 `MAX_STEPS` 或拆分任务 |
| 503 RAG 知识库不可用 | MCP 子进程异常 | `uv run react-agent doctor --full` |

| 现象（问答质量） | 常见原因 | 处理 |
|---|---|---|
| 一律拒答，`reason` 说分数不够 | 索引与当前嵌入配置不一致 | `react-agent doctor` 看是否需 `reindex` |
| 换了嵌入模型后答案变差 | 未重建索引，查询用了另一个向量空间 | `react-agent reindex` |
| 新导入的文档问不到 | 服务未重启，索引未重载 | 重启 `serve` |
| Ollama 报"模型不存在" | 未设置 `OLLAMA_MODELS` 就启动 | 设环境变量后重启 `ollama serve` |

排查顺序建议：`doctor --full` → 看 `/metrics` 的 `knowledge.by_reason` → 用 `ask` 复现 →
用 `rag_run_detail`（或 trace）定位到具体节点。

## 11. 会话持久化

默认 `memory` 后端重启即失。想"重开窗口还能接着聊"：

```powershell
SESSION_BACKEND=sqlite
# 可选：SESSION_SQLITE_PATH=<自定义路径>，默认 <仓库根>/data/agent_sessions.sqlite3
```

已验证跨进程保留（新进程仍能读回上一个进程的对话历史）。
