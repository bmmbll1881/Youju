# L0 / L1 详细指导（各 1.5 小时）

配套 [learning-path.md](learning-path.md) 的 L0、L1。每个 0.5 小时块给出**读什么、
看哪一行、预期看到什么**；末尾是验收自测与答案要点。

> 时间不够时的优先级：L0 块 3（亲手问四类问题）> L1 块 2（约束注入）> 其余。
> 这两块错过，后面的门控与推理层会建立在想象上。

---

## L0 地图与可运行环境（1.5 小时）

### 块 1（0.5h）文档速览：只找四个答案

不要通读，按问题定向查找，找到即停。

| 要找的 | 在哪 | 应当能说出 |
|---|---|---|
| 四条执行路径的划分 | `README.md` 「亮点」下的代码块 | 取值 / 比较 / 链式 / 算术，各自产出形态不同 |
| 当前基线数字 | `README.md` 「质量基线」 | eval 48、RAG 377@91%、Agent 166+1skip |
| 为什么两个包不合并成一个进程 | `docs/design/decisions.md` D01 | 崩溃隔离 + 契约集中；代价是单 worker |
| 哪些事明确不做 | `docs/requirements.md` §5 | 多租户/鉴权/分布式/自由生成 |

补一条：`docs/design/architecture.md` 的 §2 流水线图，只记节点顺序，不记细节。

### 块 2（0.5h）环境：跑到 `/health` 为 ok

```powershell
uv sync
Copy-Item .env.example .env        # 首次才需要；已存在则跳过
uv run react-agent doctor --full
```

`doctor --full` 会检查：依赖、LLM 配置、会话后端、知识库就绪、MCP 握手。
**Ollama 没起不算失败**：嵌入会自动降级为确定性向量（日志里带 `degraded_embedding`），
L0 阶段用降级模式跑通完全够。

```powershell
uv run react-agent serve
# 另开一个窗口
curl -s http://127.0.0.1:8000/health
```

预期：`{"status":"ok","mcp":"ready"}`。若 `mcp` 是 `error: ...`，先看 `doctor --full` 的 MCP 段。

> 记住一件事：**改代码必须重启 `serve`**——单 worker、无热重载。后面 L1 的实验都靠重启验证。

### 块 3（0.5h）亲手问四类问题

用内置 UI（<http://127.0.0.1:8000/ui>）或 `curl`，每题记下**原始输出**。

| 类型 | 问题 | 预期形态（关键差异） |
|---|---|---|
| 取值 | `2025年第三季度营业收入和净利润是多少？` | **一行**，两个数字合成一句，一个引用 `[S1]` |
| 比较 | `哪个季度毛利率最高？` | **两行**：结论行 + `比较明细（毛利率，从高到低）：…`，第二行多个引用 |
| 链式 | `毛利率最高的季度，营业收入是多少？` | **两行**：第一行毛利率，第二行该季度营业收入，引用可能相同 |
| 算术 | `星辰 X200 比星辰 X100 的营业收入增长多少？` | **三行**：两条原句 + `…较…增长200万元，增幅50.00%。` |
| 拒答 | `2027年第一季度营业收入是多少？` | 不编数字；返回里带 `reason`，说明缺什么 |

四条路径的差别在**行数与引用数**上，这是后面 L2（证据）、L3（校验）、L4（推理层）的全部伏笔。

### 产出：调用链草图（手写即可）

```text
浏览器/curl
   │  POST /invoke
   ▼
[1] ______________  （FastAPI，packages/agent/api.py）
   │  交给 ReAct 循环
   ▼
[2] ______________  （packages/agent/agent.py）
   │  工具分派 → 格式化 observation
   ▼
[3] ______________  （packages/agent/tool_dispatch.py）
   │  stdio MCP
   ▼
[4] ______________  （packages/rag/src/evidence_reflective_rag/mcp_server.py）
   │  图流水线 → 校验
   ▼
[5] ______________  （返回 status/answer/citations/reason）
```

### L0 验收（3 条，能答上来再进 L1）

1. **四类问题的输出为什么行数不同？**
   答案要点：取值只取一句整句；比较要给出"最高"的依据，所以附全部候选明细；链式计算两步
   各出一句；区间比较的第三行是**派生结论**（差值/百分比），不在原文里。
2. **拒答时用户能知道什么？**
   答案要点：`status=abstain` + `failure_type`（分类）+ `reason`（本次具体原因，如缺哪个时间段）。
3. **基线数字分别是多少，从哪来？**
   答案要点：48/48、377、166+1skip；来自 `react-agent eval` 与两个包各自的 pytest。

---

## L1 端到端一次问答（1.5 小时）

目标不是"读完 agent.py"（638 行），而是能回答：**一次问答穿过哪些环节、契约长什么样、
非 success 时谁在约束模型**。

### 块 1（0.5h）契约：它是被"生成"的，不是被拼的

按顺序读三处，共约 60 行：

| 位置 | 看什么 |
|---|---|
| `mcp_server.py:32–37` | `_STATUS_BY_ROUTE`：内部 4 值 `route` → 对外 5 值 `status`（多一个 `error`） |
| `mcp_server.py:40–48` | `_STATUS_MESSAGES`：非 success 的固定说明文案 |
| `mcp_server.py:183–232` | `_shape_result`：契约**唯一产地** |

读 `_shape_result` 时只抓三件事：

1. `status` 由 `route` 映射而来，映射不到就是 `error`——**内部路由变化不会悄悄改变对外语义**；
2. `answer` / `citations` / `evidence` 只在 `success` 时填充，其余一律置空；
3. `reason` 取自 `failure_report.detail`，是"这一次缺什么"，与 `failure_type`（分类）分工不同。

**必答**：为什么 `clarify` 不能算 `success`？
（提示：`clarify` 表示问题有歧义、需要追问；若映射成 success，Agent 会把"需要澄清"
当成答案，还可能被下游当成事实。）

### 块 2（0.5h）主循环与约束注入：这一小时最值钱

| 位置 | 看什么 |
|---|---|
| `agent.py:560` 起 | `run_agent` 签名：`task` / `session_id` / `max_steps` / `on_event` / `llm_call` |
| `agent.py:315` | `_consume_step`：每轮**先扣预算再调模型** |
| `agent.py:415–420` | 工具返回后的处理：`format_observation` → `constraint_for` → 拼进 observation |
| `tool_dispatch.py:51–68` | `constraint_for`：只有非 `success` 才返回 `[系统约束] …（run_id=…）` |
| `tool_dispatch.py:170–204` | `format_observation`：JSON 序列化 + 逐级收缩 |

三个"为什么"，都是面试会追的：

1. **为什么 observation 用 JSON 而不是 `str(dict)`？**
   Python repr 会转义中文、把嵌套压成一行难解析的文本；JSON 才能让模型稳定读出字段。
2. **为什么超长时逐级收缩，而不是直接截断？**
   截断会得到**不合法 JSON**，模型解析失败比信息变少更糟。所以先裁 `evidence`、再清空、
   最后只留标量字段（`_SHRINK_LEVELS`），实在放不下才退化为纯文本截断。
3. **为什么"证据不足"要用代码写进历史，而不是提示词要求？**
   提示词是软约束，模型会"顺手"用常识补答案；写进历史的是**下一轮一定能读到的输入**，
   且带 `run_id` 可回查。

### 块 3（0.25h）时序图

```text
客户端 → /invoke → run_agent
  ├─ step_start
  ├─ 调 LLM（拿 Thought/Action）
  ├─ tool_call  ──> knowledge_search ──> RAG 图流水线
  ├─ tool_output（observation = JSON + 可选 [系统约束]）
  ├─ knowledge_result（status/route/run_id/citations/failure_type/reason）
  └─ final_answer（answer + elapsed_ms）
```

事件里哪几个字段是"给机器看"的：`route` / `run_id` / `failure_type`；
"给人看"的：`message` / `reason` / `answer`。

### 块 4（0.25h）重锚旧 PDF 的 22 条

```powershell
grep -n "async def run_agent\|def _consume_step" packages/agent/agent.py
grep -n "def safe_path\|class ReadFileInput" packages/agent/tools.py
grep -n "def _find_matching_brace\|def parse_response" packages/agent/parser.py
grep -n "def estimate_tokens\|def maybe_compress" packages/agent/context.py
```

只改行号不够，**这三处结论要改**：

| PDF 说的 | 现在 |
|---|---|
| 加载 Redis 历史 / Redis 预算 | 默认 `memory`；`LocalBudget` + 后端（memory/sqlite/redis）两层，逻辑没变，默认实现变了 |
| 压缩时保留最近 N 条 | 仍然对，但补一条：摘要的"已确认结论"必须保留 `[S1]` 与数字，否则模型会重复检索 |
| 输出完整 Thought | 开关是 `EMIT_THOUGHT`，生产建议关 |

### 两个动手实验（各 5–10 分钟）

**实验 A：给契约加字段**

1. 在 `_shape_result` 的返回字典里加 `"answer_lines": len((run.answer or "").splitlines())`；
2. 重启 `serve`（必须），问一条比较题；
3. 看 SSE 的 `tool_output`：observation 里应当出现该字段。

> 这个实验证明契约是**一处生成、两处消费**：RAG 侧产出 → Agent 侧格式化 → 模型读。

**实验 B：强制拒答，看约束注入**

把某条能答的问题临时改成必然拒答（如问 `2099年第一季度营业收入是多少？`），然后：

- `tool_output` 里应出现 `[系统约束] …（run_id=…）`；
- `final_answer` 不应编造数字，而应说明缺证据；
- `knowledge_result` 的 `reason` 应指出缺哪个时间段。

### L1 验收（4 条）

1. **一次问答经过哪 5 个环节，各自负责什么？**
   要点：API（协议/并发）→ ReAct 循环（预算/解析/历史）→ 工具分派（校验入参、格式化输出）→
   MCP/RAG（检索、门控、生成、校验）→ 返回契约（状态与原因）。
2. **非 success 时，"不要编答案"是谁保证的？**
   要点：`constraint_for` 生成 `[系统约束]`，由 `agent.py:417–420` 拼进 observation；
   是代码路径，不是提示词约定。
3. **契约里 `reason` 与 `failure_type` 为什么不能合并？**
   要点：一个给聚合统计（枚举稳定），一个给本次定位（含参数），混用会让统计维度爆炸或丢失细节。
4. **改 `_shape_result` 后为什么要重启？**
   要点：单 worker、无热重载；不重启就会出现"`ask` 正确、`/invoke` 仍是旧逻辑"的假象。

---

## 常见卡点

| 现象 | 原因 | 处理 |
|---|---|---|
| `/health` 的 `mcp` 为 `error` | RAG 子进程没起来或数据目录没 seed | `doctor --full`，必要时删 `data/rag` 重新置备 |
| 第一次问答特别慢 | Ollama 首次加载模型（约 85s） | 等一次即可，或先用确定性嵌入 |
| `ask` 与 `/invoke` 结果不一致 | 服务还在跑旧代码 | 重启 `serve` |
| 比较题只有一行 | 服务用了旧代码，或 `RAG_ENABLE_COMPARISON=false` | 检查 `.env` 与进程启动时间 |
| 拒答但没有 `reason` | 失败报告未落库（旧数据库缺列） | 删 `data/rag` 重建，或确认迁移已跑 |
