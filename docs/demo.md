# 固定演示与面试手册

文档口径更新于 2026-11-18；固定演示与历史实测按各自版本复现，当前分支验证口径统一见 [README §6](../README.md#6-验证与质量门禁)。原定位表述于 2026-11-17 更新。

## 准备阶段与冻结范围

准备标签为 `interview-v1`，原始三幕演示标签为 `demo-v1`；标签更名时所指提交保持不变。冻结运行时实现为 `fb94e12`，当前分支另含门控信号、父块不生成向量及审计字段的局部修复。

冻结版本仅处理已声明能力的可复现缺陷、演示阻断与文档事实错误。精排消融、HNSW 独立图、多轮会话及业务扩展按 README §8 的触发条件另行评估。

## 版本与证据约定

标签采用 `demo-vN` / `interview-vN`，固定证据采用类型加 `vN`；真实模型报告默认输出 `reports/eval-vN.md` 与同编号 JSON，并保留生成时间。新增实测须关联提交、样本、模型/替身、日期和环境。

| 对象 | 固定版本与事实 | 证据 |
|---|---|---|
| 演示标签 | `demo-v1` 指向含最终证据的提交；`demo-v1.json` 的 `source_commit` 标识实现提交；证据提交仅加入报告 | `reports/samples/demo-v1.json` |
| 收尾前基线 | `98d678a` | Git 历史；真实模型原样例 `reports/samples/eval-v1-qwen3-4b.{json,md}` |
| 冻结回归 | `fb94e124603524db18327b1b6f43b5ec1e557412`；本机 Python 3.13.14；214 用例，212 passed / 1 skipped / 1 deselected，覆盖率 93.53%；Ruff/格式/mypy/锁文件通过，正向门禁通过、劣化 exit 1 | `reports/verification/closeout-checks-v1.md`；测量日期见原始记录 |
| 冻结门禁 | 固定合成语料、确定性模型端口与真实 PG/Redis | `reports/verification/closeout-eval-v1.json`、`reports/verification/closeout-degraded-v1.json` |
| 容器验收 | 独立新卷项目完成新镜像构建、0004 迁移、production HTTP 验收和重启回查；模型为 contract-model HTTP 替身 | `reports/verification/closeout-container-v1.md` |
| 原测量镜像 | 展示名 `youju:demo-v1`；ID `sha256:697e66ac13b2bc79a38eb6b76d8b445ea68fe54239a633052692223e3f84a968`，构建提交保持不变 | 容器验收记录 |
| 历史真实模型/负载 | 样本、日期、模型、环境与指标集中见 README §6.3 | `reports/verification/load-v1.json`；部署与硬件见 `reports/verification/load-v1.md` |
| 当前分支 | 测试数量与覆盖率引用 README §6 的“当前分支实测”列，和冻结记录分别使用 | [README 验证矩阵](../README.md#6-验证与质量门禁)；工作树含门控、父块嵌入、审计字段与文档修复，未提交；测试结果见 README §6 |

标签保留历史目录快照，当前分支按版本号归整证据。旧测试汇总和修复前堆栈可从 `demo-v1` 标签取回；临时输出默认忽略，仅明确列入 `.gitignore` 白名单的固定证据可提交。

## 文档与证据导航

- `README.md`：产品、架构、部署、接口、验证与已知限制。
- `docs/demo.md`：演示步骤、面试叙事与简历表述。
- `reports/samples/`：固定演示与真实模型逐题样例。
- `reports/verification/`：回归、容器、门禁及负载条件和逐请求数据。
- `reports/verification/closeout-manifest-v1.json`：必要证据的可移植内容哈希；清单仅列保留文件。

## 在 PowerShell 复现

先在独立本地 checkout 执行 `git checkout demo-v1`、`uv sync --frozen --extra test`。要求 Python 3.12+、带 pgvector 的 PostgreSQL 与 Redis；数据库必须已迁移到 0004，应用测试角色须为非 superuser / NOBYPASSRLS。不可使用管理员角色跑 RLS 验证。

```powershell
# 默认测试服务：127.0.0.1:55432/youju 和 127.0.0.1:56379/0。
# 使用其他独立测试实例时，先设置 YOUJU_TEST_DATABASE_URL / YOUJU_TEST_REDIS_URL。
# 测试会创建独立租户与知识库；仅对专用测试库执行，不连接业务生产库。
uv run pytest tests -q -m "not live" --cov=youju --cov-report=term --cov-fail-under=85
uv run python -m tests.eval.gate --enforce --json-out reports/local-eval.json
uv run python -m tests.eval.gate --degrade --enforce --json-out reports/local-degraded.json
# 上条必须退出 1 且包含 GATE_BLOCKED；不能把连接失败当作门禁有效。
uv run python -m scripts.demo_release --out reports/local-demo.json
```

从零准备数据库与受限角色，按 README §5/CI 的迁移及授权步骤执行。Bash/WSL 可使用 `make container-verify`；先按 README 构建镜像，完整构建、迁移、重启持久化流程见 `.github/workflows/ci.yml`。

演示使用 `tests.support` 的确定性模型端口和固定语料，实际执行 PG/pgvector 混合检索、RLS、Redis、校验、发布与运行记录。每次运行创建独立租户/库，Key 不写入输出；证据适用范围见下方“证据边界”。

## 三幕讲解（约五分钟）

演示使用固定语料与确定性模型替身；对应日期、提交与完整响应见 `reports/samples/demo-v1.json`。

| 幕 | 操作 | 展示内容与断言 |
|---|---|---|
| 正常问答 | 上传“第三季度营业收入 100 万元”，查询收入，再重复提问 | `normal.status=success`、`[S1]`、字符区间、run_id；缓存命中仍有完整证据且 run_id 不同；历史 run 和原件 SHA256 可回查 |
| 错误拦截 | 在含 100/90 两期收入的库中问增长多少，替身只返回两条原文事实 | `intercepted.failure_type=incomplete_answer`、`answer=null`，保留证据；正确差值/百分比放行见 `test_incomplete_answer.py` |
| 更新失败旧版继续服务 | 同名更新为 777 万元，在嵌入阶段注入错误，再发未预热新问句 | `UpstreamError`、内容指纹不变、旧 ready 文档仍在；查回原值，`usage.cache` 非 hit；证据字段为 failed_update 与 old_version_uncached_answer |

## 实现中的关键处理

- 相同原件重传保留已有 ready 状态；新原件先进入 pending，原件继续按内容寻址去重。
- 换模型重建在准备已有文档失败时标记本次上传失败，并将 ModelError 转为 UpstreamError；`_prepare` 统一解析、切块与子块嵌入，空文档准备失败即中止发布。
- 依赖边界、并发重建与事务范围统一见 README §8。

## 证据边界

| 结论 | 证据 | 不覆盖 |
|---|---|---|
| 固定演示可稳定复现问答、拦截与更新失败路径 | `scripts.demo_release`；`reports/samples/demo-v1.json` 顶层 mode 指明确定性替身 | 真实模型准确率；usage.model 是测试配置快照 |
| 固定合成集可拦截链路退化 | `tests/eval/gate.py` 与上述正反门禁文件；样本口径见 README §6.2 | 客户语料或真实模型泛化、精排真实服务消融 |
| 规则可拦截已有引用/数值/方向/完成度错误 | `test_traceability.py`、`test_units_and_relations.py`、`test_incomplete_answer.py` | 任意语义证明；文档沉默检查只覆盖召回证据；误拒与漏检见 README §8 |
| 更新准备失败时旧版仍可查询 | `test_document_lifecycle.py`、`test_cache_contract.py`；演示的新问句排除缓存命中 | 跨整个重建生命周期的快照锁、building 残留清理和并发模型切换串行化；同内容不同文件名的独立版本系统 |
| 受限角色与 FORCE RLS 约束行可见性 | `test_postgres_store.py`；角色与 RLS 断言 | 独立 ANN 图；HNSW 后过滤与扩展条件见 README §8 |
| 容器可完成构建、迁移、HTTP 与重启回查 | `.github/workflows/ci.yml` 与冻结容器记录，使用 HTTP 替身 | 真实推理效果、OTLP 实际导出、完整恢复和 HA/客户容量验收 |
| 真实模型与负载表现按固定样本报告 | README §6.3 的日期、样本、模型与证据路径 | 小语料以外效果；冷查询推理与热缓存吞吐需分列，负载条件见 README §8 |
| 在线 run/document ID 属于测量时的数据库 | 演示 JSON 保存完整离线快照，重跑生成新 ID | 原数据库消失后的在线 ID 回查 |

## 90 秒项目介绍

我做的是一个面向企业制度与经营文档的可核查问答服务。典型场景是员工查询报销时限、查制度条款，或核对经营简报中的收入变化。系统给出结论及原文依据，重算派生数字，并在证据不足或回答未完成时返回具体原因。

检索用 dense 和 BM25 两路召回，子块负责匹配、父块提供上下文，再用加权 RRF 融合排名。生成后检查引用支撑、属性与数值单位绑定，并从证据重算差值或增长率。真实抽检发现了“引用正确但没回答问题”的输出，因此增加完成度检查。

工程上，原件、元数据和索引放在 PostgreSQL/pgvector 中，减少跨存储双写。解析和嵌入成功后才发布；准备失败保留旧版，缓存随内容代数失效，每次请求保存独立 run。验证按协议验证、确定性回归门禁、真实模型抽检和负载抽检分层留证，现场用三幕演示展示正常回答、错误拦截和失败后旧版服务。

## 高频追问与回答要点

| 追问 | 回答要点 | 可展示证据 |
|---|---|---|
| 为什么不用两个独立检索服务？ | 当前优先原件、元数据与索引发布一致性，PG 单库减少跨存储双写；通过 Store 端口保留换出入口 | README §2.2、§8；`adapters/postgres.py` |
| 有引用为什么还会答错？ | 引用解析、属性/数字/单位绑定、派生方向和完成度分别校验 | 三幕第二幕；`test_incomplete_answer.py` |
| 如何证明更新失败后仍能服务？ | 注入准备故障，核对旧 ready 文档及内容指纹，再用未预热问句查旧值 | `demo-v1.json` 的 failed_update、old_version_uncached_answer |
| 事务覆盖哪些步骤？ | 增量发布与全量激活各自事务切换，准备阶段先于发布 | `pipeline.py`、`postgres.py`；证据边界表 |
| 效果和性能如何汇报？ | 按日期、样本、模型与环境展示成功、未完成、拒答；冷查询和缓存命中分别统计 | README §6.3；固定逐题评测与 `load-v1.{md,json}` |

练习顺序：项目介绍 → 三幕演示 → 各主线的设计理由、证据与下一步。简历采用有对应证据的表述。

## 简历版定位与表述

**有据｜企业制度与经营文档可核查问答服务**（个人项目）

面向员工手册、差旅报销制度及经营简报查询，实现答案引用回查、派生数值复算和未完成回答拦截，便于核对结论及依据。业务语料来源与验证范围见证据边界表及 README §6。

- **证据检索：**dense + BM25 双路召回、父子分块与加权 RRF，子块参与匹配、父块提供上下文。
- **回答校验：**引用支撑、属性—数值—单位绑定及派生重算，结合完成度检查，保留证据和失败原因。
- **版本一致性：**原件、元数据与索引同库存储，准备后事务发布；历史原件回查、内容代数缓存失效与独立 run；准备失败时保留旧版。
- **工程验证：**受限角色/FORCE RLS、真实 PG/Redis 回归、正反质量门禁，以及容器迁移、HTTP 和重启回查。

## 四条面试主线

| 主线 | 问题与设计理由 | 验证入口 |
|---|---|---|
| 检索能力 | dense 与词法互补，子块召回后聚合父块，RRF 融合通道排名 | `test_hybrid_retrieval.py`、`test_retrieval.py`；正反门禁 |
| 答案可靠性 | 逐项校验属性/数值/单位/关系、派生计算及完成度 | 规则单测与三幕第二幕 |
| 数据一致性 | 准备后发布、保留历史原件、索引版本/内容代数入缓存键、每请求独立 run | 生命周期与缓存契约；新增两条先红后绿的历史修复见冻结验证记录 |
| 工程验证 | 角色/RLS、分层回归、容器协议与真实负载分别验证 | PG 角色断言、CI、历史逐请求负载；适用范围见证据边界表 |

历史负载的精确值与缓存吞吐口径统一见 README §6.3；原始数据与环境见 `reports/verification/load-v1.{md,json}`。
