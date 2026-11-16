# 固定演示与面试手册（2026-11-16）

## 版本与证据约定

固定标签：`demo-2026-11-16`。标签指向包含最终证据的提交；`demo-2026-11-16.json` 的 `source_commit` 指向已提交的实现版本。后续证据提交只加入报告，不改变运行时代码。不依赖默认分支后续变化复现。当前默认分支已归整文档与证据目录；旧标签保留原始目录快照。

收尾前基线：`98d678a`。原有真实模型效果样例为 `reports/samples/eval-2026-11-15-qwen3-4b.{json,md}`；原有真实负载逐请求数据为 `reports/verification/load-2026-11-16.json`，部署和硬件条件见 `reports/verification/load-2026-11-16.md`。它们是历史实测，本次不冒充重新测量。

本轮最终实测：实现提交 `fb94e124603524db18327b1b6f43b5ec1e557412`；本机 Python 3.13.14，212 passed / 1 skipped / 1 deselected，覆盖率 93.53%；Ruff、格式、mypy、锁文件通过；正门禁通过、劣化门禁按预期退出 1。独立新卷容器项目完成新镜像构建、0004 迁移、production HTTP 验收与重启持久化回查，完整命令及输出见 `reports/verification/closeout-container-2026-11-16.md`。镜像 `youju:demo-2026-11-16` 的 ID 为 `sha256:697e66ac13b2bc79a38eb6b76d8b445ea68fe54239a633052692223e3f84a968`，构建标签记录实现提交。

本轮证据：`reports/verification/closeout-checks-2026-11-16.md` 保存最终检查命令、输出和退出码；`reports/verification/closeout-eval-2026-11-16.json` 与 `reports/verification/closeout-degraded-2026-11-16.json` 保存正反门禁；三幕演示完整响应保存在 `reports/samples/demo-2026-11-16.json`。

## 文档与证据导航

- `README.md`：产品、架构、部署、接口、测试与边界。
- `docs/demo.md`：演示步骤、面试叙事与简历表述。
- `reports/samples/`：一次固定演示及真实模型逐题评测样例。
- `reports/verification/`：最终回归/容器输出、正反门禁及真实负载条件和逐请求数据。
- `reports/verification/closeout-manifest-2026-11-16.json`：必要证据的可移植内容哈希；移除文件不会继续列在清单中。

旧测试汇总及修复前失败堆栈不保留在当前目录；需要审计时可从 `demo-2026-11-16` 标签取回。后续临时评测输出默认忽略，只有明确列入 `.gitignore` 白名单的固定证据可提交。

## 在 PowerShell 复现

先在独立本地 checkout 执行 `git checkout demo-2026-11-16`、`uv sync --frozen --extra test`。要求 Python 3.12+、带 pgvector 的 PostgreSQL 与 Redis；数据库必须已迁移到 0004，应用测试角色须为非 superuser / NOBYPASSRLS。不可使用管理员角色跑 RLS 验证。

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

从零准备数据库与受限角色，按 README §5/CI 的迁移及授权步骤操作；不要仅启动 app 后等待它自动迁移。容器协议验收可在 Bash/WSL 使用 `make container-verify`，先按 README 构建镜像；完整构建、迁移、重启持久化检查以 `.github/workflows/ci.yml` 为准。该拓扑使用 contract-model，验证部署协议，不证明模型效果。本轮最终检查是否重新跑容器，以检查日志为准。

演示使用仓库 `tests.support` 的确定性模型端口及固定语料，真实执行 PG/pgvector 混合检索、RLS、Redis、校验、发布与运行记录。模型替身用于稳定触发错误；不能用此结果声称真实模型准确率。每次运行创建独立租户/库并保留运行记录，Key 不写入输出。响应中的 `usage.model` 沿用测试配置的模型标签，仅是配置快照，并非实际调用该模型的证明；实际模型端口类型以输出顶层 `mode` 为准。输出中的 run/document ID 只在该次数据库存活期间可在线回查；离线审阅直接读 JSON 证据快照，重跑会得到新 ID。

## 三幕讲解（约五分钟）

1. **正常问答**：上传“第三季度营业收入 100 万元”，提问“是多少”。展示 `normal.status=success`、答案 `[S1]`、原文字符区间、run_id；重复提问展示完整证据缓存和不同 run_id。历史 run 与原件 SHA256 均回查断言通过。
2. **错误拦截**：另一库含 100/90 两期收入，要求增长多少，故意让模型只交两条原文事实。展示 `intercepted.failure_type=incomplete_answer`、`answer=null`，证据仍保留。解释“每句有出处”还不足以证明“回答了问题”。派生正确差值/百分比的放行由 `test_incomplete_answer.py` 验证。
3. **更新失败旧版继续服务**：同名更新 777 万元，在嵌入阶段注入错误。展示 UpstreamError、内容指纹未变、旧 ready 文档仍在，再用未预热的新问句查得 100 万元，且 `usage.cache` 不是 hit，证明不是缓存掩盖了索引损坏。

## 实现中的关键处理

- 修复相同原件重传时，保存阶段把 ready 提前改成 pending、失败后又转为 failed 的缺陷。新原件仍先 pending，原件内容寻址去重不变。
- 修复换模型全量重建在处理已有文档时，失败未标记本次上传、ModelError 未转换为 UpstreamError 的路径；复用 `_prepare` 删除重复解析/切块/嵌入逻辑。空文档不再在重建时静默忽略，准备失败就中止发布。
- pipeline 仍复用适配器模型容器、异常与切块函数；不要宣称领域层已完全实现依赖反转。

## 四条面试主线

| 主线 | 问题与设计理由 | 如何验证 | 仍有边界 |
|---|---|---|---|
| 检索能力 | dense 易漏精确词，词法易漏语义；两路召回子块、聚合父块，再以加权 RRF 融合，避免直接相加不同量纲的分数 | `test_hybrid_retrieval.py`、`test_retrieval.py`；80 题/4 库固定门禁，故意劣化必须变红 | 固定题集和 fake 向量说明链路回归，不等于真实模型泛化；RRF 排名与门控使用的分数量纲见 README §3.2；未声称精排增益 |
| 答案可靠性 | 引用存在仍可能张冠李戴、算错数或没答完；属性/数值/单位/关系绑定，派生从证据重算，最后检查完成度 | `test_traceability.py`、`test_units_and_relations.py`、`test_incomplete_answer.py`；演示故意给两事实但不给差值 | 规则校验不是语义证明；“文档没规定”检查只覆盖召回证据，不能证明全库沉默；仍有误拒/漏检，不能承诺零幻觉 |
| 数据一致性 | 先删旧数据再调模型会造成空窗；先准备，再事务发布；保留历史原件，版本/内容代数进入缓存键，每个请求独立落 run | `test_document_lifecycle.py`、`test_cache_contract.py`；新增两条先红后绿；演示新问句排除缓存假象 | 增量发布与全量激活各有事务，全量准备/建索引不是一个巨型事务；失败可能留下 building 索引待清理；没有跨整个重建生命周期的快照锁，不能承诺并发模型切换与摄取完全串行；同库按内容哈希去重，不是任意同内容不同文件名的独立版本系统 |
| 工程验证 | 应用 WHERE 不能替代租户边界；受限角色 + FORCE RLS，分层回归、正反质量门禁、独立容器拓扑与真实负载分别验证不同问题 | `test_postgres_store.py` 的角色/RLS 断言；CI 的构建→迁移→production app→HTTP→重启回查；历史逐请求负载文件 | RLS 是行可见性隔离，不是独立 ANN 图；容器替身不代表真实推理；16 次计时、1 文档/2 问题只说明该预算下表现；OTLP 实际导出、完整备份恢复、客户生产容量不能从这些检查推出 |

## 可用于简历的表述

- 实现 dense + BM25 双路召回、父子分块与加权 RRF，并以固定 80 题/4 知识库及正反质量门禁保护检索回归。
- 实现引用支撑、属性数值单位绑定与派生重算，增加问题完成度检查，拦截“引用正确但未给出所问结论”的回答。
- 基于 PostgreSQL/pgvector 实现准备后事务发布、历史原件回查；通过内容版本缓存失效与独立 run 记录支持请求回放，并验证更新失败后旧版继续服务。
- 使用受限数据库角色和 FORCE RLS 验证租户隔离，建设容器协议 CI 与真实模型冷/热缓存负载验收，明确报告模型推理与缓存吞吐边界。

数字仅在说明样本、模型与硬件时使用：历史真实模型样例可答题 13/15 正确，2 条未完成回答被拦截，不可写成 100% 准确率；历史负载并发 2 的 cold p95 为 78.3981 秒，warm 的 55.0083 RPS 是缓存吞吐，不是推理吞吐。精排仅保留可选适配器与单测，尚缺真实服务消融；HNSW 租户独立图仅作高选择性/租户倾斜后的扩展设计，不作为落地成果。
