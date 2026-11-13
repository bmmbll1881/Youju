"""Demo 数据一致性测试：文档事实、用例预期与知识库路由必须互相自洽。

用例、文档定义都来自 ``demo/cases.json``——Agent 侧读同一份，两端不会各自漂移。
"""

import asyncio
import re

from demo.cases import answer_matches, cases, citations_complete, document_map, split_answer
from demo.seed_demo import DEMO_DIR, DOCUMENTS, seed_demo
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container

_CITATION = re.compile(r"\s*\[S\d+\]")
EXPECTED_ALIASES = {"financial_report", "contract", "quarterly", "products"}


def _document_text(alias: str) -> str:
    """读取某个知识库对应文档的全文。"""
    definition = DOCUMENTS[alias]
    return (DEMO_DIR / "documents" / definition["filename"]).read_text(encoding="utf-8")


def test_cases_reference_known_documents():
    assert set(DOCUMENTS) == EXPECTED_ALIASES
    assert {case["knowledge_base"] for case in cases()} <= EXPECTED_ALIASES
    assert document_map().keys() == EXPECTED_ALIASES


def test_expected_answers_come_from_the_documents():
    """所有 success 用例的答案都必须能在源文档里找到出处，防止文档与预期答案脱节。

    一次遍历全部用例而不是按用例参数化：这是**数据一致性检查**，
    失败信息里已经带上具体 case id，没必要为 48 条数据生成 48 个测试节点。
    """
    problems: list[str] = []
    for case in cases():
        if case["expected_route"] != "success":
            if case["expected_answer"] is not None:
                problems.append(f"{case['id']} 非 success 却给了 expected_answer")
            continue

        facts, _ = split_answer(case["expected_answer"])
        if not facts:
            problems.append(f"{case['id']} 的 expected_answer 解析不出事实")
            continue
        source = _document_text(case["knowledge_base"])
        problems.extend(
            f"{case['id']} 的预期事实在源文档中不存在：{fact}"
            for fact in facts
            if not _is_traceable(fact, source)
        )
        if not case["expected_citations"]:
            problems.append(f"{case['id']} 缺少 expected_citations")
        if not citations_complete(case["expected_answer"]):
            problems.append(f"{case['id']} 每句事实都应带引用")

    assert not problems, "\n".join(problems)


def _is_traceable(fact: str, source: str) -> bool:
    """预期事实能否追溯到源文档。

    普通答案是原文整句，直接子串匹配即可；但有两类行是**组合/计算出来**的：

    * 比较明细行（"第三季度 35%，第二季度 32%…"）：逐字不可能出现在文档里，
      但其中每个数值都必须原样存在，否则明细就是编造；
    * 区间比较的结论行（"…较…增长10万元，增幅11.11%"）：差值与百分比本就不在原文里，
      它的两个输入由上两行原句保证，这里只要求它确实是"较…"的结论格式。
    """
    if fact in source:
        return True
    if "较" in fact and ("增幅" in fact or "降幅" in fact or "持平" in fact):
        return True
    if not fact.startswith("比较明细"):
        return False
    values = re.findall(r"\d+(?:\.\d+)?%?", fact)
    return bool(values) and all(value in source for value in values)


def _deterministic_settings(data_dir):
    """离线用例固定用确定性嵌入：不依赖 Ollama/网络，且建库是毫秒级。"""
    return Settings(
        data_dir=data_dir,
        embedding_provider="deterministic",
        retrieve_top_k=1,
        llm_api_key=None,
    )


def test_demo_seed_is_reusable_and_follows_case_routes(tmp_path):
    data_dir = tmp_path / "scenario-data"
    settings = _deterministic_settings(data_dir)
    manifest = seed_demo(data_dir, settings=settings)
    repeated_manifest = seed_demo(data_dir, settings=settings)

    assert repeated_manifest == manifest
    assert set(manifest["knowledge_bases"]) == EXPECTED_ALIASES

    # 多句答案的用例需要更多候选片段（min_top_k），单引用用例仍在 top_k=1 下验证
    containers = {}
    for case in cases():
        top_k = case.get("min_top_k", 1)
        if top_k not in containers:
            containers[top_k] = Container(settings.model_copy(update={"retrieve_top_k": top_k}))
            containers[top_k].initialize()
        container = containers[top_k]

        kb_id = manifest["knowledge_bases"][case["knowledge_base"]]["knowledge_base_id"]
        run = asyncio.run(container.agent.query(kb_id, case["question"]))

        assert run.route.value == case["expected_route"], case["question"]
        assert answer_matches(run.answer, case["expected_answer"]), (
            f"{case['question']} -> {run.answer!r}"
        )

        traces = container.repository.list_traces(run.id)
        assert any(trace.stage == "retrieval" for trace in traces)

        report = container.repository.get_failure_report(run.id)
        if case["expected_route"] == "success":
            assert report is None
        else:
            assert report is not None
            assert report.failure_type.value == case["expected_failure_type"]
            expected_reason = case.get("expected_failure_reason")
            if expected_reason:
                # 拒答必须说清"缺什么"，而不是只给一个失败类型
                assert report.detail and expected_reason in report.detail, (
                    f"{case['question']} 的失败原因里没有 {expected_reason!r}：{report.detail!r}"
                )


def test_seed_adds_a_new_demo_document_without_clearing_the_data_dir(tmp_path, monkeypatch):
    """演示文档变多时不该逼用户删库重建：缺哪个补哪个，已有索引原样保留。

    现实里这条踩过两次：新增 quarterly_metrics.md 后 ``--rebuild`` 之外的所有路径
    都会因为"清单键集合不一致"直接报错，只能删 data/rag 重来。
    """
    from demo import seed_demo as seed_module

    data_dir = tmp_path / "additive-data"
    settings = _deterministic_settings(data_dir)
    full = dict(seed_module.DOCUMENTS)
    partial = {key: value for key, value in full.items() if key != "quarterly"}

    monkeypatch.setattr(seed_module, "DOCUMENTS", partial)
    first = seed_demo(data_dir, settings=settings)
    assert set(first["knowledge_bases"]) == set(partial)

    monkeypatch.setattr(seed_module, "DOCUMENTS", full)
    second = seed_demo(data_dir, settings=settings)

    assert set(second["knowledge_bases"]) == set(full)
    # 已有的库不动：补建只处理缺的那一个
    for key in partial:
        assert (
            second["knowledge_bases"][key]["index_version_id"]
            == first["knowledge_bases"][key]["index_version_id"]
        )


def test_rebuild_picks_up_edited_demo_documents(tmp_path, monkeypatch):
    """改过 demo/documents/*.md 后，rebuild 必须把新内容同步进索引。

    早期版本只按"已存储的文档"重建，新增章节永远进不了索引。
    """
    import shutil

    from demo import seed_demo as seed_module

    demo_dir = tmp_path / "demo-src"
    (demo_dir / "documents").mkdir(parents=True)
    for definition in DOCUMENTS.values():
        shutil.copy(
            DEMO_DIR / "documents" / definition["filename"],
            demo_dir / "documents" / definition["filename"],
        )
    monkeypatch.setattr(seed_module, "DEMO_DIR", demo_dir)

    data_dir = tmp_path / "data"
    settings = _deterministic_settings(data_dir)
    first = seed_demo(data_dir, settings=settings)
    before = len(first["knowledge_bases"]["contract"]["chunk_ids"])

    contract_file = demo_dir / "documents" / DOCUMENTS["contract"]["filename"]
    contract_file.write_text(
        contract_file.read_text(encoding="utf-8") + "\n# 新增条款\n\n本条款为回归测试新增。\n",
        encoding="utf-8",
    )

    rebuilt = seed_demo(data_dir, rebuild=True, settings=settings)
    after = len(rebuilt["knowledge_bases"]["contract"]["chunk_ids"])

    assert after > before, "rebuild 未同步磁盘上的新增章节"


def test_multi_aspect_question_returns_both_facts(tmp_path):
    """并列诉求在真实演示数据上应各取一句。

    引用编号会随排序变化（确定性 [S2][S1]、语义 [S1][S2]），因此断言"两条事实都在、
    各带一个引用"，不写死编号。
    """
    data_dir = tmp_path / "multi-aspect"
    # 演示用例默认 top_k=1（保证单引用答案可比），多句合成需要更多候选
    settings = _deterministic_settings(data_dir).model_copy(update={"retrieve_top_k": 6})
    manifest = seed_demo(data_dir, settings=settings)
    container = Container(settings)
    container.initialize()

    kb_id = manifest["knowledge_bases"]["financial_report"]["knowledge_base_id"]
    run = asyncio.run(container.agent.query(kb_id, "2025年第三季度毛利率和研发费用分别是多少？"))

    assert run.route.value == "success"
    lines = [line for line in (run.answer or "").splitlines() if line.strip()]
    assert len(lines) == 2
    assert "毛利率为35%" in lines[0]
    assert "研发费用为8万元" in lines[1]
    assert all(line.rstrip().endswith(("[S1]", "[S2]", "[S3]")) for line in lines)


def test_unknown_product_model_is_rejected_instead_of_answered_with_a_neighbor(tmp_path):
    """库外型号 X900 不能借相近型号的数值作答，失败原因要保留问句里的型号。

    字符/语义嵌入都区分不开 X900 与 X300，靠相似度必然给出高分；
    这一条钉住「问的实体必须真的在证据里」这道约束。
    """
    data_dir = tmp_path / "unknown-product"
    settings = _deterministic_settings(data_dir).model_copy(update={"retrieve_top_k": 6})
    manifest = seed_demo(data_dir, settings=settings)
    container = Container(settings)
    container.initialize()

    kb_id = manifest["knowledge_bases"]["products"]["knowledge_base_id"]
    run = asyncio.run(container.agent.query(kb_id, "星辰 X900 的营业收入是多少？"))

    assert run.route.value == "abstain"
    assert not (run.answer or "").strip()
    report = container.repository.get_failure_report(run.id)
    assert report is not None
    assert "X900" in (report.detail or "")
