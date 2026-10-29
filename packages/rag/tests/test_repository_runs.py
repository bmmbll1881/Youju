from evidence_reflective_rag.schemas import Route


def test_run_trace_sequence_and_completion(container):
    knowledge_base = container.repository.create_knowledge_base("Finance")
    run = container.repository.create_run(knowledge_base.id, "Q3 revenue?")
    assert run.status == "running"
    assert [
        container.repository.append_trace(run.id, stage)
        for stage in ("query_received", "retrieval", "evidence_gate")
    ] == [1, 2, 3]
    container.repository.complete_run(run.id, Route.SUCCESS, "answer")
    saved = container.repository.get_run(run.id)
    assert saved.status == "completed"
    assert saved.route is Route.SUCCESS
    assert saved.answer == "answer"
    assert [item.sequence for item in container.repository.list_traces(run.id)] == [1, 2, 3]
