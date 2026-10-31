"""react-agent 命令行入口：一个仓库、一个命令即可完成启动与知识库维护。

子命令：
    serve     首跑自动初始化演示数据并启动 API 服务（默认免 Redis）
    ask       直接跑一次 ReAct（自动拉起 RAG 子进程，无需先 serve）
    ingest    把自己/目录里的 md/txt 文档导入指定知识库并重建索引
    doctor    自检配置、依赖、会话后端与知识库就绪状态

设计要点：
    - 所有路径按仓库结构自动推导，不写死任何绝对盘符；
    - ``_bootstrap_env()`` 先加载仓库根 .env 再 setdefault，保证用户 .env 优先级最高；
    - 延迟 import config/api/agent，避免环境变量在设置前被固化。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# Windows 控制台中文输出兜底；不支持时静默跳过。
with contextlib.suppress(AttributeError, ValueError):
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

#: 个人使用默认的知识库别名映射，与 .env.example 保持一致。
_DEFAULT_KB_ALIASES = "financial_report=财务报告,contract=合同条款"
_SUPPORTED_DOC_SUFFIXES = {".md", ".markdown", ".txt"}


def _bootstrap_env() -> None:
    """加载仓库根 .env，并补齐仅当未配置时才生效的默认值。

    load_dotenv() 会从本文件位置向上查找 .env，因此先加载、后 setdefault，
    确保用户在 .env 里写的值始终优先于 CLI 默认值。
    """
    from dotenv import load_dotenv

    load_dotenv()
    os.environ.setdefault("SESSION_BACKEND", "memory")
    os.environ.setdefault("RAG_MCP_ENABLED", "true")
    os.environ.setdefault("RAG_MCP_KB_ALIASES", _DEFAULT_KB_ALIASES)
    os.environ.setdefault("RAG_MCP_DEFAULT_KB", "financial_report")


def _resolve_kb_name(kb_arg: str | None) -> str:
    """把 --kb（别名或名称）解析为物理知识库名称。

    别名来自 ``RAG_MCP_KB_ALIASES``（格式 ``alias=名称,...``）；未命中则原样使用。
    """
    aliases: dict[str, str] = {}
    for entry in os.environ.get("RAG_MCP_KB_ALIASES", "").split(","):
        key, separator, value = entry.strip().partition("=")
        if separator and key.strip() and value.strip():
            aliases[key.strip()] = value.strip()
    reference = (kb_arg or os.environ.get("RAG_MCP_DEFAULT_KB") or "financial_report").strip()
    return aliases.get(reference, reference)


def _ensure_seeded(project: Path, data_dir: Path) -> bool:
    """数据目录未初始化时，复用 RAG 侧唯一的 seed 逻辑建演示库。

    用子进程调用 ``python -m demo.seed_demo``，避免跨包 import demo 造成路径耦合，
    同时保证「演示数据构建」只有一处实现。

    Returns:
        True 表示本次执行了 seed；False 表示已有数据，跳过。
    """
    if (data_dir / "runtime_manifest.json").exists():
        return False
    print(f"[react-agent] 首次运行，正在初始化演示知识库：{data_dir}")
    env = {**os.environ, "PYTHONPATH": str(project / "src"), "PYTHONIOENCODING": "utf-8"}
    subprocess.run(
        [sys.executable, "-m", "demo.seed_demo", "--data-dir", str(data_dir)],
        cwd=str(project),
        env=env,
        check=True,
    )
    return True


def _collect_documents(target: Path) -> list[Path]:
    """收集单个文档或目录下的所有受支持文档。"""
    if target.is_file():
        paths = [target]
    elif target.is_dir():
        paths = sorted(
            p
            for p in target.rglob("*")
            if p.is_file() and p.suffix.lower() in _SUPPORTED_DOC_SUFFIXES
        )
    else:
        raise FileNotFoundError(f"路径不存在：{target}")
    bad = [p for p in paths if p.suffix.lower() not in _SUPPORTED_DOC_SUFFIXES]
    if bad:
        raise ValueError(f"不支持的文件类型（仅 {sorted(_SUPPORTED_DOC_SUFFIXES)}）：{bad}")
    if not paths:
        raise ValueError(f"未找到可导入的文档：{target}")
    return paths


def _cmd_serve(args: argparse.Namespace) -> int:
    """首跑自动 seed，然后启动 uvicorn（单 worker，MCP 子进程生命周期要求）。"""
    _bootstrap_env()
    from config import config

    if config.rag_mcp_enabled:
        if config.rag_mcp_project is None or config.rag_mcp_data_dir is None:
            print("[react-agent] RAG 路径推导失败，请检查 RAG_MCP_PROJECT / RAG_MCP_DATA_DIR")
            return 2
        _ensure_seeded(config.rag_mcp_project, config.rag_mcp_data_dir)

    import uvicorn

    print(
        f"[react-agent] 启动服务 http://{args.host}:{args.port}  "
        f"(session_backend={config.session_backend}, rag_mcp={config.rag_mcp_enabled})"
    )
    print(f"[react-agent] 内置 Web UI:  http://{args.host}:{args.port}/ui")
    print(f"[react-agent] OpenAI 接口: http://{args.host}:{args.port}/v1")
    print(f"[react-agent] 运行指标:    http://{args.host}:{args.port}/metrics")
    print(
        f"[react-agent] OpenAI 兼容接口: http://{args.host}:{args.port}/v1"
        "  （可接入 Open WebUI 等前端）"
    )
    uvicorn.run(
        "api:app",
        host=args.host,
        port=args.port,
        workers=1,
        reload=args.reload,
    )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    """不依赖运行中的服务，直接跑一次 ReAct 并打印结果。"""
    _bootstrap_env()
    from config import config

    if config.rag_mcp_project is None or config.rag_mcp_data_dir is None:
        print("[react-agent] RAG 路径推导失败")
        return 2
    _ensure_seeded(config.rag_mcp_project, config.rag_mcp_data_dir)

    usage: dict = {}

    async def _run() -> str:
        from agent import run_agent
        from knowledge_backend import McpKnowledgeBackend, set_backend
        from mcp_client import client_from_config

        client = client_from_config(config)
        await client.start()
        set_backend(McpKnowledgeBackend(client))
        try:
            return await run_agent(
                args.task, args.session_id, max_steps=args.max_steps, usage_sink=usage
            )
        finally:
            set_backend(None)
            await client.close()

    try:
        answer = asyncio.run(_run())
    except Exception as exc:  # CLI 顶层需把失败原因如实呈现给用户
        if usage.get("calls"):
            print(
                f"[react-agent] 本次已用 {usage['total_tokens']} tokens（{usage['cost_display']}）"
            )
        print(f"[react-agent] 执行失败：{exc}")
        return 1
    print(answer)
    if usage.get("calls"):
        print(
            f"[react-agent] 用量 {usage['prompt_tokens']} + {usage['completion_tokens']} = "
            f"{usage['total_tokens']} tokens / {usage['calls']} 次调用 / {usage['cost_display']}"
        )
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    """把用户文档导入知识库并重建/激活索引。"""
    _bootstrap_env()
    from config import config

    if config.rag_mcp_project is None or config.rag_mcp_data_dir is None:
        print("[react-agent] RAG 路径推导失败")
        return 2
    project = config.rag_mcp_project
    data_dir = config.rag_mcp_data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    # 确保 rag 包可导入（workspace 已 editable 安装；此处再兜底一次）。
    sys.path.insert(0, str(project / "src"))
    from evidence_reflective_rag.config import Settings
    from evidence_reflective_rag.container import Container

    settings = Settings(
        data_dir=data_dir,
        embedding_provider=os.getenv("RAG_EMBEDDING_PROVIDER", "deterministic"),
        retrieve_top_k=1,
        llm_api_key=None,
        enable_reflection=True,
    )
    container = Container(settings)
    container.initialize()

    kb_name = _resolve_kb_name(args.kb)
    repository = container.repository
    knowledge_base = repository.find_knowledge_base_by_name(kb_name)
    if knowledge_base is None:
        knowledge_base = repository.create_knowledge_base(kb_name)
        print(f"[react-agent] 新建知识库：{kb_name}")
    else:
        print(f"[react-agent] 使用已有知识库：{kb_name}")

    target = Path(args.path).expanduser().resolve()
    paths = _collect_documents(target)
    existing = {
        (item.filename, item.content_sha256)
        for item in repository.get_ready_documents(knowledge_base.id)
    }

    imported = 0
    for path in paths:
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if (path.name, digest) in existing:
            print(f"  跳过（内容与已有文档相同）：{path.name}")
            continue
        container.ingestion.accept_upload(knowledge_base.id, path.name, content)
        imported += 1
        print(f"  已导入：{path.name}")

    if imported or args.rebuild:
        index_id = asyncio.run(container.ingestion.build_index(knowledge_base.id, activate=True))
        print(f"[react-agent] 索引已重建并激活：{index_id}")
    else:
        print("[react-agent] 无新增文档，索引未变动")

    print("提示：若服务正在运行，请重启 `react-agent serve` 以加载新索引。")
    return 0


def _local_json(url: str, timeout: float = 2.0):
    """GET 一个本机 HTTP 接口并解析 JSON；本机地址绕过系统代理（否则常见 502）。"""
    from urllib.request import ProxyHandler, build_opener

    with build_opener(ProxyHandler({})).open(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _active_index_embedding(data_dir: Path | None) -> list[tuple[str, str, int]]:
    """读取现有活跃索引记录的向量空间，用于发现"改了配置但没重建索引"。"""
    import sqlite3

    if data_dir is None:
        return []
    db_path = data_dir / "evidence_reflective_rag.sqlite3"
    if not db_path.exists():
        return []
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = connection.execute(
                "SELECT config_json FROM index_versions WHERE status='active'"
            ).fetchall()
        finally:
            connection.close()
    except sqlite3.Error:
        return []

    spaces: list[tuple[str, str, int]] = []
    for (raw,) in rows:
        try:
            config = json.loads(raw)
            space = (
                str(config.get("embedding_backend", "?")),
                str(config.get("embedding_model", "?")),
                int(config.get("embedding_dimensions", 0)),
            )
        except (ValueError, TypeError):
            continue
        if space not in spaces:
            spaces.append(space)
    return spaces


def _embedding_section(line, data_dir: Path | None) -> None:
    """打印嵌入后端、服务可达性与"配置/索引是否一致"。"""
    print("- 嵌入后端（决定检索质量与建库耗时）")
    try:
        from evidence_reflective_rag.config import Settings as RagSettings

        rag = RagSettings()
    except Exception as exc:  # 自检需把失败原因如实呈现
        line(False, "读取 RAG 嵌入配置", str(exc))
        return

    provider = rag.embedding_provider
    line(True, "EMBEDDING", f"{provider} / {rag.embedding_model} / {rag.embedding_dimensions} 维")

    if provider == "ollama":
        base_url = rag.embedding_base_url.rstrip("/")
        try:
            payload = _local_json(f"{base_url}/api/tags")
            names = [item.get("name", "") for item in payload.get("models", [])]
            line(True, f"Ollama 可达 {base_url}", f"{len(names)} 个模型")
            wanted = rag.embedding_model
            hit = [
                name for name in names if name == wanted or name.startswith(wanted.split(":")[0])
            ]
            if hit:
                line(True, f"模型可用 {wanted}", ", ".join(hit[:3]))
            else:
                line(False, f"模型可用 {wanted}", f"未在 {base_url} 找到，先 ollama pull {wanted}")
        except Exception as exc:  # 自检需把失败原因如实呈现
            line(
                False,
                f"Ollama 可达 {base_url}",
                f"{exc}（未启动？先跑：$env:OLLAMA_MODELS='E:/Models'; ollama serve）",
            )
    elif provider == "openai-compatible":
        line(
            bool(rag.embedding_api_key),
            "EMBEDDING_API_KEY",
            "未设置时会降级为确定性向量（语义检索能力下降）"
            if not rag.embedding_api_key
            else "已设置",
        )
        line(True, "EMBEDDING_BASE_URL", rag.embedding_base_url)
    else:
        print(
            f"  [INFO] 离线确定性嵌入（{provider}，{rag.embedding_dimensions} 维）："
            "无需外部服务，但只擅长字面重合（适合 demo/测试）"
        )

    spaces = _active_index_embedding(data_dir)
    if not spaces:
        print("  [INFO] 现有索引：尚未建立（serve 首跑会自动建）")
        return

    current = (provider, rag.embedding_model, rag.embedding_dimensions)
    mismatched = [space for space in spaces if space != current and space[0] != "?"]
    if not mismatched:
        print(f"  [INFO] 现有索引：与配置一致（{current[0]} / {current[1]} / {current[2]} 维）")
        return

    for backend, model, dim in mismatched:
        print(
            f"  [WARN] 现有索引使用 {backend} / {model} / {dim} 维，"
            f"与当前配置不一致；检索会沿用索引自身的向量空间。"
        )
    print("  [WARN] 想让新配置生效需重建索引：uv run react-agent reindex")


def _cmd_reindex(args: argparse.Namespace) -> int:
    """用当前嵌入配置重建所有（或指定）知识库的索引。"""
    _bootstrap_env()
    from config import config

    data_dir = config.rag_mcp_data_dir
    if data_dir is None:
        print("[react-agent] 未启用 RAG 或数据目录未推导出来，无法重建索引")
        return 2

    from evidence_reflective_rag.config import Settings as RagSettings
    from evidence_reflective_rag.container import Container

    settings = RagSettings(data_dir=data_dir)
    print(
        f"[react-agent] 重建索引：{settings.embedding_provider} / "
        f"{settings.embedding_model} / {settings.embedding_dimensions} 维"
    )
    container = Container(settings)
    container.initialize()

    targets = container.repository.list_knowledge_bases()
    if args.kb:
        wanted = _resolve_kb_name(args.kb)
        targets = [kb for kb in targets if kb.name == wanted or kb.id == wanted]
        if not targets:
            print(f"[react-agent] 未找到知识库：{args.kb}")
            return 2

    rebuilt = 0
    for kb in targets:
        documents = container.repository.get_ready_documents(kb.id)
        if not documents:
            print(f"  [skip] {kb.name}：没有可用文档")
            continue
        version_id = asyncio.run(container.ingestion.build_index(kb.id, activate=True))
        version = container.repository.get_index_version(version_id)
        print(f"  [ok  ] {kb.name}：{version.chunk_count} 个片段，索引 {version_id}")
        rebuilt += 1

    print(f"[react-agent] 完成，重建 {rebuilt} 个知识库索引")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    """跑 demo/cases.json 端到端评测：路由、答案、引用三项指标。

    判分口径与 demo 回归测试一致（``evidence_reflective_rag.scoring``）：
    答案按**事实集合**比较，引用编号随排序变化不计入差异，但每句事实都必须带引用。
    """
    _bootstrap_env()
    from config import config

    project = config.rag_mcp_project
    data_dir = config.rag_mcp_data_dir
    if project is None or data_dir is None:
        print("[react-agent] 未启用 RAG 或路径推导失败，无法评测")
        return 2

    cases_path = project / "demo" / "cases.json"
    manifest_path = data_dir / "runtime_manifest.json"
    if not cases_path.exists() or not manifest_path.exists():
        print("[react-agent] 缺少 cases.json 或运行时清单，请先 uv run react-agent serve 初始化")
        return 2

    from evidence_reflective_rag.config import Settings as RagSettings
    from evidence_reflective_rag.container import Container
    from evidence_reflective_rag.scoring import answer_matches, split_answer

    cases = json.loads(cases_path.read_text(encoding="utf-8"))["cases"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.filter:
        cases = [case for case in cases if args.filter in case["id"]]

    settings = RagSettings(data_dir=data_dir)
    if not args.json:
        print(
            f"[react-agent] 评测 {len(cases)} 条 | 嵌入 {settings.embedding_provider} / "
            f"{settings.embedding_model} / {settings.embedding_dimensions} 维 | "
            f"top_k {settings.retrieve_top_k}"
        )

    # 多句答案的用例声明了 min_top_k；按需建独立容器，避免把演示默认值当成通用前提
    containers: dict[int, Container] = {}

    def container_for(top_k: int) -> Container:
        if top_k not in containers:
            containers[top_k] = Container(settings.model_copy(update={"retrieve_top_k": top_k}))
            containers[top_k].initialize()
        return containers[top_k]

    results: list[dict] = []
    for case in cases:
        entry = manifest["knowledge_bases"].get(case["knowledge_base"])
        if entry is None:
            results.append({"id": case["id"], "status": "skipped", "reason": "知识库缺失"})
            continue

        top_k = max(int(case.get("min_top_k", 1)), int(settings.retrieve_top_k or 1))
        run = asyncio.run(
            container_for(top_k).agent.query(entry["knowledge_base_id"], case["question"])
        )

        route_ok = run.route.value == case["expected_route"]
        answer_ok = answer_matches(run.answer, case["expected_answer"])
        facts, citations = split_answer(run.answer)
        citation_ok = bool(facts) and len(citations) == len(facts)
        if case["expected_route"] != "success":
            # 拒答用例没有答案，引用项不适用，跟随答案项判定
            citation_ok = answer_ok

        results.append(
            {
                "id": case["id"],
                "expected_route": case["expected_route"],
                "route": run.route.value,
                "route_ok": route_ok,
                "answer_ok": answer_ok,
                "citation_ok": citation_ok,
                "question": case["question"],
                "expected_answer": case["expected_answer"],
                "answer": run.answer,
                "run_id": run.id,
            }
        )

    passed = [item for item in results if item.get("route_ok") and item.get("answer_ok")]
    total = len(results)
    route_ok_count = sum(1 for item in results if item.get("route_ok"))
    answer_ok_count = sum(1 for item in results if item.get("answer_ok"))
    citation_ok_count = sum(1 for item in results if item.get("citation_ok"))

    def bucket(route: str) -> tuple[int, int]:
        items = [item for item in results if item.get("expected_route") == route]
        ok = sum(1 for item in items if item.get("route_ok") and item.get("answer_ok"))
        return ok, len(items)

    answerable_ok, answerable_total = bucket("success")
    abstain_ok, abstain_total = bucket("abstain")
    summary = {
        "total": total,
        "passed": len(passed),
        "route_accuracy": f"{route_ok_count}/{total}",
        "answer_accuracy": f"{answer_ok_count}/{total}",
        "citation_accuracy": f"{citation_ok_count}/{total}",
        "answerable": f"{answerable_ok}/{answerable_total}",
        "abstain": f"{abstain_ok}/{abstain_total}",
        "provider": settings.embedding_provider,
        "model": settings.embedding_model,
        "dimensions": settings.embedding_dimensions,
    }

    if args.json:
        print(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2))
    else:
        for item in results:
            if item.get("status") == "skipped":
                print(f"  [skip] {item['id']}：{item['reason']}")
                continue
            if item["route_ok"] and item["answer_ok"]:
                if args.verbose:
                    print(f"  [pass] {item['id']}")
                continue
            print(f"  [FAIL] {item['id']}")
            if not item["route_ok"]:
                print(f"         route 期待 {item['expected_route']} / 实际 {item['route']}")
            if not item["answer_ok"]:
                print(f"         answer 期待 {item['expected_answer']}")
                print(f"                实际 {item['answer']}")
            if not item["citation_ok"]:
                print("         引用 每条事实都应带一个引用")
        print(
            f"通过 {len(passed)}/{total} | 路由 {summary['route_accuracy']} | "
            f"答案 {summary['answer_accuracy']} | 引用 {summary['citation_accuracy']}"
        )
        print(
            f"可答用例 {summary['answerable']} | 拒答用例 {summary['abstain']} "
            f"| 嵌入 {summary['provider']}/{summary['model']}"
        )

    return 0 if len(passed) == total else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    """逐项自检，输出可操作的修复建议。"""
    _bootstrap_env()
    from config import config

    ok = True

    def line(status: bool, label: str, detail: str = "") -> None:
        nonlocal ok
        ok = ok and status
        mark = "OK " if status else "FAIL"
        print(f"  [{mark}] {label}{(' -> ' + detail) if detail else ''}")

    print("react-agent doctor")
    print("- 运行期依赖")
    for module in ("fastapi", "mcp", "redis", "pydantic", "httpx"):
        try:
            __import__(module)
            line(True, f"import {module}")
        except ImportError as exc:
            line(False, f"import {module}", str(exc))

    print("- LLM 配置")
    line(
        bool(config.chat_url) and config.chat_url != "http://localhost", "CHAT_URL", config.chat_url
    )
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    line(bool(api_key), "DEEPSEEK_API_KEY", "未设置时在线问答不可用" if not api_key else "已设置")

    print("- 用量与成本")
    from usage import estimate_cost

    prompt_price = os.getenv("LLM_PRICE_PROMPT_PER_MTOK", "").strip() or "2.0"
    completion_price = os.getenv("LLM_PRICE_COMPLETION_PER_MTOK", "").strip() or "8.0"
    print(f"  [INFO] 单价 {prompt_price} / {completion_price} 元每百万 tokens（输入/输出）")
    # 一次典型问答约 2k 输入 + 300 输出，用它给个直观量级
    print(f"  [INFO] 典型一问约 {estimate_cost(2000, 300):.6f} 元（按当前单价估算）")
    print("  [INFO] 累计用量见 GET /metrics 的 usage 字段；单次问答见接口响应 usage")

    print("- 会话后端")
    line(True, "SESSION_BACKEND", config.session_backend)
    if config.session_backend == "sqlite":
        from budget import DEFAULT_SQLITE_PATH, get_sqlite_store

        configured = os.getenv("SESSION_SQLITE_PATH", "").strip()
        db_path = Path(configured) if configured else DEFAULT_SQLITE_PATH
        try:
            store = get_sqlite_store(db_path)
            store.set("__doctor_probe__", "1")
            store.delete("__doctor_probe__")
            line(True, f"SQLite 可读写 {db_path}")
        except Exception as exc:  # 自检需把所有失败原因如实呈现
            line(False, f"SQLite 可读写 {db_path}", str(exc))
    elif config.session_backend == "redis":
        try:
            import redis

            redis.Redis.from_url(config.redis_url).ping()
            line(True, f"Redis 连通 {config.redis_url}")
        except Exception as exc:  # 自检需把所有失败原因如实呈现
            line(False, f"Redis 连通 {config.redis_url}", str(exc))

    print("- RAG 知识库")
    project = config.rag_mcp_project
    data_dir = config.rag_mcp_data_dir
    line(bool(project and project.exists()), "RAG 项目目录", str(project))

    # --full 时先把数据补齐，再判定就绪状态，避免首跑自检出现「先判 FAIL 后 seed」的误报。
    if args.full and config.rag_mcp_enabled and project and data_dir:
        _ensure_seeded(project, data_dir)

    if data_dir is not None:
        manifest = data_dir / "runtime_manifest.json"
        line(
            manifest.exists(),
            "演示数据已初始化",
            "运行 react-agent serve 会自动 seed" if not manifest.exists() else str(manifest),
        )

    _embedding_section(line, data_dir)

    if args.full and config.rag_mcp_enabled and project and data_dir:
        print("- MCP 子进程实测")

        async def _probe() -> tuple[bool, str]:
            from mcp_client import client_from_config

            client = client_from_config(config)
            try:
                await client.start()
                return True, ", ".join(client.tools)
            except Exception as exc:  # 自检需把握手失败原因如实呈现
                return False, str(exc)
            finally:
                await client.close()

        reachable, detail = asyncio.run(_probe())
        line(reachable, "拉起 RAG 子进程并握手", detail)

    print("- 接口入口")
    print("  [INFO] 内置 Web UI           GET  /ui")
    print("  [INFO] OpenAI 模型列表       GET  /v1/models")
    print("  [INFO] 运行指标              GET  /metrics")
    print("  [INFO] OpenAI 聊天接口       POST /v1/chat/completions（支持 stream）")

    print("结论：" + ("全部就绪" if ok else "存在未通过项，请按上面提示修复"))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="react-agent",
        description="Text ReAct Agent + Evidence Reflective RAG 个人使用入口",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="初始化并启动 API 服务")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true", help="开发热重载（会重启 MCP 子进程）")
    serve.set_defaults(func=_cmd_serve)

    ask = sub.add_parser("ask", help="直接跑一次 ReAct 任务")
    ask.add_argument("task", help="任务描述")
    ask.add_argument("--session-id", default="cli")
    ask.add_argument("--max-steps", type=int, default=None)
    ask.set_defaults(func=_cmd_ask)

    ingest = sub.add_parser("ingest", help="导入自己的文档到知识库")
    ingest.add_argument("path", help="文档文件或目录")
    ingest.add_argument("--kb", default=None, help="知识库别名或名称（默认取 RAG_MCP_DEFAULT_KB）")
    ingest.add_argument("--rebuild", action="store_true", help="无新增文档时也强制重建索引")
    ingest.set_defaults(func=_cmd_ingest)

    reindex = sub.add_parser("reindex", help="用当前嵌入配置重建索引（换模型后必做）")
    reindex.add_argument("--kb", default=None, help="只重建指定知识库（别名或名称）")
    reindex.set_defaults(func=_cmd_reindex)

    evaluate = sub.add_parser("eval", help="跑 demo/cases.json 评测（路由 + 答案）")
    evaluate.add_argument("--filter", default=None, help="只跑 id 含该子串的用例")
    evaluate.add_argument("--verbose", action="store_true", help="打印每条通过用例")
    evaluate.add_argument("--json", action="store_true", help="输出机器可读 JSON（便于 CI 比对）")
    evaluate.set_defaults(func=_cmd_eval)

    doctor = sub.add_parser("doctor", help="自检配置与依赖")
    doctor.add_argument("--full", action="store_true", help="额外实测拉起 MCP 子进程")
    doctor.set_defaults(func=_cmd_doctor)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
