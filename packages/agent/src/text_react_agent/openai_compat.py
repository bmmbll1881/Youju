"""OpenAI 兼容接口 + 内置 Web UI，便于直接用现成前端或个人浏览器访问。

提供：
- ``GET  /v1/models``                 模型列表（多数前端启动时会拉取）
- ``POST /v1/chat/completions``       OpenAI 聊天接口，支持 stream（SSE）
- ``GET  /ui``                        内置聊天页面（自包含 HTML，零额外依赖）

会话连续性：优先用请求体的 ``user`` 字段，其次 ``X-Session-Id`` 请求头；
都没有则视为新会话（随机 id）。这样同一前端窗口多轮对话能保留上下文。
ReAct 的「thought」会以 ``reasoning_content`` 流式下发（Open WebUI 等会渲染为推理过程），
RAG 引用信息放在自定义字段 ``react_agent`` 里，兼容前端会忽略、内置 UI 会展示。
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from text_react_agent.agent import run_agent
from text_react_agent.config import LLM_MODEL, MAX_QUEUE_SIZE, SSE_KEEPALIVE_SECONDS
from text_react_agent.errors import classify_error
from text_react_agent.logger import log_event
from text_react_agent.metrics import METRICS

router = APIRouter()

#: 与 OpenAI 一致的对象名
_OBJECT_CHUNK = "chat.completion.chunk"
_OBJECT_FULL = "chat.completion"


class ChatMessage(BaseModel):
    """单条聊天消息。"""

    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI 聊天接口请求体（只解析本项目需要的字段，其余忽略）。"""

    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = False
    user: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None


def _last_user_text(messages: list[ChatMessage]) -> str:
    """取最后一条用户消息作为任务；找不到时回退到最后一条非空消息。"""
    for message in reversed(messages):
        if message.role == "user" and message.content.strip():
            return message.content.strip()
    for message in reversed(messages):
        if message.content.strip():
            return message.content.strip()
    return ""


def _resolve_session(request: Request, body: ChatCompletionRequest) -> str:
    """解析会话 id：user 字段 -> X-Session-Id 头 -> 新建。"""
    candidate = (body.user or "").strip()
    if not candidate:
        candidate = (request.headers.get("X-Session-Id") or "").strip()
    return candidate or f"oa-{uuid.uuid4().hex[:12]}"


def _chunk_payload(
    response_id: str,
    model: str,
    created: int,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    extra: dict[str, Any] | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造一个 OpenAI 流式 chunk（可携带自定义 extra 与顶层 usage）。"""
    payload: dict[str, Any] = {
        "id": response_id,
        "object": _OBJECT_CHUNK,
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage:
        payload["usage"] = usage
    if extra:
        payload["react_agent"] = extra
    return payload


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.get("/v1/models")
async def list_models():
    """返回可用模型列表；多数 OpenAI 前端会先拉这个接口。"""
    created = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": LLM_MODEL,
                "object": "model",
                "created": created,
                "owned_by": "traceable-doc-qa",
            }
        ],
    }


@router.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    """OpenAI 兼容聊天接口；``stream=true`` 时返回 SSE。"""
    task = _last_user_text(body.messages)
    if not task:
        return _error_response(400, "messages 中未找到有效的用户消息")

    session_id = _resolve_session(request, body)
    model = body.model or LLM_MODEL
    created = int(time.time())
    response_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    if not body.stream:
        usage: dict[str, Any] = {}
        try:
            answer = await run_agent(task, session_id, usage_sink=usage)
        except Exception as exc:
            status, detail = classify_error(exc)
            return _error_response(status, detail)
        _record_usage(usage)
        return {
            "id": response_id,
            "object": _OBJECT_FULL,
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": _openai_usage(usage),
            "react_agent": {"cost_cny": usage.get("cost_cny", 0.0), "calls": usage.get("calls", 0)},
        }

    return StreamingResponse(
        _stream_agent(task, session_id, model, created, response_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no-cache"},
    )


def _openai_usage(usage: dict[str, Any]) -> dict[str, int]:
    """把用量快照转成 OpenAI 的 usage 形状。"""
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    completion = int(usage.get("completion_tokens", 0) or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _record_usage(usage: dict[str, Any]) -> None:
    """把本次请求的用量记入进程指标。"""
    if not usage or not usage.get("calls"):
        return
    METRICS.note_usage(
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
        usage.get("cost_cny", 0.0),
    )


def _error_response(status: int, detail: str) -> dict[str, Any]:
    """统一错误响应体。"""
    return {"error": {"message": detail, "type": "invalid_request_error", "code": status}}


async def _stream_agent(
    task: str,
    session_id: str,
    model: str,
    created: int,
    response_id: str,
) -> AsyncIterator[str]:
    """把 ReAct 事件流转换为 OpenAI SSE chunk 序列（async generator）。

    必须是异步生成器：``StreamingResponse`` 需要一个可异步迭代的对象，
    不能直接传 coroutine。
    """
    queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
    started_total = time.perf_counter()

    async def on_event(event_type: str, data: dict[str, Any]) -> None:
        try:
            await asyncio.wait_for(queue.put((event_type, data)), timeout=5)
        except TimeoutError:
            log_event("openai_stream_event_dropped", session_id, event=event_type)

    usage: dict[str, Any] = {}
    agent_task = asyncio.create_task(
        run_agent(task, session_id, on_event=on_event, usage_sink=usage)
    )

    try:
        # 首个 chunk 声明 assistant 角色，符合 OpenAI 客户端预期
        yield _sse(_chunk_payload(response_id, model, created, {"role": "assistant"}))

        while True:
            if agent_task.done() and queue.empty():
                break
            try:
                event, data = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_SECONDS)
            except TimeoutError:
                if agent_task.done() and queue.empty():
                    break
                yield ": keep-alive\n\n"
                continue

            delta: dict[str, Any] = {}
            extra: dict[str, Any] | None = None

            if event == "thought":
                delta["reasoning_content"] = data.get("thought", "")
            elif event == "final_answer":
                delta["content"] = data.get("answer", "")
            elif event == "knowledge_result":
                extra = {
                    "knowledge_base": data.get("knowledge_base"),
                    "status": data.get("status"),
                    "route": data.get("route"),
                    "citations": data.get("citations") or [],
                    "run_id": data.get("run_id"),
                }
            elif event in {"llm_error", "parse_error"}:
                extra = {"warning": data.get("error", "")}

            if delta or extra:
                yield _sse(_chunk_payload(response_id, model, created, delta, extra=extra))

        # 等待任务结束，捕获异常
        try:
            await agent_task
        except Exception as exc:
            status, detail = classify_error(exc)
            yield _sse({"error": {"message": detail, "code": status}})
            yield "data: [DONE]\n\n"
            return

        elapsed_ms = int((time.perf_counter() - started_total) * 1000)
        _record_usage(usage)
        yield _sse(
            _chunk_payload(
                response_id,
                model,
                created,
                {},
                finish_reason="stop",
                extra={
                    "elapsed_ms": elapsed_ms,
                    "cost_cny": usage.get("cost_cny", 0.0),
                    "calls": usage.get("calls", 0),
                },
                # 末尾 chunk 带 usage 是 OpenAI 在 stream_options.include_usage 下的约定，
                # 不认识的客户端会忽略这个字段，认识的可直接算成本。
                usage=_openai_usage(usage),
            )
        )
        yield "data: [DONE]\n\n"
    finally:
        if not agent_task.done():
            agent_task.cancel()
            await asyncio.gather(agent_task, return_exceptions=True)


# ---------------------------------------------------------------- 内置 Web UI

_WEBUI_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>可溯源文档问答</title>
<style>
  :root { color-scheme: light; }
  body { margin:0; font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
         background:#f6f7f9; color:#1f2328; }
  header { padding:12px 18px; background:#fff; border-bottom:1px solid #e3e6ea;
           display:flex; align-items:center; gap:12px; }
  header b { font-size:15px; }
  header .sp { flex:1; }
  button { padding:6px 12px; border:1px solid #d0d7de; background:#fff; border-radius:6px;
           cursor:pointer; font-size:13px; }
  button:hover { background:#f3f4f6; }
  main { max-width:820px; margin:0 auto; padding:18px; display:flex; flex-direction:column;
         gap:14px; }
  .msg { padding:12px 14px; border-radius:10px; line-height:1.65; white-space:pre-wrap;
         word-break:break-word; font-size:14px; }
  .user { background:#0b6bcb; color:#fff; align-self:flex-end; max-width:80%; }
  .bot  { background:#fff; border:1px solid #e3e6ea; align-self:flex-start; max-width:92%; }
  .think{ background:#fffbe6; border:1px solid #f0e2a8; color:#6b5900;
          align-self:flex-start; max-width:92%; font-size:13px; }
  .cite { margin-top:8px; padding-top:8px; border-top:1px dashed #d7dbe0; color:#57606a;
          font-size:12px; }
  .usage { margin-top:6px; color:#8b949e; font-size:11px; }
  form { max-width:820px; margin:0 auto 24px; padding:0 18px; display:flex; gap:10px; }
  textarea { flex:1; height:64px; padding:10px; border:1px solid #d0d7de; border-radius:8px;
             font-family:inherit; font-size:14px; resize:vertical; }
  .hint { max-width:820px; margin:0 auto 10px; padding:0 18px; color:#57606a; font-size:12px; }
</style>
</head>
<body>
<header>
  <b>可溯源文档问答</b>
  <span style="color:#57606a;font-size:12px">答案带引用 · 数值可重算 · 拒答有原因</span>
  <span class="sp"></span>
  <button id="newchat" type="button">新建会话</button>
</header>
<div class="hint" id="hint"></div>
<main id="log"></main>
<form id="f">
  <textarea id="q" placeholder="输入问题，Ctrl+Enter 发送"></textarea>
  <button type="submit" style="height:64px">发送</button>
</form>
<script>
const log = document.getElementById('log');
const hint = document.getElementById('hint');
let sid = localStorage.getItem('rra_sid') || ('web-' + Math.random().toString(16).slice(2,10));
localStorage.setItem('rra_sid', sid);
hint.textContent = '会话：' + sid + '（知识库答案会带 [S1] 引用；可点「新建会话」清空上下文）';

function addMsg(cls, text) {
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  log.appendChild(d);
  window.scrollTo(0, document.body.scrollHeight);
  return d;
}

document.getElementById('newchat').onclick = () => {
  sid = 'web-' + Math.random().toString(16).slice(2,10);
  localStorage.setItem('rra_sid', sid);
  log.innerHTML = '';
  hint.textContent = '会话：' + sid;
};

document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const q = document.getElementById('q');
  const text = q.value.trim();
  if (!text) return;
  q.value = '';
  addMsg('user', text);
  const bot = addMsg('bot', '');
  const think = document.createElement('div');
  think.className = 'msg think';
  think.style.display = 'none';
  log.insertBefore(think, bot);
  let answer = '', thought = '';
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type':'application/json','X-Session-Id': sid},
      body: JSON.stringify({model:'traceable-doc-qa', messages:[{role:'user',content:text}], stream:true})
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      const parts = buf.split('\\n\\n');
      buf = parts.pop();
      for (const p of parts) {
        const line = p.trim();
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') continue;
        let obj; try { obj = JSON.parse(payload); } catch { continue; }
        if (obj.error) { bot.textContent = '错误：' + obj.error.message; return; }
        const ch = obj.choices && obj.choices[0];
        if (ch && ch.delta) {
          if (ch.delta.reasoning_content) {
            thought += ch.delta.reasoning_content;
            think.style.display = '';
            think.textContent = '推理：' + thought;
          }
          if (ch.delta.content) { answer += ch.delta.content; bot.textContent = answer; }
        }
        const ra = obj.react_agent;
        if (ra && (ra.citations && ra.citations.length)) {
          const c = document.createElement('div');
          c.className = 'cite';
          c.textContent = '知识库：' + (ra.knowledge_base||'') + ' · 状态：' + (ra.status||'')
            + ' · 引用：' + ra.citations.join(',') + (ra.run_id ? ' · run_id：' + ra.run_id : '');
          bot.appendChild(c);
        }
        // 末个 chunk 带本轮的 token 与成本，让用户对"花多少钱"有直观感受
        if (obj.usage) {
          const u = document.createElement('div');
          u.className = 'usage';
          const cost = (ra && typeof ra.cost_cny === 'number') ? ' · 成本 ¥' + ra.cost_cny.toFixed(6) : '';
          u.textContent = '用量 ' + obj.usage.prompt_tokens + ' + ' + obj.usage.completion_tokens
            + ' = ' + obj.usage.total_tokens + ' tokens' + cost;
          bot.appendChild(u);
        }
      }
    }
    if (!answer) bot.textContent = '(无内容)';
  } catch (err) {
    bot.textContent = '请求失败：' + err;
  }
};
</script>
</body>
</html>
"""


@router.get("/ui", response_class=HTMLResponse)
async def webui():
    """内置聊天页面（自包含，无需额外静态文件）。"""
    return HTMLResponse(_WEBUI_HTML)
