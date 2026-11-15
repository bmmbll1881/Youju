"""检索域：分词、多查询扩展、加权 RRF。

三个决定都写在这里，而不是散进 SQL：

1. **分词口径写读同源**。PostgreSQL 的 ``simple`` 配置把一串汉字当成一个词元，
   「营业收入」与「营业收入同比增长」在 `to_tsvector` 里是两个互不相干的词，
   中文语料下词法召回基本失效。这里用「CJK 二元组 + 拉丁词」自建词表，
   写入倒排与查询展开调用同一个 ``tokenize``，避免索引与查询各说各话。
2. **RRF 是纯函数**。谁排第一、权重怎么加，必须能在不连数据库的情况下钉死；
   通道权重可配，是为了让「词法该占多少」由评测数据决定。
3. **改写是尽力而为**。改写失败绝不阻断作答——最坏退回原问句，不能让一次
   多余的模型调用把整个问答链路拖死。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from youju.observability import log

CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
LATIN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
CHANNEL_SEP = ":"

REWRITE_SYSTEM = """你是检索查询改写器。给定用户问题，输出最多 {limit} 条更利于检索的查询。
硬性规则：
1. 输出必须是 JSON 对象，形如 {{"queries": ["...", "..."]}}；
2. 保留原问句里的时间、型号、指标名等约束，不要换成同义词以外的说法；
3. 可以补充同义表述，也可以把一个复合问题拆成子问题；
4. 不要回答问题，不要解释，不要输出 markdown。"""


def tokenize(text: str) -> list[str]:
    """中文按二元组切、英文数字按词切；写入与查询共用这一份口径。

    单字成段的汉字（如「为」「的」）保留：它们在长文档里 IDF 很低，几乎不影响排序，
    但如果直接丢弃，单字查询（「税」）就永远召不回任何东西。
    """
    lowered = text.lower()
    tokens: list[str] = []
    for run in CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    tokens.extend(LATIN_RE.findall(lowered))
    return tokens


def term_frequencies(text: str) -> dict[str, int]:
    """块内词频，直接落倒排表（BM25 的 tf）。"""
    frequencies: dict[str, int] = {}
    for token in tokenize(text):
        frequencies[token] = frequencies.get(token, 0) + 1
    return frequencies


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]],
    *,
    rrf_k: int,
    weights: Mapping[str, float],
) -> list[tuple[str, float]]:
    """加权 RRF：``Σ w_channel / (k + rank)``。

    ``rankings`` 的键是 ``"通道:查询序号"``，值是按名次排好的单元 id。
    多查询与多通道一视同仁地相加：同一片段被多个改写查询召回，说明它更可能是答案，
    这正是 RRF 想要的「多路一致即高分」，而不是简单取最大分。
    """
    if rrf_k < 0:
        raise ValueError("RRF 的 k 必须非负")
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for key, ids in rankings.items():
        channel = key.split(CHANNEL_SEP, 1)[0]
        weight = float(weights.get(channel, 1.0))
        for position, chunk_id in enumerate(dict.fromkeys(ids), start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (rrf_k + position)
            first_seen.setdefault(chunk_id, len(first_seen))
    # 分数相同时按首次出现顺序，保证同样的输入永远得到同样的排序（可复现）。
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))


def clean_rewrites(question: str, raw: Any, *, limit: int) -> list[str]:
    """把模型输出收敛成可用的查询列表：原问句永远第一，去重、限长、限条数。"""
    queries = [question.strip()]
    items = raw.get("queries") if isinstance(raw, dict) else None
    if isinstance(items, list):
        for item in items:
            text = str(item).strip()
            if not text or len(text) > 200:
                continue
            if text.lower() in {query.lower() for query in queries}:
                continue
            queries.append(text)
            if len(queries) >= limit:
                break
    return queries


async def expand_queries(chat: Any, question: str, *, limit: int) -> list[str]:
    """用同一个 ChatProvider 做查询扩展；失败只降级、不抛错。"""
    if limit <= 1:
        return [question]
    try:
        payload = await chat.complete_json(
            system=REWRITE_SYSTEM.format(limit=limit - 1),
            user=f"问题：{question}",
        )
        return clean_rewrites(question, payload, limit=limit)
    except Exception as error:  # noqa: BLE001 - 改写是增强项，任何失败都退回原问句
        log.warning("query_rewrite_skipped", error=str(error))
        return [question]
