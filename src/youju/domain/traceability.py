"""可溯源核心域：证据门控、受约束生成与回答校验。

核心步骤：

1. **证据门控**：分数/分差/时间/实体约束不满足就拒答，并给出**具体**失败原因；
2. **受约束生成**：模型只输出「每行一个断言 + 引用编号」的结构化 JSON，不许自由发挥；
3. **引用与数值校验**：引用格式 → 引用支撑 → 属性/数值/单位/关系 → 派生重算；
   差值与百分比从引用片段取值后重新计算，并与回答比对。
4. **完成度与问句形态检查**：检查回答是否给出问题要求的派生结论或判定。

不变量：非 success 状态不携带答案；结论行至少带一个 ``[Sx]``；校验与答案来自同一条链路。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from youju.domain.retrieval import tokenize
from youju.ports import (
    Claim,
    Evidence,
    GateDecision,
    VerificationReport,
)

CITATION_RE = re.compile(r"\[S(\d+)\]")
WORD_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")
TIME_RE = re.compile(
    r"(?:19|20)\d{2}(?:\s*年)?|第\s*[一二三四]\s*季\s*度|Q[1-4]"
    r"|(?<![A-Za-z\d])Q\s+[1-4](?![A-Za-z\d])",
    re.IGNORECASE,
)
ENTITY_RE = re.compile(r"\b[A-Z]{1,4}[-]?\d{2,5}\b")

FAILURE_ATTRIBUTION: dict[str, tuple[str, str]] = {
    "no_evidence": ("知识库中没有可召回的片段", "补充相关文档或检查索引版本"),
    "low_score": ("最高相关信号低于门控阈值", "按语料标定对应信号阈值"),
    "low_margin": ("候选之间分差不足，无法判定唯一证据", "提高 top_k 或引入精排"),
    "missing_entity": ("问句里的实体/时间约束在证据中找不到", "确认型号与期次，或补录对应文档"),
    "time_conflict": ("多条证据的时间约束互相冲突", "拆分成单期次问题"),
    "no_value": ("问句要求取值，证据中没有对应数值", "补录含该指标的原文档"),
    "verification_failed": ("生成内容未通过引用/数值校验", "检查生成提示词与证据质量"),
    "incomplete_answer": (
        "问题要求差值/增长率，但答案没有给出对应的派生结论",
        "在提示词里强制 derived_spec；若模型做不到，改由工具计算后再渲染",
    ),
    "upstream_error": ("模型或存储暂时不可用", "查看 trace 与依赖健康状态后重试"),
    "dimension_mismatch": (
        "查询向量维度与激活索引的嵌入模型维度不一致",
        "把服务切回该索引的嵌入模型，或用当前模型重建索引（会自动落到新分表）",
    ),
    "model_mismatch": (
        "当前嵌入模型与激活索引的模型不同（维度相同也不行，向量空间不可比）",
        "切回该索引的嵌入模型，或用当前模型重建索引；不要用维度相同当兼容依据",
    ),
}


class GenerationError(RuntimeError):
    """生成输出格式不合法；上层降级为抽取式。"""


class ModelAbstained(GenerationError):
    """模型按契约返回空 claims：明确表示证据不足，必须拒答，不能降级抄一句。"""


@dataclass(frozen=True)
class GateThresholds:
    min_score: float
    min_margin: float
    lexical_min_overlap: float = 0.60


def attribution(failure_type: str | None, detail: str) -> dict[str, str]:
    root_cause, strategy = FAILURE_ATTRIBUTION.get(
        failure_type or "", ("未分类失败", "查看 trace 定位")
    )
    return {
        "failure_type": failure_type or "unknown",
        "detail": detail,
        "root_cause": root_cause,
        "suggested_strategy": strategy,
    }


def _normalize_time(match: re.Match[str]) -> str:
    return "".join(match[0].split())


def extract_constraints(question: str) -> tuple[str, ...]:
    """抽出问句里必须被证据满足的时间与型号 token。"""
    tokens = [_normalize_time(match) for match in TIME_RE.finditer(question)]
    tokens.extend(item.strip() for item in ENTITY_RE.findall(question))
    return tuple(dict.fromkeys(token for token in tokens if token))


def evaluate_gate(
    evidence: Sequence[Evidence],
    *,
    question: str,
    thresholds: GateThresholds,
) -> GateDecision:
    """按**检索给出的最终排序**判门控，不在这里重新排序。

    信号按精排、dense、纯词法覆盖率选择；词法使用独立阈值。
    分差复用同一组相关信号，不使用 BM25 原始分数。
    """
    if not evidence:
        return GateDecision("abstain", "知识库中没有召回任何片段", "no_evidence", ())
    ranked = tuple(evidence)
    terms = key_terms(question)

    def relevance(item: Evidence) -> tuple[str, float]:
        if item.rerank_score is not None:
            return "rerank", item.rerank_score
        if not item.channels or "dense" in item.channels:
            return "dense", item.dense_score
        if "bm25" in item.channels:
            text = item.text.lower()
            overlap = sum(term in text for term in terms) / len(terms) if terms else 0.0
            return "lexical", overlap
        return "dense", item.dense_score

    signals = tuple(relevance(item) for item in ranked)
    signal, score = signals[0]
    min_score = thresholds.lexical_min_overlap if signal == "lexical" else thresholds.min_score
    if score < min_score:
        return GateDecision(
            "abstain",
            f"最高相关信号 {signal} 实际值 {score:.3f} 低于阈值 {min_score:.3f}",
            "low_score",
            ranked,
        )
    if len(ranked) > 1:
        rest_mean = sum(value for _, value in signals[1:]) / (len(ranked) - 1)
        margin = score - rest_mean
        if margin < thresholds.min_margin:
            return GateDecision(
                "clarify",
                f"候选分差 {margin:.3f} 低于阈值 {thresholds.min_margin:.3f}，"
                f"无法判定唯一证据（信号：{', '.join(name for name, _ in signals)}）",
                "low_margin",
                ranked,
            )
    constraints = extract_constraints(question)
    if constraints:
        head = " ".join(TIME_RE.sub(_normalize_time, item.text) for item in ranked[:3]).lower()
        missing = [token for token in constraints if token.lower() not in head]
        if missing:
            return GateDecision(
                "abstain",
                f"证据中缺少问句约束：{'、'.join(missing)}",
                "missing_entity",
                ranked,
            )
    return GateDecision("answer", "", None, ranked)


# ---------------------------------------------------------------- 校验


def _words(text: str) -> list[str]:
    return [item.lower() for item in WORD_RE.findall(text)]


def _coverage(claim_text: str, cited_text: str) -> float:
    claim_tokens = _words(claim_text)
    if not claim_tokens:
        return 0.0
    cited_tokens = _words(cited_text)
    if len(claim_tokens) == 1:
        return 1.0 if claim_tokens[0] in set(cited_tokens) else 0.0
    claim_grams = set(zip(claim_tokens, claim_tokens[1:], strict=False))
    cited_grams = set(zip(cited_tokens, cited_tokens[1:], strict=False))
    return len(claim_grams & cited_grams) / len(claim_grams)


_ATTRIBUTE_SUFFIXES = (
    "为",
    "是",
    "达到",
    "共计",
    "合计",
    "增长",
    "下降",
    "至",
    "到",
    "约",
    "达",
    "了",
    "的",
)


_CLAUSE_END = re.compile(r"[，、。；！？,;!?\n]|(?<!\d)\.|\.(?!\d)")
_SENTENCE_END = re.compile(r"[。！？!?\n]|(?<!\d)\.|\.(?!\d)")
_HEADING_RE = re.compile(r"^(#+)\s+(.*)$")


def _normalize_attr_text(text: str) -> str:
    return "".join(text.split()).replace("的", "").casefold()


def _binding_attribute(text: str, quantity: Quantity) -> str:
    prefix = _CLAUSE_END.split(text[: quantity.position])[-1].strip().rstrip("：:").strip()
    prefix = TIME_RE.sub("", prefix).strip()
    prefix = re.sub(r"[二〇零一三四五六七八九]{4}\s*年", "", prefix).strip()
    for word in _RELATION_WORDS:
        if prefix.endswith(word):
            prefix = prefix.removesuffix(word).rstrip()
            break
    for suffix in _ATTRIBUTE_SUFFIXES:
        if prefix.endswith(suffix):
            prefix = prefix.removesuffix(suffix)
            break
    for label in ("上限", "下限"):
        prefix = prefix.rstrip().removesuffix(label)
    normalized = _normalize_attr_text(prefix)
    if not normalized:
        suffix = _CLAUSE_END.split(text[quantity.end :], maxsplit=1)[0].strip()
        if suffix.startswith(("为", "是")):
            return _normalize_attr_text(suffix[1:])
    return normalized.removeprefix("本") if normalized.startswith("本合同") else normalized


def _governing_scope(text: str, position: int) -> str:
    """返回该数值所在句子与其当前生效的 Markdown 标题（规范化后以换行分隔）。"""
    headings: dict[int, str] = {}
    for line in text[:position].splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            level = len(match.group(1))
            for existing in [key for key in headings if key >= level]:
                del headings[existing]
            headings[level] = _normalize_attr_text(match.group(2))
    sent_start = 0
    for boundary in _SENTENCE_END.finditer(text, 0, position):
        sent_start = boundary.end()
    after = _SENTENCE_END.search(text, position)
    sent_end = after.start() if after else len(text)
    sentence = _normalize_attr_text(text[sent_start:sent_end])
    parts = [headings[level] for level in sorted(headings) if headings[level]]
    if sentence:
        parts.append(sentence)
    return "\n".join(parts)


def _attribute_matches(claim_attr: str, cited_attr: str, scope: str) -> bool:
    """判定断言属性与引用属性一致：保留完整引用属性，仅允许补全同句或上级标题中的词。"""
    if not cited_attr:
        return False
    if claim_attr == cited_attr:
        return True
    if len(cited_attr) < 2:
        return False
    idx = claim_attr.find(cited_attr)
    if idx >= 0:
        surrounding = (claim_attr[:idx], claim_attr[idx + len(cited_attr) :])
        if all(not part or part in scope for part in surrounding):
            return True
    for split_at in range(2, len(cited_attr) - 1):
        left = cited_attr[:split_at]
        right = cited_attr[split_at:]
        left_idx = claim_attr.find(left)
        if left_idx < 0:
            continue
        right_idx = claim_attr.find(right, left_idx + len(left))
        if right_idx < 0:
            continue
        fragments = (
            claim_attr[:left_idx],
            claim_attr[left_idx + len(left) : right_idx],
            claim_attr[right_idx + len(right) :],
        )
        if all(not part or part in scope for part in fragments):
            return True
    return False


# ---------------------------------------------------------------- 数值与单位

# 货币/百分比/计数单位显式列出：中文里「160 万元」和「160 元」是同一串数字，
# 只做子串匹配必然放过。货币按「元」归一，允许 160 万元 ↔ 1600000 元 的显式换算；
# ``%`` 与「个百分点」是两种量纲，不允许互相替代。
MONEY_UNITS: dict[str, float] = {
    "亿元": 1e8,
    "亿": 1e8,
    "百万元": 1e6,
    "万元": 1e4,
    "万": 1e4,
    "千元": 1e3,
    "元": 1.0,
}
PERCENT_UNITS = ("个百分点", "百分点", "%", "％")
COUNT_UNITS = (
    "家",
    "工作日",
    "小时",
    "分钟",
    "秒",
    "天",
    "个",
    "次",
    "人",
    "件",
    "台",
    "套",
    "笔",
    "倍",
    "分",
)
TIME_UNITS = ("季度", "年度", "年", "月", "日", "周")
_ALL_UNITS = tuple(
    sorted({*MONEY_UNITS, *PERCENT_UNITS, *COUNT_UNITS, *TIME_UNITS}, key=len, reverse=True)
)
_UNIT_PATTERN = "|".join(re.escape(unit) for unit in _ALL_UNITS)
_CHINESE_UNIT_PATTERN = "|".join(re.escape(unit) for unit in _ALL_UNITS if unit not in {"万", "亿"})
_CHINESE_NUMBER = r"负?[零〇一二两三四五六七八九十百千万亿]+"
# 完整数字边界：160 不能命中 1160 / 1600 / 1.60，也不得从 P1 / P2 / Q3 / AB-12 / v2.1 中切数字
QUANTITY_RE = re.compile(
    rf"(?<![A-Za-z0-9.])(?<![A-Za-z]-)(?P<value>-?[0-9]+(?:\.[0-9]+)?)\s*(?P<unit>{_UNIT_PATTERN})?"
    rf"|百分之(?P<percentage>{_CHINESE_NUMBER}|[0-9]+(?:\.[0-9]+)?)"
    rf"|(?<![第负零〇一二两三四五六七八九十百千万亿])(?:"
    rf"(?P<chinese>{_CHINESE_NUMBER})\s*(?P<chinese_unit>{_CHINESE_UNIT_PATTERN})"
    rf"|(?P<bare_amount>负?[零〇一二两三四五六七八九]+[零〇一二两三四五六七八九十百千万亿]*[万亿])"
    rf"(?=\s*(?:$|[，、。；！？,;!?]))"
    rf")"
)

_CHINESE_DIGITS = {char: value for value, char in enumerate("零一二三四五六七八九")}
_CHINESE_DIGITS.update({"〇": 0, "两": 2})
_CHINESE_PLACES = {"十": 10, "百": 100, "千": 1000}


def _chinese_number(raw: str) -> int:
    total = section = digits = 0
    for char in raw.removeprefix("负"):
        if char in _CHINESE_DIGITS:
            digits = digits * 10 + _CHINESE_DIGITS[char]
        elif char in _CHINESE_PLACES:
            section += (digits or 1) * _CHINESE_PLACES[char]
            digits = 0
        else:
            section += digits
            if char == "亿":
                total = (total + section) * 100_000_000
            else:
                total += section * 10_000
            section = digits = 0
    value = total + section + digits
    return -value if raw.startswith("负") else value


@dataclass(frozen=True)
class Quantity:
    raw: str
    value: float
    unit: str
    position: int
    end: int

    @property
    def dimension(self) -> str:
        if self.unit in MONEY_UNITS:
            return "money"
        if self.unit in PERCENT_UNITS:
            return "percent"
        if self.unit in COUNT_UNITS:
            return "count"
        if self.unit in TIME_UNITS:
            return "time"
        return "none"

    @property
    def base_amount(self) -> float:
        return self.value * MONEY_UNITS[self.unit] if self.dimension == "money" else self.value


def extract_quantities(text: str) -> list[Quantity]:
    """抽取阿拉伯数字，以及带明确单位的中文整数。"""
    items: list[Quantity] = []
    for match in QUANTITY_RE.finditer(text):
        chinese = match.group("chinese")
        if chinese == "一" and match.start() > 0 and text[match.start() - 1] in "上下这那哪同":
            continue
        percentage = match.group("percentage")
        bare_amount = match.group("bare_amount")
        raw = percentage or chinese or bare_amount or match.group("value")
        value = float(raw) if raw[0].isascii() else _chinese_number(raw)
        items.append(
            Quantity(
                raw=raw,
                value=value,
                unit="%"
                if percentage
                else match.group("unit")
                or match.group("chinese_unit")
                or ("元" if bare_amount else ""),
                position=match.start(),
                end=match.end(),
            )
        )
    return items


def _same_amount(left: Quantity, right: Quantity) -> bool:
    if left.dimension == "money" and right.dimension == "money":
        return abs(left.base_amount - right.base_amount) <= max(1e-6, abs(left.base_amount) * 1e-9)
    return abs(left.value - right.value) <= 1e-9


# ---------------------------------------------------------------- 关系词（限定范围）

# 只覆盖明确的量化/许可关系，不做「语义级否定」：这些说法在制度类文本里句式稳定、
# 误判成本低；「并非所有 / 除非 / 未必」这类复杂否定不在范围内，宁可承认没覆盖。
_RELATION_GROUPS: dict[str, tuple[str, ...]] = {
    "上限": ("不超过", "不得超过", "最多", "不高于", "上限为", "上限"),
    "下限": ("不低于", "不得低于", "至少", "不少于", "下限为", "下限"),
    "禁止": ("禁止", "严禁", "不允许", "不得", "不可以", "不可", "不能"),
    "允许": ("允许", "可以", "可"),
    "超过": ("超过", "超出", "大于"),
    "低于": ("低于", "少于", "小于"),
}
_RELATION_WORDS = sorted(
    {word for words in _RELATION_GROUPS.values() for word in words}, key=len, reverse=True
)
_RELATION_WINDOW = 12


def _relation_before(text: str, position: int) -> str | None:
    snippet = text[max(0, position - _RELATION_WINDOW) : position]
    for group, words in _RELATION_GROUPS.items():
        if any(word in snippet for word in words):
            return group
    return None


def _quantity_failure(claim_quantity: Quantity, claim_text: str, cited_text: str) -> str | None:
    """答案里的一个数值能否被引用片段支撑：数值 + 单位 + 关系词三件套。"""
    cited_quantities = extract_quantities(cited_text)
    matches = [item for item in cited_quantities if _same_amount(claim_quantity, item)]
    if not matches:
        return f"数值 {claim_quantity.raw} 不在引用片段中"

    dimension = claim_quantity.dimension
    if dimension == "time":
        if any(item.unit == claim_quantity.unit for item in matches):
            return None
        return f"数值 {claim_quantity.raw} 的单位 {claim_quantity.unit} 与引用不符"
    if dimension == "none":
        # 引用里同一个数带了单位、答案却没写 → 单位无法确认，不放行（宁可拒答）
        if any(item.dimension not in {"time", "none"} for item in matches):
            return f"数值 {claim_quantity.raw} 缺少单位"
    elif dimension == "money":
        if not any(item.dimension == "money" for item in matches):
            return f"数值 {claim_quantity.raw} 的货币单位与引用不符"
    elif not any(item.unit == claim_quantity.unit for item in matches):
        return f"数值 {claim_quantity.raw} 的单位 {claim_quantity.unit} 与引用不符"

    claim_relation = _relation_before(claim_text, claim_quantity.position)
    if claim_relation:
        cited_relations = {
            relation
            for item in matches
            if (relation := _relation_before(cited_text, item.position)) is not None
        }
        if cited_relations and claim_relation not in cited_relations:
            return (
                f"数值 {claim_quantity.raw} 的关系词「{claim_relation}」"
                f"与引用的「{'、'.join(sorted(cited_relations))}」不符"
            )
    return None


# ---------------------------------------------------------------- 派生结论


@dataclass(frozen=True)
class RequestSpec:
    """问题是否要求「算一个数」，以及算哪种、朝哪个方向。"""

    kind: str  # delta | percentage
    direction: str | None  # increase | decrease

    @property
    def label(self) -> str:
        return "增长率" if self.kind == "percentage" else "差值"


_DELTA_HINTS = (
    "增长多少",
    "增加了多少",
    "增加多少",
    "多多少",
    "少多少",
    "差多少",
    "相差",
    "差值",
    "差额",
    "净增",
    "净减",
    "减少多少",
    "下降多少",
    "提高多少",
    "变化多少",
)
_PERCENT_HINTS = ("增长率", "增幅", "涨幅", "跌幅", "降幅", "百分点")
_INCREASE_WORDS = ("增长", "增加", "上升", "上涨", "提高", "提升")
_DECREASE_WORDS = ("下降", "减少", "降低", "下滑", "少多少", "低了")


def extract_request(question: str) -> RequestSpec | None:
    """识别「要求算差值/增长率」的问题。

    这是启发式而非语义理解：只认明确的比较式问法（增长多少、相差、增长率…）。
    认不出来就不加限制——宁可少拦，也不要凭空拒绝一个普通事实题。
    """
    if any(hint in question for hint in _PERCENT_HINTS):
        # 问「增长率/增幅」时方向本身就是答案，不预设（否则「增长率为 -3%」会被误判）
        return RequestSpec(kind="percentage", direction=None)
    if not any(hint in question for hint in _DELTA_HINTS):
        return None
    direction: str | None = None
    if any(word in question for word in _INCREASE_WORDS):
        direction = "increase"
    elif any(word in question for word in _DECREASE_WORDS):
        direction = "decrease"
    return RequestSpec(kind="delta", direction=direction)


def _recompute(claim: Claim, evidence_map: dict[str, Evidence]) -> tuple[float | None, str]:
    """从引用片段重新取左右两个值，算出差值/增长率；失败时返回原因。

    注意方向：``left - right`` 天然带符号，增长率也保留符号，这样「问增长却算成下降」
    可以被判为不成立，而不是只看绝对值对不对。
    """
    spec: dict[str, Any] = claim.derived_spec
    kind = spec.get("kind")
    if kind not in {"delta", "percentage"}:
        return None, "派生结论缺少可识别的计算类型"
    left_citation = str(spec.get("left_citation", ""))
    right_citation = str(spec.get("right_citation", ""))
    raw_left = spec.get("left_value")
    raw_right = spec.get("right_value")
    left_raw = "" if raw_left is None else str(raw_left).strip()
    right_raw = "" if raw_right is None else str(raw_right).strip()
    if not left_raw or not right_raw:
        return None, "派生结论缺少左右取值"
    if left_citation not in evidence_map or right_citation not in evidence_map:
        return None, "派生结论的引用不在证据集内"
    left_text = evidence_map[left_citation].text
    right_text = evidence_map[right_citation].text
    try:
        left = float(left_raw)
        right = float(right_raw)
    except ValueError:
        return None, "派生结论的取值不是数字"
    if kind == "percentage" and right == 0:
        return None, "百分比的基期为零，无法计算"
    left_values = [item.value for item in extract_quantities(left_text)]
    right_values = [item.value for item in extract_quantities(right_text)]
    if not any(abs(value - left) <= 1e-9 for value in left_values) or not any(
        abs(value - right) <= 1e-9 for value in right_values
    ):
        return None, "派生结论的左右取值不存在于对应引用片段"
    return (left - right if kind == "delta" else (left - right) / right * 100), ""


def _verify_derived(
    claim: Claim,
    evidence_map: dict[str, Evidence],
    tolerance: float,
) -> tuple[bool, str]:
    """重算 + 比对答案里的数值，且单位要说得清（百分比必须带 %/百分点）。"""
    actual, reason = _recompute(claim, evidence_map)
    if actual is None:
        return False, reason
    answer_quantities = extract_quantities(claim.text)
    tolerance = max(tolerance, 0.02)
    matched = [
        item
        for item in answer_quantities
        if abs(item.value - actual) <= tolerance or abs(item.value - abs(actual)) <= tolerance
    ]
    if not matched:
        return False, f"重算结果 {actual:.4f} 与答案数值不符"
    if claim.derived_spec.get("kind") == "percentage":
        if not any(item.unit in PERCENT_UNITS for item in matched):
            return False, "派生结论是百分比，但答案数值没有 %/百分点 单位"
    elif not any(item.dimension not in {"none", "time"} for item in matched):
        return False, "派生结论缺少单位"
    return True, ""


def verify_claims(
    claims: Sequence[Claim],
    evidence: Sequence[Evidence],
    *,
    coverage_threshold: float,
    derived_tolerance: float,
) -> VerificationReport:
    evidence_map = {item.citation_id: item for item in evidence}
    failures: list[str] = []
    for line, claim in enumerate(claims, start=1):
        if not claim.citations:
            failures.append(f"第 {line} 行缺少 [Sx] 引用")
            continue
        unknown = [cid for cid in claim.citations if cid not in evidence_map]
        if unknown:
            failures.append(f"第 {line} 行引用越界：{'、'.join(unknown)}")
            continue
        cited_text = " ".join(evidence_map[cid].text for cid in claim.citations)

        if not claim.derived:
            quantities = extract_quantities(claim.text)
            claim_prose = QUANTITY_RE.sub(" ", claim.text)
            cited_prose = QUANTITY_RE.sub(" ", cited_text)
            # 「未明确规定」是在报告「证据里没有这句话」，对它做措辞覆盖率检查自相矛盾，
            # 所以整条跳过。夹带的数值仍由下面的数值 / 单位 / 关系词 / 属性绑定校验兜底。
            if (
                _words(claim_prose)
                and not _declares_unspecified(claim.text)
                and _coverage(claim_prose, cited_prose) < coverage_threshold
            ):
                failures.append(f"第 {line} 行与引用片段的字符覆盖率不足")
            cited_bindings = [
                (
                    item,
                    _binding_attribute(source, item),
                    _relation_before(source, item.position),
                    _governing_scope(source, item.position),
                )
                for cid in claim.citations
                for source in (evidence_map[cid].text,)
                for item in extract_quantities(source)
                if item.dimension != "time"
            ]
            for quantity in quantities:
                problem = _quantity_failure(quantity, claim.text, cited_text)
                if problem:
                    failures.append(f"第 {line} 行{problem}")
                if quantity.dimension == "time":
                    continue
                attribute = _binding_attribute(claim.text, quantity)
                if not attribute:
                    continue
                claim_relation = _relation_before(claim.text, quantity.position)
                matched_bindings = [
                    (binding, scope)
                    for item, binding, relation, scope in cited_bindings
                    if _same_amount(quantity, item)
                    and (not claim_relation or relation in {None, claim_relation})
                    and (
                        item.unit == quantity.unit
                        or item.dimension == quantity.dimension == "money"
                    )
                ]
                if not any(
                    _attribute_matches(attribute, binding, scope)
                    for binding, scope in matched_bindings
                ):
                    cited_attributes = sorted({binding for binding, _ in matched_bindings})
                    failures.append(
                        f"第 {line} 行数值 {quantity.raw} 的属性 "
                        f"{attribute} 与引用 {cited_attributes} 不符"
                    )
        else:
            ok, reason = _verify_derived(claim, evidence_map, derived_tolerance)
            if not ok:
                failures.append(f"第 {line} 行派生数值重算失败：{reason}")
    return VerificationReport(ok=not failures, failures=tuple(failures))


def check_request_coverage(
    question: str,
    claims: Sequence[Claim],
    evidence: Sequence[Evidence],
    *,
    tolerance: float,
) -> tuple[bool, str]:
    """问题要求「算一个数」时，答案必须真的给出那个派生结论。

    只交两句原文不算回答：校验器会放过它们（各自都被引用支撑），但用户没拿到答案。
    这一步把「答非所问」挡在 success 之外，并给出可执行的失败原因。
    """
    spec = extract_request(question)
    if spec is None:
        return True, ""
    evidence_map = {item.citation_id: item for item in evidence}
    derived = [claim for claim in claims if claim.derived]
    if not derived:
        return False, (f"问题要求{spec.label}，但答案没有给出派生结论（只返回了原文片段）")
    last_reason = f"答案里的派生结论无法重算，不能算作回答了{spec.label}"
    for claim in derived:
        actual, reason = _recompute(claim, evidence_map)
        if actual is None:
            last_reason = f"派生结论无法重算：{reason}"
            continue
        if claim.derived_spec.get("kind") != spec.kind:
            last_reason = (
                f"问题要求{spec.label}，但派生结论的计算类型是 {claim.derived_spec.get('kind')}"
            )
            continue
        if spec.direction == "increase" and actual <= 0:
            last_reason = f"问题问的是增长，但重算结果是 {actual:.4f}（非正数）"
            continue
        if spec.direction == "decrease" and actual >= 0:
            last_reason = f"问题问的是下降，但重算结果是 {actual:.4f}（非负数）"
            continue
        matched = [
            item
            for item in extract_quantities(claim.text)
            if abs(item.value - actual) <= max(tolerance, 0.02)
            or abs(item.value - abs(actual)) <= max(tolerance, 0.02)
        ]
        if not matched:
            last_reason = "派生结论的数值与重算结果不一致"
            continue
        return True, ""
    return False, last_reason


# ---------------------------------------------------------------- 问题形态与断言形态

# 这里刻意**不做** NLI/蕴含判断。理由不是「做不了」，而是三条硬约束：
#   1. 加一次模型调用 = 每个请求多一次延迟与失败面，而这轮的目标是「收紧正确性」不是加组件；
#   2. 蕴含判定不可复现（同一输入不同次可能翻转），而校验结论要进 runs 快照、要能回放；
#   3. 裁判模型与被测模型同源时，NLI 会系统性地偏向自己那套说法。
# 因此改成「问题问什么形态，断言就得是什么形态」的确定性判定：可单测、可解释、零额外调用。
# 代价是只认句式稳定的问法，认不出来就不加限制（宁可少拦，不凭空拒答）。

_YES_NO_HINTS = (
    "是否",
    "能否",
    "可否",
    "是不是",
    "有没有",
    "需不需要",
    "要不要",
    "可不可以",
    "会不会",
    "算不算",
    "能不能",
)
_YES_NO_TAILS = ("吗", "么", "呢")
_QUESTION_PUNCT = "？?。！!，,、；;：: \t\n"
# 出现这些词就不是是非题：先排除，避免「什么」被当成「么」结尾、
# 「是多少」被当成「是否」。
_NON_YES_NO_HINTS = (
    "多少",
    "几",
    "多久",
    "多长",
    "多大",
    "多远",
    "谁",
    "哪里",
    "哪个",
    "哪些",
    "什么",
    "何时",
    "什么时候",
    "怎么",
    "如何",
)

# 判定词：回答「能不能 / 可不可以」时，答案里必须出现其中一个。
# 只收句式稳定的许可/禁止/有效性表达；不含裸「是 / 否」——它们太常见，会让判定形同虚设。
_JUDGEMENT_WORDS = (
    "不可以",
    "可以",
    "不可",
    "不能",
    "不得",
    "必须",
    "不需要",
    "需要",
    "无需",
    "不需",
    "不必",
    "允许",
    "不允许",
    "禁止",
    "严禁",
    "有效",
    "无效",
    "适用",
    "不适用",
    "支持",
    "不支持",
    "应当",
    "不予",
    "只能",
    "同意",
    "拒绝",
)


def is_yes_no(question: str) -> bool:
    """是否「能不能 / 可不可以 / ……吗」这类是非题。认不出来就返回 False。"""
    text = question.strip().rstrip(_QUESTION_PUNCT)
    if any(hint in text for hint in _YES_NO_HINTS):
        return True
    if not text.endswith(_YES_NO_TAILS):
        return False
    return not any(hint in text for hint in _NON_YES_NO_HINTS)


# 「文档没规定」本身是一种合法答复，因为它是可核对的：要么证据里确实没有规定，
# 要么有规定而模型没看见——后者必须拦住，否则「未明确」会变成万能挡箭牌。
_UNSPECIFIED_WORDS = (
    "未明确规定",
    "未明确",
    "未规定",
    "未说明",
    "未提及",
    "未写明",
    "没有明确",
    "没有规定",
)
# 强判定词：只认真正在「给规则」的表达。``有效`` / ``适用`` 这类是对某条款性质的描述，
# 不等于回答了「能不能」，所以不参与「文档有没有规定」的判定。
# 「不 + 动词」在制度文本里几乎总是规定（不结转 / 不予受理 / 不得转租），
# 因此否定式（不可 / 不能 / 不得 / 不予 / 无需 / 不需 / 不必）也在此列：
# 宁可把「未明确规定」这条出口判死（退回拒答），也不让它变成万能挡箭牌。
_EXPLICIT_MODALS = (
    "可以",
    "不可",
    "不能",
    "不得",
    "必须",
    "需要",
    "无需",
    "不需",
    "不必",
    "允许",
    "禁止",
    "严禁",
    "应当",
    "只能",
    "不予",
    # 制度文本里「上限 600 元」「不低于 99.9%」同样是规定；少了这几个词，
    # 模型对「住宿上限是多少」也能回一句「未明确规定」。
    "上限",
    "下限",
    "标准",
)


def _has_judgement(text: str) -> bool:
    return any(word in text for word in _JUDGEMENT_WORDS)


def _declares_unspecified(text: str) -> bool:
    return any(word in text for word in _UNSPECIFIED_WORDS)


# 少于这个汉字数的答案不做主题覆盖检查：「不可以」「需要」这类直接判定本来就不重复问题里的名词，
# 要求它们包含关键名词只会制造误拒。
_MIN_TOPIC_CHARS = 12
_STOP_TERMS = frozenset(
    {
        "是否",
        "能否",
        "可否",
        "多少",
        "什么",
        "怎么",
        "为何",
        "哪些",
        "哪个",
        "可以",
        "需要",
        "有没",
        "没有",
        "能不",
        "是不",
        "请问",
        "一下",
        "的话",
        "以及",
        "或者",
        "还是",
        "我们",
        "你们",
        "这个",
        "那个",
    }
)


def key_terms(question: str) -> tuple[str, ...]:
    """问题里的内容词（CJK 二元组 + 拉丁词），去掉疑问/语气/功能词。

    与检索共用 ``tokenize``：同一份切分口径，不必再造一套「关键词提取」。
    """
    seen: dict[str, None] = {}
    for token in tokenize(question):
        if len(token) < 2 or token in _STOP_TERMS:
            continue
        if token.isdigit():
            continue
        seen.setdefault(token, None)
    return tuple(seen)


def check_answer_shape(
    question: str,
    claims: Sequence[Claim],
    evidence: Sequence[Evidence] = (),
) -> tuple[bool, str]:
    """问题形态与断言形态是否匹配。

    是非题有三种合法答复，第四种才是「答非所问」：

    1. **给出判定**：可以 / 不可以 / 需要 / 不需要 / 允许 / 禁止…；
    2. **明说文档没规定**：「文档未明确规定能否结转」——这是可核对的答复，但只在
       被引用的证据里确实找不到强判定词时才成立，否则就是拿「未明确」当挡箭牌；
       而且只有是非题可以用它，事实题这么说等于没答；
    3. 短答案豁免 / 普通事实题不受影响；
    4. 只陈述同一条款的相关事实 → 拒。

    另外还有一道**主题地板**：答案有实质长度却一个问题里的内容词都不出现，说明答的是另一件事。
    少于 12 汉字不做这个检查——「不可以」这类直接判定本来就不重复问题里的名词。
    """
    answer = " ".join(claim.text for claim in claims)
    if not answer.strip():
        return True, ""
    spec = extract_request(question)
    if spec is not None and spec.kind in {"delta", "percentage"}:
        # 计算题由 check_request_coverage 负责，这里不重复判
        return True, ""

    if not is_yes_no(question) and _declares_unspecified(answer):
        # 「未明确规定」是是非题的合法答复之一；事实题这么说等于没答。
        # 这种形态在事实题上无法用覆盖率或数值校验独立复核，只能按拒答处理。
        return False, "证据不足以直接回答该问题"

    cjk_chars = sum(1 for char in answer if "\u4e00" <= char <= "\u9fff")
    if cjk_chars >= _MIN_TOPIC_CHARS:
        terms = key_terms(question)
        if terms and not any(term in answer for term in terms):
            return False, (
                f"答案与问题主题不符：{cjk_chars} 个汉字里没有出现问题里的任何内容词"
                f"（{'、'.join(terms[:4])}）"
            )

    if not is_yes_no(question):
        return True, ""

    evidence_map = {item.citation_id: item for item in evidence}
    cited_text = " ".join(
        evidence_map[cid].text for claim in claims for cid in claim.citations if cid in evidence_map
    )
    if _declares_unspecified(answer):
        if not any(word in cited_text for word in _EXPLICIT_MODALS):
            # 证据里真的没有规定，模型如实说「没写」——这比硬给一个「可以/不可以」更可信。
            return True, ""
    elif _has_judgement(answer):
        return True, ""

    hint = ""
    terms = key_terms(question)
    hits = [
        item.citation_id for item in evidence if terms and any(term in item.text for term in terms)
    ]
    if hits:
        hint = (
            f"（证据 {'、'.join(hits[:3])} 提到了相关关键词，但里面没有可直接引用的判定表述；"
            "若文档确实没规定，应明确写「未明确规定」而不是陈述相邻条款）"
        )
    return False, (
        "问题问的是「是否/能否」，但答案只陈述了相关事实、没有给出判定"
        "（可以 / 不可以 / 需要 / 不需要 / 允许 / 禁止…）" + hint
    )


# ---------------------------------------------------------------- 生成

SYSTEM_PROMPT = """你是「有据」的受约束作答器。只依据给定的证据片段回答问题。
硬性规则：
1. 输出必须是 JSON 对象，形如 {"claims": [{"text": "...", "citations": ["S1"], "derived": false}]}；
2. 每一行 text 是一个事实断言，必须至少带一个 citations，编号只能来自给定证据；
   非派生断言尽量沿用证据原文的主语与措辞，不要凭空增词或改写属性名；
3. 不许使用证据之外的知识，不许推测、不许补全；证据不足时返回 {"claims": []}；
4. 涉及差值/百分比时，必须设置 derived=true，并给出
   derived_spec: {"kind": "delta"|"percentage", "left_citation": "S1", "right_citation": "S2",
                 "left_value": "原文里的纯数字（不含单位）",
                 "right_value": "原文里的纯数字（不含单位）"}；
   校验器按 left_value - right_value（或 (left_value - right_value) / right_value * 100）重算，
   问「A 比 B 增长/增加多少」时 left_value 取 A、right_value 取 B，对不上就判失败；
5. 数值必须带上证据里的单位（元/万元/%、个百分点/天/小时…），单位不得改写或省略；
6. 问「是否/能否/可不可以」时，必须直接给出判定（可以 / 不可以 / 需要 / 不需要 / 允许 / 禁止），
   只陈述相关事实不算回答；若证据确实没有规定，就写「文档未明确规定……」并照常带引用，
   不要用相邻条款推断，也不要为了凑判定而改写原意；
7. 同一证据片段里有多条都直接相关的条款时，可以并列成多行（每行独立带引用），
   但只列与问题直接相关的，不要整段照抄；
8. 不要输出解释、markdown 或代码块。"""


def _render_evidence(evidence: Sequence[Evidence]) -> str:
    lines = []
    for item in evidence:
        location = f"第 {item.source.page_no} 页" if item.source.page_no else item.source.filename
        lines.append(f"[{item.citation_id}] {location} · {item.source.heading_path}\n{item.text}")
    return "\n\n".join(lines)


def parse_claims(payload: dict[str, Any], allowed: set[str]) -> list[Claim]:
    raw = payload.get("claims")
    if not isinstance(raw, list):
        raise GenerationError("模型输出缺少 claims 数组")
    claims: list[Claim] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        raw_citations = item.get("citations")
        if not text or not isinstance(raw_citations, list) or not raw_citations:
            continue
        citations = tuple(str(value) for value in raw_citations)
        unknown = [cid for cid in citations if cid not in allowed]
        if unknown:
            raise GenerationError(f"模型输出引用越界：{'、'.join(unknown)}")
        spec = item.get("derived_spec") or {}
        claims.append(
            Claim(
                text=text,
                citations=citations,
                derived=bool(item.get("derived", False)),
                derived_spec=spec if isinstance(spec, dict) else {},
            )
        )
    return claims


async def grounded_generate(
    chat: Any,
    *,
    question: str,
    evidence: Sequence[Evidence],
) -> list[Claim]:
    """结构化生成；不合法输出直接抛错，由上层降级。"""
    payload = await chat.complete_json(
        system=SYSTEM_PROMPT,
        user=f"问题：{question}\n\n证据：\n{_render_evidence(evidence)}",
    )
    claims = parse_claims(payload, {item.citation_id for item in evidence})
    if payload["claims"] == []:
        raise ModelAbstained("模型判定证据不足（返回空 claims），按契约拒答")
    if not claims:
        raise GenerationError("模型未输出带有效引用的断言")
    return claims


_SENTENCE_SPLIT_RE = re.compile(r"(?:(?<=[。！？；!?])|(?<=\.)(?!\d))\s*")


def extractive_fallback(
    evidence: Sequence[Evidence], *, question: str, max_sentences: int = 2
) -> list[Claim]:
    """降级路径：从证据里挑覆盖问题词元最多的原文整句，天然可回查。"""
    question_words = set(_words(question))
    candidates: list[tuple[float, Evidence, str]] = []
    for item in evidence:
        for sentence in _SENTENCE_SPLIT_RE.split(item.text):
            sentence = sentence.strip()
            if len(sentence) < 8:
                continue
            overlap = len(question_words & set(_words(sentence)))
            candidates.append((overlap, item, sentence))
    candidates.sort(key=lambda entry: (-entry[0], entry[1].citation_id))
    return [
        Claim(text=sentence, citations=(item.citation_id,), derived=False)
        for _, item, sentence in candidates[:max_sentences]
    ]


def render_answer(claims: Sequence[Claim]) -> str:
    return "\n".join(
        f"{claim.text} " + "".join(f"[{cid}]" for cid in claim.citations) for claim in claims
    )


CITED_LINE_RE = re.compile(r"^(?P<text>.+?)\s*(?P<cites>(?:\[S\d+\])+)$")


def parse_answer_claims(answer: str) -> list[Claim]:
    """从渲染后的答案反解断言，供评测侧**独立**复核。

    评测如果直接读运行时的中间对象，等于让实现给自己打分。这里只认公开响应里的
    「结论行 + [Sx]」，再用与运行时同一套校验器重算，才是外部审计口径。
    """
    claims: list[Claim] = []
    for line in answer.splitlines():
        match = CITED_LINE_RE.match(line.strip())
        if match is None:
            continue
        citations = tuple(f"S{digit}" for digit in CITATION_RE.findall(match.group("cites")))
        text = match.group("text").strip()
        if text and citations:
            claims.append(Claim(text=text, citations=citations))
    return claims
