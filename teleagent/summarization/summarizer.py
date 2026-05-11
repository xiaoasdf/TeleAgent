from __future__ import annotations

import json
import re

from ..config import COMMUNICATION_TOPICS
from ..llm import LLMClient
from ..models import PaperRecord
from ..text_utils import extract_keywords, first_sentences, normalize_space


class PaperSummarizer:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def summarize(self, record: PaperRecord, use_llm: bool = True) -> dict[str, str]:
        if use_llm and self.llm.available:
            try:
                return self._summarize_with_llm(record)
            except Exception:
                pass
        return self._summarize_heuristic(record)

    def _summarize_with_llm(self, record: PaperRecord) -> dict[str, str]:
        context = self._context(record, max_chars=9000)
        response = self.llm.complete(
            "你是通信领域科研助手。请严格基于输入论文内容总结，不要编造。",
            (
                "请用中文输出一个 JSON 对象，字段必须包括："
                "一句话贡献、研究问题、方法概述、通信系统模型、信道假设、关键公式、实验设置、"
                "主要结果、图表解读、局限性、复现要点、研究方向标签。"
                "如果证据不足，明确写“原文证据不足”。\n\n"
                f"论文标题：{record.metadata.title}\n"
                f"摘要：{record.metadata.abstract}\n"
                f"正文片段：\n{context}"
            ),
        )
        parsed = _parse_json_object(response)
        if parsed:
            return {key: str(value) for key, value in parsed.items()}
        fallback = self._summarize_heuristic(record)
        fallback["DeepSeek原始总结"] = response
        return fallback

    def _summarize_heuristic(self, record: PaperRecord) -> dict[str, str]:
        abstract = normalize_space(record.metadata.abstract)
        context = self._context(record)
        combined = f"{abstract}\n{context}"
        tags = extract_keywords(combined, COMMUNICATION_TOPICS, limit=8)

        contribution = self._sentence_with(combined, ["propose", "proposes", "present", "introduce", "novel"])
        problem = self._sentence_with(combined, ["challenge", "problem", "aim", "objective", "address"])
        method = self._sentence_with(combined, ["method", "algorithm", "framework", "architecture", "scheme"])
        system_model = self._sentence_with(combined, ["system model", "base station", "user", "antenna", "channel"])
        channel = self._sentence_with(combined, ["channel", "fading", "path loss", "rayleigh", "rician"])
        experiment = self._sentence_with(combined, ["simulation", "experiment", "dataset", "numerical", "performance"])
        result = self._sentence_with(combined, ["outperform", "improve", "gain", "result", "achieve"])

        figure_briefs = [fig.brief for fig in record.figures[:5] if fig.brief]
        table_briefs = [table.brief for table in record.tables[:3] if table.brief]

        return {
            "一句话贡献": contribution or first_sentences(abstract or context, 1),
            "研究问题": problem or "论文研究问题需要结合 Introduction 和 System Model 进一步确认。",
            "方法概述": method or first_sentences(abstract or context, 2),
            "通信系统模型": system_model or "未在自动摘要中定位到明确系统模型描述。",
            "信道假设": channel or "未在自动摘要中定位到明确的信道模型或衰落假设。",
            "关键公式": self._formula_hint(context),
            "实验设置": experiment or "未在自动摘要中定位到明确实验设置。",
            "主要结果": result or "未在自动摘要中定位到明确结果陈述。",
            "图表解读": "；".join(figure_briefs + table_briefs) or "未提取到可解读的图表。",
            "局限性": self._sentence_with(combined, ["limitation", "future work", "assume", "assumption"])
            or "自动摘要未发现显式局限性描述。",
            "复现要点": self._repro_hint(combined),
            "研究方向标签": "、".join(tags) or "通信科研",
        }

    @staticmethod
    def _context(record: PaperRecord, max_chars: int = 7000) -> str:
        parts = []
        total = 0
        for chunk in record.chunks:
            prefix = f"[p.{chunk.page} {chunk.section}] " if chunk.page else ""
            text = prefix + chunk.text
            parts.append(text)
            total += len(text)
            if total >= max_chars:
                break
        return "\n\n".join(parts)[:max_chars]

    @staticmethod
    def _sentence_with(text: str, keywords: list[str]) -> str:
        sentences = re.split(r"(?<=[.!?。！？])\s+", normalize_space(text))
        for sentence in sentences:
            lowered = sentence.lower()
            if any(keyword in lowered for keyword in keywords) and 30 <= len(sentence) <= 500:
                return sentence
        return ""

    @staticmethod
    def _formula_hint(text: str) -> str:
        if re.search(r"\b(eq\.?|equation|formula|optimization problem|objective function)\b", text, re.I):
            return "正文中出现公式、优化问题或目标函数描述，建议在原文对应页码核查变量定义和约束条件。"
        if re.search(r"[A-Za-z]\s*=\s*[^,.;]{3,}", text):
            return "正文中检测到数学表达式，建议结合公式上下文解析变量含义。"
        return "自动摘要未定位到关键公式。"

    @staticmethod
    def _repro_hint(text: str) -> str:
        hints = []
        for key in ["simulation", "dataset", "baseline", "parameter", "SNR", "antenna", "channel"]:
            if key.lower() in text.lower():
                hints.append(key)
        if hints:
            return "复现时优先核对这些要素：" + "、".join(dict.fromkeys(hints))
        return "复现时建议先抽取信道模型、参数表、baseline、评价指标和仿真随机种子。"


def _parse_json_object(text: str) -> dict[str, object]:
    text = text.strip()
    if not text:
        return {}
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
