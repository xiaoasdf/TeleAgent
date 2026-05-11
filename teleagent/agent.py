from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import settings
from .discovery import ArxivDiscovery, IeeeDiscovery
from .ingestion import PDFParser
from .models import NewsItem, PaperMetadata, PaperRecord
from .news import CommunicationNewsClient
from .retrieval import KnowledgeBase, SearchResult
from .storage import LocalStore
from .summarization import PaperSummarizer
from .text_utils import first_sentences, normalize_space, parse_json_object
from .tools import TOOL_SCHEMAS, ToolResult, dispatch
from .topic_classifier import TopicClassifier


class TeleAgent:
    def __init__(self) -> None:
        self.store = LocalStore()
        self.kb = KnowledgeBase(self.store)
        self.pdf_parser = PDFParser()
        self.summarizer = PaperSummarizer()
        self.topic_classifier = TopicClassifier()
        self.arxiv = ArxivDiscovery()
        self.ieee = IeeeDiscovery(llm=self.summarizer.llm)
        self.news = CommunicationNewsClient()
        self.current_paper_id: str | None = None

    def ingest_pdf(self, pdf_path: str | Path, summarize: bool = True) -> PaperRecord:
        record = self.pdf_parser.parse(pdf_path)
        self._assign_topic(record)
        if summarize and not record.summary:
            record.summary = self.summarizer.summarize(record, use_llm=True)
        self.kb.add_paper(record)
        self.current_paper_id = record.metadata.paper_id
        return record

    def summarize_paper(self, paper_id: str) -> dict[str, str]:
        record = self.store.load_paper(paper_id)
        if not record:
            raise KeyError(f"Paper not found: {paper_id}")
        self._assign_topic(record)
        record.summary = self.summarizer.summarize(record, use_llm=True)
        self.store.save_paper(record)
        return record.summary

    def ask(self, question: str, limit: int = 5, paper_id: str | None = None) -> dict[str, object]:
        return self.kb.answer(question, limit=limit, paper_id=paper_id)

    def handle_message(
        self,
        message: str,
        uploaded_pdf: str | Path | None = None,
        paper_id: str | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        message = normalize_space(message)
        if uploaded_pdf:
            record = self.ingest_pdf(uploaded_pdf)
            analysis = self.analyze_paper(record.metadata.paper_id)
            return {
                "task": "paper_upload",
                "message": f"已读取并入库论文：{record.metadata.title}",
                "paper_id": record.metadata.paper_id,
                "record": record,
                "analysis": analysis,
            }

        if self.summarizer.llm.available:
            try:
                return self.chat(history or [], message)
            except Exception:
                pass

        return self._handle_message_rule_based(message, paper_id)

    def chat(
        self,
        history: list[dict[str, Any]],
        user_message: str,
        max_iterations: int | None = None,
    ) -> dict[str, Any]:
        if max_iterations is None:
            max_iterations = int(os.environ.get("TELEAGENT_AGENT_MAX_STEPS", "4"))

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(max_iterations)}
        ]
        for entry in history[-12:]:
            role = entry.get("role")
            content = entry.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": str(content)})
        messages.append({"role": "user", "content": user_message})

        tool_traces: list[dict[str, Any]] = []
        dominant_payload: dict[str, Any] = {}
        dominant_task: str | None = None
        executed: set[tuple[str, str]] = set()
        final_text = ""

        for _ in range(max_iterations):
            response = self.summarizer.llm.chat(messages, tools=TOOL_SCHEMAS, tool_choice="auto")
            tool_calls = response.get("tool_calls") or []
            if not tool_calls:
                final_text = response.get("content") or ""
                break

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.get("content") or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments_json"]},
                    }
                    for tc in tool_calls
                ],
            }
            messages.append(assistant_msg)

            for tc in tool_calls:
                name = tc.get("name") or ""
                raw_args = tc.get("arguments_json") or ""
                signature = (name, raw_args)
                if signature in executed:
                    observation = "已经在上一步调用过该工具且参数相同，请基于已有结果回答或调用其它工具。"
                    tool_result = ToolResult(observation=observation, payload={}, task="duplicate")
                else:
                    tool_result = dispatch(self, name, raw_args)
                    executed.add(signature)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or "",
                        "name": name,
                        "content": tool_result.observation,
                    }
                )
                tool_traces.append(
                    {
                        "name": name,
                        "args": _safe_json_load(raw_args),
                        "observation": tool_result.observation,
                        "task": tool_result.task,
                    }
                )
                if tool_result.task not in {"error", "duplicate"} and not dominant_payload:
                    dominant_payload = tool_result.payload
                    dominant_task = tool_result.task
        else:
            try:
                forced = self.summarizer.llm.chat(messages, tools=None, tool_choice="none")
                final_text = forced.get("content") or ""
            except Exception:
                final_text = ""
            if not final_text:
                final_text = "已达到工具调用上限，请重新描述需求。"

        result: dict[str, Any] = {
            "task": dominant_task or "chat",
            "message": final_text or dominant_payload.get("message", ""),
            "tool_traces": tool_traces,
        }
        for key in ("items", "analysis", "answer", "summary", "source", "error", "skipped",
                    "paper_id", "output_dir", "files", "evidence"):
            if key in dominant_payload:
                result[key] = dominant_payload[key]
        if "paper_id" not in result and self.current_paper_id:
            result["paper_id"] = self.current_paper_id
        return result

    def chat_stream(
        self,
        history: list[dict[str, Any]],
        user_message: str,
        max_iterations: int | None = None,
    ):
        if max_iterations is None:
            max_iterations = int(os.environ.get("TELEAGENT_AGENT_MAX_STEPS", "4"))

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(max_iterations)}
        ]
        for entry in history[-12:]:
            role = entry.get("role")
            content = entry.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": str(content)})
        messages.append({"role": "user", "content": user_message})

        tool_traces: list[dict[str, Any]] = []
        dominant_payload: dict[str, Any] = {}
        dominant_task: str | None = None
        executed: set[tuple[str, str]] = set()

        for _ in range(max_iterations):
            try:
                events = self.summarizer.llm.chat_stream(
                    messages, tools=TOOL_SCHEMAS, tool_choice="auto"
                )
                content_so_far = ""
                tool_calls: list[dict[str, Any]] = []
                deltas_emitted = 0
                for event in events:
                    etype = event.get("type")
                    if etype == "delta":
                        text = event.get("text") or ""
                        if text:
                            yield {"type": "delta", "text": text}
                            deltas_emitted += 1
                    elif etype == "done":
                        content_so_far = event.get("content") or ""
                        tool_calls = event.get("tool_calls") or []
            except Exception as exc:
                yield {"type": "error", "exc": exc}
                return

            if not tool_calls:
                final_text = content_so_far
                yield {
                    "type": "final",
                    "result": self._build_chat_result(
                        final_text, dominant_task, dominant_payload, tool_traces
                    ),
                }
                return

            if deltas_emitted:
                yield {"type": "reset"}

            messages.append(
                {
                    "role": "assistant",
                    "content": content_so_far,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments_json"]},
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                name = tc.get("name") or ""
                raw_args = tc.get("arguments_json") or ""
                signature = (name, raw_args)
                if signature in executed:
                    observation = "已经在上一步调用过该工具且参数相同，请基于已有结果回答或调用其它工具。"
                    tool_result = ToolResult(observation=observation, payload={}, task="duplicate")
                else:
                    tool_result = dispatch(self, name, raw_args)
                    executed.add(signature)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or "",
                        "name": name,
                        "content": tool_result.observation,
                    }
                )
                trace = {
                    "name": name,
                    "args": _safe_json_load(raw_args),
                    "observation": tool_result.observation,
                    "task": tool_result.task,
                }
                tool_traces.append(trace)
                yield {"type": "tool_done", "trace": trace}
                if tool_result.task not in {"error", "duplicate"} and not dominant_payload:
                    dominant_payload = tool_result.payload
                    dominant_task = tool_result.task

        try:
            forced = self.summarizer.llm.chat(messages, tools=None, tool_choice="none")
            final_text = forced.get("content") or ""
        except Exception:
            final_text = ""
        if not final_text:
            final_text = "已达到工具调用上限，请重新描述需求。"
        yield {
            "type": "final",
            "result": self._build_chat_result(final_text, dominant_task, dominant_payload, tool_traces),
        }

    def _build_chat_result(
        self,
        final_text: str,
        dominant_task: str | None,
        dominant_payload: dict[str, Any],
        tool_traces: list[dict[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "task": dominant_task or "chat",
            "message": final_text or dominant_payload.get("message", ""),
            "tool_traces": tool_traces,
        }
        for key in ("items", "analysis", "answer", "summary", "source", "error", "skipped",
                    "paper_id", "output_dir", "files", "evidence"):
            if key in dominant_payload:
                result[key] = dominant_payload[key]
        if "paper_id" not in result and self.current_paper_id:
            result["paper_id"] = self.current_paper_id
        return result

    def _build_system_prompt(self, max_iterations: int) -> str:
        today = datetime.now().strftime("%Y-%m-%d")
        return (
            "你是 TeleAgent，通信领域科研助手，使用中文回答。\n\n"
            "你拥有一组工具：检索 IEEE/arXiv 最新论文、获取通信行业新闻、对当前已上传论文做结构化分析、"
            "基于本地知识库回答问题、生成论文复现脚手架。\n\n"
            "调用原则：\n"
            "1. 当请求需要外部数据/检索结果/对论文做结构化处理时，调用相应工具。\n"
            "2. 普通寒暄、概念解释、或基于上下文已能直接回答时，不要调用工具，直接对话。\n"
            f"3. 一次回答可串联多个工具，最多 {max_iterations} 步；不要重复调用同一工具同样的参数。\n"
            "4. 工具结果是事实依据；最终回答要引用关键来源（论文标题、新闻链接、引用编号）。\n"
            "5. 工具失败或证据不足时明确告知，不要编造。\n\n"
            f"会话上下文：当前论文 ID：{self.current_paper_id or '无'}；今天日期：{today}。\n\n"
            "工具选择提示：\n"
            "- 提到 IEEE/Xplore → search_recent_ieee_papers\n"
            "- 提到 arXiv/预印本 → search_recent_arxiv_papers\n"
            "- 行业新闻/动态 → search_recent_communication_news\n"
            "- 分析/解析/总结这篇论文 → analyze_current_paper\n"
            "- 复现/生成代码/脚手架 → generate_reproduction\n"
            "- 针对已上传论文的具体技术问题 → ask_knowledge_base"
        )

    def _handle_message_rule_based(
        self,
        message: str,
        paper_id: str | None,
    ) -> dict[str, Any]:
        if _is_recent_paper_search_intent(message):
            papers = self.search_recent_ieee_papers(days=30, limit=10)
            return {
                "task": "paper_search",
                "message": _format_paper_search_message(papers, self.ieee.last_error),
                "items": papers,
                "source": "ieee",
                "error": self.ieee.last_error,
            }

        if _is_news_intent(message):
            items = self.search_recent_valuable_news(days=7, limit=5)
            summary = self.summarize_recent_news(items, days=7)
            return {
                "task": "news",
                "message": summary,
                "items": items,
                "summary": summary,
                "skipped": list(self.news.last_skip_reasons),
            }

        if _is_reproduction_intent(message):
            resolved = self._resolve_paper_id(paper_id)
            result = self.generate_reproduction(resolved)
            return {
                "task": "reproduction",
                "message": f"已生成复现脚手架：{result['output_dir']}",
                **result,
            }

        if _is_paper_analysis_intent(message):
            resolved = self._resolve_paper_id(paper_id)
            analysis = self.analyze_paper(resolved)
            return {
                "task": "paper_analysis",
                "message": _format_analysis_message(analysis),
                "paper_id": resolved,
                "analysis": analysis,
            }

        scoped_paper_id = paper_id or self.current_paper_id
        answer = self.ask(message, limit=5, paper_id=scoped_paper_id)
        return {
            "task": "qa",
            "message": str(answer["answer"]),
            "answer": answer,
            "paper_id": scoped_paper_id,
        }

    def analyze_paper(self, paper_id: str) -> dict[str, Any]:
        record = self.store.load_paper(paper_id)
        if not record:
            raise KeyError(f"Paper not found: {paper_id}")
        self.current_paper_id = paper_id
        self._assign_topic(record)
        if not record.summary:
            record.summary = self.summarizer.summarize(record, use_llm=True)
            self.store.save_paper(record)

        evidence = self._collect_paper_evidence(paper_id)
        analysis = self._analyze_paper_locally(record, evidence)
        if self.summarizer.llm.available:
            try:
                llm_analysis = self._analyze_paper_with_llm(record, evidence)
                if llm_analysis:
                    analysis.update(llm_analysis)
            except Exception:
                pass

        return {
            "paper_id": paper_id,
            "title": record.metadata.title,
            "topic": record.metadata.primary_topic,
            "tags": record.metadata.tags,
            "analysis": analysis,
            "evidence": _evidence_to_dicts(evidence),
        }

    def generate_reproduction(self, paper_id: str) -> dict[str, Any]:
        record = self.store.load_paper(paper_id)
        if not record:
            raise KeyError(f"Paper not found: {paper_id}")
        self.current_paper_id = paper_id
        evidence = self._collect_reproduction_evidence(paper_id)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = settings.data_dir / "generated" / f"repro_{paper_id}_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=False)

        files = {
            "README.md": _reproduction_readme(record, evidence),
            "config.json": _reproduction_config(record),
            "main.py": _reproduction_main_py(record),
            "requirements.txt": "numpy>=1.24\nmatplotlib>=3.8\n",
            "notes.md": self._reproduction_notes(record, evidence),
        }
        written_files = []
        for name, content in files.items():
            path = output_dir / name
            path.write_text(content, encoding="utf-8")
            written_files.append(str(path))
        return {
            "paper_id": paper_id,
            "title": record.metadata.title,
            "output_dir": str(output_dir),
            "files": written_files,
            "evidence": _evidence_to_dicts({"复现要点": evidence}),
        }

    def search_recent_papers(self, topic: str = "", days: int = 30, limit: int = 10) -> list[PaperMetadata]:
        return self.arxiv.search_recent(topic=topic, days=days, limit=limit)

    def search_recent_ieee_papers(self, topic: str = "", days: int = 30, limit: int = 10) -> list[PaperMetadata]:
        return self.ieee.search_recent(topic=topic, days=days, limit=limit)

    def brief_paper(self, metadata: PaperMetadata) -> dict[str, str]:
        if metadata.source == "ieee":
            return self.ieee.brief(metadata)
        return self.arxiv.brief(metadata)

    def add_arxiv_metadata(self, metadata: PaperMetadata) -> PaperRecord:
        record = PaperRecord(metadata=metadata)
        self._assign_topic(record)
        metadata.primary_topic = record.metadata.primary_topic
        metadata.tags = record.metadata.tags
        return self.store.add_metadata_only_paper(metadata)

    def search_comm_news(self, topic: str = "", days: int = 30, limit: int = 10) -> list[NewsItem]:
        items = self.news.search(topic=topic, days=days, limit=limit)
        self.store.save_news_items(items)
        return items

    def search_today_valuable_news(self, limit: int = 5, date: str | None = None) -> list[NewsItem]:
        items = self.news.search_today_valuable(limit=limit, date=date)
        self.store.save_news_items(items)
        return items

    def summarize_today_news(self, items: list[NewsItem]) -> str:
        return self.news.summarize_today_news(items)

    def search_recent_valuable_news(
        self,
        days: int = 7,
        limit: int = 5,
        end_date: str | None = None,
    ) -> list[NewsItem]:
        items = self.news.search_recent_valuable(days=days, limit=limit, end_date=end_date)
        self.store.save_news_items(items)
        return items

    def summarize_recent_news(self, items: list[NewsItem], days: int = 7) -> str:
        return self.news.summarize_recent_news(items, days=days)

    def brief_news(self, item: NewsItem) -> dict[str, str]:
        return self.news.brief(item)

    def _collect_paper_evidence(self, paper_id: str) -> dict[str, list[SearchResult]]:
        queries = {
            "摘要": "abstract contribution problem objective",
            "方法": "method algorithm framework model proposed scheme",
            "实验": "experiment simulation baseline dataset evaluation result performance",
            "已有方法对比": "related work baseline compare existing method outperform",
            "创新点": "novel propose contribution innovation",
        }
        return {label: self.kb.search(query, limit=4, paper_id=paper_id) for label, query in queries.items()}

    def _collect_reproduction_evidence(self, paper_id: str) -> list[SearchResult]:
        query = "simulation dataset baseline parameter SNR antenna channel metric experiment code implementation"
        return self.kb.search(query, limit=8, paper_id=paper_id)

    def _analyze_paper_with_llm(
        self,
        record: PaperRecord,
        evidence: dict[str, list[SearchResult]],
    ) -> dict[str, str]:
        blocks = []
        for label, results in evidence.items():
            blocks.append(f"## {label}")
            for index, result in enumerate(results, start=1):
                blocks.append(f"[{label}-{index}] {result.citation}\n{normalize_space(result.text)[:1000]}")
        response = self.summarizer.llm.complete(
            "你是通信领域科研助手。只能基于论文摘要和检索片段分析，不要编造。",
            (
                "请输出 JSON 对象，字段必须为：摘要、方法、实验、创新点、已有方法对比。"
                "每个字段使用中文，结论要尽量引用片段编号；证据不足时明确说明。\n\n"
                f"论文标题：{record.metadata.title}\n"
                f"论文摘要：{record.metadata.abstract}\n"
                f"已有自动摘要：{json.dumps(record.summary, ensure_ascii=False)}\n\n"
                "检索片段：\n"
                + "\n\n".join(blocks)
            ),
        )
        parsed = parse_json_object(response)
        if parsed:
            return {key: str(value) for key, value in parsed.items()}
        return {"DeepSeek分析": response}

    def _analyze_paper_locally(
        self,
        record: PaperRecord,
        evidence: dict[str, list[SearchResult]],
    ) -> dict[str, str]:
        summary = record.summary or {}
        return {
            "摘要": record.metadata.abstract or summary.get("一句话贡献", "未提取到论文摘要。"),
            "方法": summary.get("方法概述") or _first_evidence_text(evidence.get("方法", []), "未定位到明确方法段落。"),
            "实验": summary.get("实验设置") or _first_evidence_text(evidence.get("实验", []), "未定位到明确实验段落。"),
            "创新点": summary.get("一句话贡献")
            or _first_evidence_text(evidence.get("创新点", []), "未定位到明确创新点段落。"),
            "已有方法对比": _first_evidence_text(
                evidence.get("已有方法对比", []),
                "未定位到 Related Work、baseline 或与已有方法对比的明确证据。",
            ),
        }

    def _reproduction_notes(self, record: PaperRecord, evidence: list[SearchResult]) -> str:
        context = "\n\n".join(
            f"[{index}] {result.citation}\n{normalize_space(result.text)[:900]}"
            for index, result in enumerate(evidence, start=1)
        )
        if self.summarizer.llm.available:
            try:
                return self.summarizer.llm.complete(
                    "你是通信论文复现助手。只能基于给定论文片段生成复现说明。",
                    (
                        "请用中文 Markdown 输出复现说明，包含：任务目标、需要补齐的参数、baseline、评价指标、"
                        "可先运行的最小实验、主要不确定点。不要声称已经复现实验结果。\n\n"
                        f"论文标题：{record.metadata.title}\n"
                        f"自动摘要：{json.dumps(record.summary, ensure_ascii=False)}\n\n"
                        f"复现相关片段：\n{context}"
                    ),
                )
            except Exception:
                pass
        return _local_reproduction_notes(record, evidence)

    def _resolve_paper_id(self, paper_id: str | None = None) -> str:
        if paper_id:
            return paper_id
        if self.current_paper_id:
            return self.current_paper_id
        records = self.store.list_papers()
        if not records:
            raise ValueError("还没有可用论文。请先上传论文 PDF。")
        records.sort(key=lambda record: record.metadata.created_at, reverse=True)
        self.current_paper_id = records[0].metadata.paper_id
        return self.current_paper_id

    def _assign_topic(self, record: PaperRecord) -> None:
        topic = self.topic_classifier.classify(record)
        record.metadata.primary_topic = topic.primary_topic
        record.metadata.tags = topic.tags


def _safe_json_load(raw: Any) -> Any:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return parse_json_object(raw) or raw


def _is_news_intent(message: str) -> bool:
    lowered = message.lower()
    return "新闻" in message or "news" in lowered


def _is_recent_paper_search_intent(message: str) -> bool:
    lowered = message.lower()
    if "news" in lowered or "新闻" in message:
        return False
    paper_terms = ["论文", "paper", "papers"]
    search_terms = ["搜索", "查找", "找", "最新", "最近", "search", "recent", "latest"]
    ieee_terms = ["ieee", "xplore"]
    if any(term in lowered for term in ieee_terms):
        return True
    return any(term in message.lower() for term in paper_terms) and any(
        term in message.lower() for term in search_terms
    )


def _is_reproduction_intent(message: str) -> bool:
    lowered = message.lower()
    return any(term in message for term in ["复现", "代码", "脚手架"]) or "reproduce" in lowered


def _is_paper_analysis_intent(message: str) -> bool:
    terms = ["读取论文", "分析论文", "摘要", "方法", "实验", "创新点", "已有方法", "相关段落", "对比"]
    return any(term in message for term in terms)


def _format_analysis_message(result: dict[str, Any]) -> str:
    analysis = result.get("analysis", {})
    lines = [f"### {result.get('title', '论文分析')}"]
    for key in ["摘要", "方法", "实验", "创新点", "已有方法对比"]:
        if key in analysis:
            lines.append(f"**{key}**：{analysis[key]}")
    return "\n\n".join(lines)


def _format_paper_search_message(papers: list[PaperMetadata], error: str = "") -> str:
    if not papers:
        return error or "没有从 IEEE Xplore 找到可解析的最近通信论文。"
    lines = ["### IEEE 最近通信论文"]
    for index, paper in enumerate(papers, start=1):
        brief_summary = paper.one_sentence_zh or paper.summary_zh or first_sentences(paper.abstract, 1)
        lines.append(
            f"{index}. [{paper.title}]({paper.url})\n"
            f"   - 日期：{paper.published or '未知'}\n"
            f"   - 出版物：{paper.publication_title or '未知'}\n"
            f"   - 总结：{brief_summary}"
        )
    return "\n".join(lines)


def _first_evidence_text(results: list[SearchResult], fallback: str) -> str:
    if not results:
        return fallback
    result = results[0]
    return f"{first_sentences(result.text, 2, max_chars=520)}（来源：{result.citation}）"


def _evidence_to_dicts(evidence: dict[str, list[SearchResult]] | list[SearchResult]) -> list[dict[str, Any]]:
    if isinstance(evidence, list):
        iterable = [("复现要点", result) for result in evidence]
    else:
        iterable = [(label, result) for label, results in evidence.items() for result in results]
    rows = []
    for label, result in iterable:
        rows.append(
            {
                "task": label,
                "score": result.score,
                "paper_id": result.paper_id,
                "citation": result.citation,
                "section": result.section,
                "page": result.page,
                "source_kind": result.source_kind,
                "text": normalize_space(result.text)[:800],
            }
        )
    return rows


_parse_json_object = parse_json_object


def _reproduction_config(record: PaperRecord) -> str:
    config = {
        "paper_id": record.metadata.paper_id,
        "paper_title": record.metadata.title,
        "random_seed": 7,
        "num_trials": 100,
        "snr_db": [0, 5, 10, 15, 20],
        "num_antennas": 8,
        "num_users": 4,
        "channel_model": "TODO: replace with the channel model extracted from the paper",
        "metric": "spectral_efficiency",
    }
    return json.dumps(config, ensure_ascii=False, indent=2) + "\n"


def _reproduction_main_py(record: PaperRecord) -> str:
    title = record.metadata.title.replace('"', '\\"')
    return f'''"""Minimal reproduction scaffold for: {title}.

This script is intentionally conservative. Replace the TODO blocks with the
exact system model, parameters, and proposed algorithm from the paper.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Config:
    random_seed: int
    num_trials: int
    snr_db: list[float]
    num_antennas: int
    num_users: int
    channel_model: str
    metric: str


def load_config(path: str | Path = "config.json") -> Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Config(
        random_seed=int(raw["random_seed"]),
        num_trials=int(raw["num_trials"]),
        snr_db=[float(value) for value in raw["snr_db"]],
        num_antennas=int(raw["num_antennas"]),
        num_users=int(raw["num_users"]),
        channel_model=str(raw["channel_model"]),
        metric=str(raw["metric"]),
    )


def generate_channel(cfg: Config, rng: np.random.Generator) -> np.ndarray:
    # TODO: Replace this Rayleigh placeholder with the paper's channel model.
    real = rng.normal(size=(cfg.num_users, cfg.num_antennas))
    imag = rng.normal(size=(cfg.num_users, cfg.num_antennas))
    return (real + 1j * imag) / np.sqrt(2.0)


def baseline_beamforming(channel: np.ndarray) -> np.ndarray:
    weights = np.ones(channel.shape[1], dtype=np.complex128)
    return weights / np.linalg.norm(weights)


def proposed_method(channel: np.ndarray) -> np.ndarray:
    # TODO: Implement the paper's proposed algorithm here.
    # The current placeholder uses maximum-ratio transmission.
    weights = np.conjugate(channel.mean(axis=0))
    norm = np.linalg.norm(weights)
    return weights / norm if norm > 0 else baseline_beamforming(channel)


def spectral_efficiency(channel: np.ndarray, beam: np.ndarray, snr_linear: float) -> float:
    gains = np.abs(channel @ beam) ** 2
    return float(np.mean(np.log2(1.0 + snr_linear * gains)))


def run(cfg: Config) -> dict[str, list[float]]:
    rng = np.random.default_rng(cfg.random_seed)
    results = {{"snr_db": cfg.snr_db, "baseline": [], "proposed": []}}
    for snr_db in cfg.snr_db:
        snr_linear = 10 ** (snr_db / 10.0)
        baseline_scores = []
        proposed_scores = []
        for _ in range(cfg.num_trials):
            channel = generate_channel(cfg, rng)
            baseline_scores.append(spectral_efficiency(channel, baseline_beamforming(channel), snr_linear))
            proposed_scores.append(spectral_efficiency(channel, proposed_method(channel), snr_linear))
        results["baseline"].append(float(np.mean(baseline_scores)))
        results["proposed"].append(float(np.mean(proposed_scores)))
    return results


def plot_results(results: dict[str, list[float]], output: str | Path = "results.png") -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(results["snr_db"], results["baseline"], marker="o", label="Baseline")
    plt.plot(results["snr_db"], results["proposed"], marker="s", label="Proposed placeholder")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Spectral efficiency (bit/s/Hz)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)


def main() -> None:
    cfg = load_config()
    results = run(cfg)
    Path("results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_results(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
'''


def _reproduction_readme(record: PaperRecord, evidence: list[SearchResult]) -> str:
    citations = "\n".join(
        f"- {result.citation}: {first_sentences(result.text, 1, max_chars=220)}" for result in evidence[:6]
    )
    return f"""# 论文复现脚手架

论文：{record.metadata.title}

这个目录是第一版可运行脚手架，不代表已经完整复现论文结果。`main.py` 里保留了需要替换的 TODO，包括信道模型、核心算法、baseline 和实验参数。

## 运行

```powershell
python -m pip install -r requirements.txt
python main.py
```

运行后会生成 `results.json` 和 `results.png`。

## 需要回到论文核对的证据

{citations or "- 暂未检索到足够的复现相关片段。"}
"""


def _local_reproduction_notes(record: PaperRecord, evidence: list[SearchResult]) -> str:
    lines = [
        "# 复现说明",
        "",
        f"- 论文：{record.metadata.title}",
        "- 当前脚手架使用 Rayleigh 信道和 MRT 占位实现，必须替换为论文原始系统模型。",
        "- 优先核对：信道模型、天线/用户数量、SNR 范围、baseline、评价指标、随机种子或数据集。",
        "- 不确定参数保留在 `config.json` 和 `main.py` 的 TODO 中。",
        "",
        "## 检索到的相关片段",
    ]
    for result in evidence:
        lines.append(f"- {result.citation}: {first_sentences(result.text, 1, max_chars=260)}")
    return "\n".join(lines) + "\n"
