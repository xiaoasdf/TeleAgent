"""Tool registry exposed to the LLM for function-calling.

Each tool wraps an existing high-level method on TeleAgent and returns a
ToolResult: an `observation` text fed back to the LLM, plus a `payload`
dict consumed by the Streamlit UI to render rich cards. Schemas follow
OpenAI function-calling format and are language-agnostic; descriptions
are written in Chinese to help the model pick the right tool.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from .config import settings
from .text_utils import normalize_space, parse_json_object

if TYPE_CHECKING:
    from .agent import TeleAgent


@dataclass
class ToolResult:
    observation: str
    payload: dict[str, Any] = field(default_factory=dict)
    task: str = "chat"


ToolFn = Callable[["TeleAgent", dict[str, Any]], ToolResult]


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_recent_ieee_papers",
            "description": "搜索 IEEE Xplore 最近 N 天发表的通信领域论文。当用户希望了解最新的 IEEE 通信论文、Xplore 上的新工作时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "可选检索主题关键词，例如 'RIS'、'mmWave'。留空表示通用通信领域。",
                    },
                    "days": {
                        "type": "integer",
                        "description": "最近多少天，默认 30。",
                        "minimum": 1,
                        "maximum": 365,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "返回论文数量，默认 10。",
                        "minimum": 1,
                        "maximum": 50,
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_recent_arxiv_papers",
            "description": "搜索 arXiv 最近 N 天的通信相关预印本（eess.SP / cs.IT / cs.NI）。当用户提到 arXiv、预印本或 IEEE 搜索失败时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "可选检索主题关键词。"},
                    "days": {"type": "integer", "minimum": 1, "maximum": 365},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_recent_communication_news",
            "description": "搜索并总结最近 N 天通信行业的有价值新闻（Reuters、Light Reading、Telecoms.com、新浪等）。当用户问行业动态、新闻、最新进展时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "days": {"type": "integer", "minimum": 1, "maximum": 30, "description": "最近多少天，默认 7。"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "返回新闻数，默认 5。"},
                    "end_date": {
                        "type": "string",
                        "description": "可选 ISO 日期 (YYYY-MM-DD)，作为时间窗口的结束日期。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_current_paper",
            "description": "对当前/指定论文做结构化分析：摘要、方法、实验、创新点、与已有方法对比。仅当用户要求分析、解析或总结一篇已上传的论文时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "论文 ID。可省略，将使用当前会话默认论文。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_reproduction",
            "description": "为当前/指定论文生成可运行的 Python 复现脚手架（README、config.json、main.py 等）。仅当用户明确要求复现、生成代码或脚手架时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "论文 ID。可省略，将使用当前会话默认论文。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "通用 web 搜索（Tavily）。当用户询问通信领域之外的实时信息、GitHub 仓库、博客、公司动态等本地知识库与已有专用工具覆盖不到的内容时调用。需要 TAVILY_API_KEY。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词，必填。"},
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "返回结果数，默认 5。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "抓取并提取 URL 的正文。当用户给出明确链接、或 web_search 返回的链接需要细读时调用。不要用于 IEEE/arXiv 论文（已有专用工具）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "完整 URL，必填。"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_knowledge_base",
            "description": "基于本地知识库（已入库论文片段）回答具体问题，返回带引用的中文答案。当用户问到当前论文或知识库内容里能找到答案的具体技术问题时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "用户的具体问题，必填。"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "检索片段数量，默认 5。"},
                    "paper_id": {
                        "type": "string",
                        "description": "可选，限制只在指定论文内检索；留空表示全部知识库。",
                    },
                },
                "required": ["question"],
            },
        },
    },
]


def _tool_search_ieee(agent: "TeleAgent", args: dict[str, Any]) -> ToolResult:
    from .agent import _format_paper_search_message

    topic = str(args.get("topic") or "")
    days = int(args.get("days") or 30)
    limit = int(args.get("limit") or 10)
    papers = agent.search_recent_ieee_papers(topic=topic, days=days, limit=limit)
    error = getattr(agent.ieee, "last_error", "") or ""
    return ToolResult(
        observation=_format_paper_search_message(papers, error),
        payload={"items": papers, "source": "ieee", "error": error},
        task="paper_search",
    )


def _tool_search_arxiv(agent: "TeleAgent", args: dict[str, Any]) -> ToolResult:
    topic = str(args.get("topic") or "")
    days = int(args.get("days") or 30)
    limit = int(args.get("limit") or 10)
    papers = agent.search_recent_papers(topic=topic, days=days, limit=limit)
    if not papers:
        observation = "没有从 arXiv 找到符合条件的最近通信预印本。"
    else:
        lines = ["### arXiv 最近通信预印本"]
        for index, paper in enumerate(papers, start=1):
            lines.append(
                f"{index}. [{paper.title}]({paper.url})\n"
                f"   - 日期：{paper.published or '未知'}\n"
                f"   - 一句话：{paper.one_sentence_zh or paper.summary_zh or ''}"
            )
        observation = "\n".join(lines)
    return ToolResult(
        observation=observation,
        payload={"items": papers, "source": "arxiv", "error": ""},
        task="paper_search",
    )


def _tool_search_news(agent: "TeleAgent", args: dict[str, Any]) -> ToolResult:
    days = int(args.get("days") or 7)
    limit = int(args.get("limit") or 5)
    end_date = args.get("end_date") or None
    items = agent.search_recent_valuable_news(days=days, limit=limit, end_date=end_date)
    summary = agent.summarize_recent_news(items, days=days)
    return ToolResult(
        observation=summary or "近 7 天没有从已配置来源找到具有通信价值的新闻。",
        payload={
            "items": items,
            "summary": summary,
            "skipped": list(getattr(agent.news, "last_skip_reasons", []) or []),
        },
        task="news",
    )


def _tool_analyze_paper(agent: "TeleAgent", args: dict[str, Any]) -> ToolResult:
    from .agent import _format_analysis_message

    raw_id = args.get("paper_id")
    paper_id = agent._resolve_paper_id(str(raw_id) if raw_id else None)
    analysis = agent.analyze_paper(paper_id)
    return ToolResult(
        observation=_format_analysis_message(analysis),
        payload={"paper_id": paper_id, "analysis": analysis},
        task="paper_analysis",
    )


def _tool_generate_reproduction(agent: "TeleAgent", args: dict[str, Any]) -> ToolResult:
    raw_id = args.get("paper_id")
    paper_id = agent._resolve_paper_id(str(raw_id) if raw_id else None)
    result = agent.generate_reproduction(paper_id)
    output_dir = result.get("output_dir", "")
    return ToolResult(
        observation=f"已生成复现脚手架：{output_dir}",
        payload={**result, "paper_id": paper_id},
        task="reproduction",
    )


def _tool_web_search(agent: "TeleAgent", args: dict[str, Any]) -> ToolResult:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolResult(
            observation="web_search 需要提供 query 字段。",
            payload={"error": "missing query"},
            task="error",
        )
    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not api_key:
        return ToolResult(
            observation="未配置 TAVILY_API_KEY，请先在环境变量中设置后重试。",
            payload={"error": "missing TAVILY_API_KEY"},
            task="error",
        )
    max_results = max(1, min(10, int(args.get("max_results") or 5)))
    payload = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "include_answer": False,
        "search_depth": "basic",
    }

    import requests

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            response = requests.post(
                settings.tavily_endpoint,
                json=payload,
                timeout=settings.request_timeout,
                headers={"User-Agent": settings.user_agent},
            )
            response.raise_for_status()
            data = response.json()
            break
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(1.0)
                continue
            return ToolResult(
                observation=f"web_search 调用失败：{exc}",
                payload={"error": str(exc), "tool": "web_search"},
                task="error",
            )
    else:
        return ToolResult(
            observation=f"web_search 调用失败：{last_exc}",
            payload={"error": str(last_exc) if last_exc else "unknown"},
            task="error",
        )

    items = data.get("results") or []
    if not items:
        return ToolResult(
            observation=f"Tavily 没有返回与「{query}」相关的结果。",
            payload={"items": [], "query": query},
            task="web_search",
        )
    lines = [f"### Web 搜索：{query}"]
    for index, item in enumerate(items, start=1):
        title = (item.get("title") or "").strip() or item.get("url", "")
        url = item.get("url", "")
        content = normalize_space(item.get("content") or "")[:280]
        lines.append(f"{index}. [{title}]({url})\n   {content}")
    return ToolResult(
        observation="\n".join(lines),
        payload={"items": items, "query": query},
        task="web_search",
    )


def _tool_fetch_url(agent: "TeleAgent", args: dict[str, Any]) -> ToolResult:
    url = str(args.get("url") or "").strip()
    if not url:
        return ToolResult(
            observation="fetch_url 需要提供 url 字段。",
            payload={"error": "missing url"},
            task="error",
        )

    import requests
    from bs4 import BeautifulSoup

    try:
        response = requests.get(
            url,
            timeout=settings.request_timeout,
            headers={"User-Agent": settings.user_agent},
        )
        response.raise_for_status()
    except Exception as exc:
        return ToolResult(
            observation=f"fetch_url 抓取失败：{exc}",
            payload={"error": str(exc), "url": url},
            task="error",
        )
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside", "header"]):
        tag.decompose()
    title = (soup.title.string if soup.title and soup.title.string else "").strip()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = normalize_space(main.get_text(separator="\n"))
    max_chars = 30000
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars] + "\n…[正文过长已截断]"
    observation = f"# {title or url}\n\n{text}" if text else f"# {title or url}\n\n(无可读正文)"
    return ToolResult(
        observation=observation,
        payload={"url": url, "title": title, "text": text, "truncated": truncated},
        task="fetch_url",
    )


def _tool_ask_knowledge_base(agent: "TeleAgent", args: dict[str, Any]) -> ToolResult:
    question = str(args.get("question") or "").strip()
    if not question:
        return ToolResult(
            observation="知识库提问需要提供 question 字段。",
            payload={"error": "missing question"},
            task="error",
        )
    limit = int(args.get("limit") or 5)
    raw_id = args.get("paper_id")
    paper_id = str(raw_id) if raw_id else (agent.current_paper_id or None)
    answer = agent.ask(question, limit=limit, paper_id=paper_id)
    return ToolResult(
        observation=str(answer.get("answer", "")) or "知识库中没有找到相关内容。",
        payload={"answer": answer, "paper_id": paper_id},
        task="qa",
    )


TOOL_REGISTRY: dict[str, ToolFn] = {
    "search_recent_ieee_papers": _tool_search_ieee,
    "search_recent_arxiv_papers": _tool_search_arxiv,
    "search_recent_communication_news": _tool_search_news,
    "analyze_current_paper": _tool_analyze_paper,
    "generate_reproduction": _tool_generate_reproduction,
    "ask_knowledge_base": _tool_ask_knowledge_base,
    "web_search": _tool_web_search,
    "fetch_url": _tool_fetch_url,
}


def _coerce_args(raw_args_json: Any) -> dict[str, Any]:
    if isinstance(raw_args_json, dict):
        return raw_args_json
    if not raw_args_json:
        return {}
    if not isinstance(raw_args_json, str):
        return {}
    try:
        parsed = json.loads(raw_args_json)
    except json.JSONDecodeError:
        parsed = parse_json_object(raw_args_json)
    return parsed if isinstance(parsed, dict) else {}


def dispatch(agent: "TeleAgent", name: str, raw_args_json: Any) -> ToolResult:
    if name not in TOOL_REGISTRY:
        return ToolResult(
            observation=f"未知工具：{name}",
            payload={"error": "unknown_tool", "tool": name},
            task="error",
        )
    args = _coerce_args(raw_args_json)
    try:
        return TOOL_REGISTRY[name](agent, args)
    except Exception as exc:
        return ToolResult(
            observation=f"工具 {name} 调用失败：{exc}",
            payload={"error": str(exc), "tool": name},
            task="error",
        )
