from __future__ import annotations

import json
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from teleagent.agent import TeleAgent
from teleagent.conversations import generate_conversation_title
from teleagent.storage import LocalStore


st.set_page_config(page_title="TeleAgent", page_icon="TA", layout="wide")


@st.cache_resource
def get_agent() -> TeleAgent:
    return TeleAgent()


agent = get_agent()
store = LocalStore()


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _new_conversation_id() -> str:
    return uuid.uuid4().hex[:16]


def _init_blank_conversation() -> None:
    st.session_state["current_conversation_id"] = _new_conversation_id()
    st.session_state["conversation_title"] = "新对话"
    st.session_state["conversation_title_source"] = "default"
    st.session_state["conversation_created_at"] = _now_iso()
    st.session_state["chat_messages"] = []
    st.session_state["current_paper_id"] = None
    agent.current_paper_id = None


def _load_conversation(conversation_id: str) -> None:
    conversation = store.load_conversation(conversation_id)
    if not conversation:
        _init_blank_conversation()
        return
    st.session_state["current_conversation_id"] = conversation_id
    st.session_state["conversation_title"] = conversation.get("title") or "新对话"
    st.session_state["conversation_title_source"] = conversation.get("title_source") or "loaded"
    st.session_state["conversation_created_at"] = conversation.get("created_at") or _now_iso()
    st.session_state["chat_messages"] = conversation.get("messages") or []
    st.session_state["current_paper_id"] = conversation.get("current_paper_id") or None
    agent.current_paper_id = st.session_state["current_paper_id"]


def _ensure_conversation_loaded() -> None:
    if st.session_state.get("conversation_loaded"):
        return
    conversations = store.list_conversations()
    if conversations:
        _load_conversation(str(conversations[0]["conversation_id"]))
    else:
        _init_blank_conversation()
    st.session_state["conversation_loaded"] = True


def _user_message_count() -> int:
    return sum(1 for item in st.session_state.get("chat_messages", []) if item.get("role") == "user")


def _maybe_generate_title_from_user_message(prompt: str) -> None:
    if _user_message_count() != 1:
        return
    if st.session_state.get("conversation_title_source") not in {"default", "fallback"}:
        return
    st.session_state["conversation_title"] = generate_conversation_title(agent.summarizer.llm, prompt)
    st.session_state["conversation_title_source"] = "llm"


def _paper_title_from_result(result: dict[str, Any]) -> str:
    record = result.get("record")
    if not record:
        return ""
    if isinstance(record, dict):
        metadata = record.get("metadata") or {}
        return str(metadata.get("title") or "").strip()
    metadata = getattr(record, "metadata", None)
    return str(getattr(metadata, "title", "") or "").strip()


def _maybe_apply_paper_title(result: dict[str, Any]) -> None:
    if result.get("task") != "paper_upload" or _user_message_count() != 1:
        return
    title = _paper_title_from_result(result)
    if title:
        st.session_state["conversation_title"] = title[:60]
        st.session_state["conversation_title_source"] = "paper"


def _current_conversation_payload() -> dict[str, Any] | None:
    messages = st.session_state.get("chat_messages", [])
    if not messages:
        return None
    now = _now_iso()
    return {
        "conversation_id": st.session_state["current_conversation_id"],
        "title": st.session_state.get("conversation_title") or "新对话",
        "title_source": st.session_state.get("conversation_title_source") or "default",
        "created_at": st.session_state.get("conversation_created_at") or now,
        "updated_at": now,
        "current_paper_id": st.session_state.get("current_paper_id") or None,
        "messages": messages,
    }


def _save_current_conversation() -> None:
    payload = _current_conversation_payload()
    if payload:
        store.save_conversation(payload)


def _save_uploaded_pdf(uploaded) -> Path:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.getbuffer())
        return Path(tmp.name)


def _conversation_history_for_agent(prompt: str) -> list[dict[str, Any]]:
    messages = list(st.session_state["chat_messages"])
    if messages and messages[-1].get("role") == "user" and messages[-1].get("content") == prompt:
        messages = messages[:-1]
    return [
        {"role": m["role"], "content": m["content"]}
        for m in messages[-12:]
        if m.get("role") in {"user", "assistant"} and m.get("content")
    ]


def _run_agent_message(prompt: str, uploaded_pdf: Path | None = None) -> dict[str, Any]:
    history = _conversation_history_for_agent(prompt)
    result = agent.handle_message(prompt, uploaded_pdf=uploaded_pdf, history=history)
    if result.get("paper_id"):
        st.session_state["current_paper_id"] = result["paper_id"]
        agent.current_paper_id = result["paper_id"]
    return result


def _append_assistant_result(result: dict[str, Any]) -> None:
    st.session_state["chat_messages"].append(
        {
            "role": "assistant",
            "content": result.get("message", ""),
            "payload": result,
        }
    )


def _value(item: Any, key: str, default: Any = "") -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _render_paper_cards(papers) -> None:
    for paper in papers:
        if isinstance(paper, dict):
            brief = {
                "published": paper.get("published", ""),
                "title": paper.get("title", ""),
                "authors": ", ".join(paper.get("authors") or []),
                "publication": paper.get("publication_title", "未知"),
                "abstract_zh": paper.get("summary_zh", ""),
                "one_sentence": paper.get("one_sentence_zh", ""),
                "abstract": paper.get("abstract", ""),
                "url": paper.get("url", ""),
                "research_area": ", ".join(paper.get("categories") or []),
                "why_interesting": paper.get("summary_zh", ""),
            }
            source = paper.get("source")
        else:
            brief = agent.brief_paper(paper)
            source = paper.source
        with st.expander(f"{brief.get('published', '')} | {brief['title']}"):
            st.write(f"作者：{brief.get('authors', '')}")
            if source == "ieee":
                st.write(f"出版物：{brief.get('publication', '未知')}")
                st.write(f"中文摘要：{brief.get('abstract_zh', '')}")
                st.write(f"一句话总结：{brief.get('one_sentence', '')}")
                if brief.get("abstract"):
                    st.markdown("**英文摘要**")
                    st.write(brief["abstract"])
                if brief.get("url"):
                    st.link_button("打开 IEEE Xplore", brief["url"])
            else:
                st.write(f"研究方向：{brief.get('research_area', '')}")
                st.write(f"一句话介绍：{brief.get('one_sentence', '')}")
                st.write(f"值得关注：{brief.get('why_interesting', '')}")
                if brief.get("url"):
                    st.link_button("打开 arXiv", brief["url"])
                paper_id = _value(paper, "paper_id")
                if not isinstance(paper, dict) and st.button("加入知识库元数据", key=f"add-{paper_id}"):
                    record = agent.add_arxiv_metadata(paper)
                    st.success(f"已加入知识库：{record.metadata.primary_topic}")


def _render_news_items(items) -> None:
    for item in items:
        if isinstance(item, dict):
            brief = {
                "published": item.get("published", ""),
                "title": item.get("title", ""),
                "source": item.get("source", ""),
                "related_tech": "、".join(item.get("keywords") or item.get("tags") or []),
                "summary": item.get("summary", ""),
                "url": item.get("url", ""),
            }
        else:
            brief = agent.brief_news(item)
        with st.expander(f"{brief['published']} | {brief['title']}"):
            st.write(f"来源：{brief['source']}")
            st.write(f"关键词：{brief['related_tech'] or '未提取'}")
            st.write(f"一句话摘要：{brief['summary']}")
            if brief.get("url"):
                st.link_button("打开来源", brief["url"])


def _render_agent_result(result: dict[str, Any]) -> None:
    task = result.get("task")
    if task in {"paper_upload", "paper_analysis"}:
        analysis = result.get("analysis", {}).get("analysis", {})
        if analysis:
            cols = st.columns(2)
            for index, key in enumerate(["摘要", "方法", "实验", "创新点", "已有方法对比"]):
                with cols[index % 2]:
                    st.markdown(f"**{key}**")
                    st.write(analysis.get(key, "未生成"))
        evidence = result.get("analysis", {}).get("evidence", [])
        if evidence:
            with st.expander("检索片段"):
                for item in evidence[:8]:
                    st.write(f"- {item['citation']}：{item['text']}")
    elif task == "paper_search":
        papers = result.get("items", [])
        if papers:
            _render_paper_cards(papers)
        elif result.get("error"):
            st.warning(result["error"])
    elif task == "news":
        _render_news_items(result.get("items", []))
    elif task == "reproduction":
        st.success(result.get("message", "已生成复现脚手架。"))
        for path in result.get("files", []):
            st.code(path)
    elif task == "qa":
        citations = result.get("answer", {}).get("citations", [])
        if citations:
            st.markdown("**出处**")
            for citation in citations:
                st.write(f"- {citation}")

    traces = result.get("tool_traces") or []
    if traces:
        with st.expander(f"工具调用记录（{len(traces)} 步）"):
            for index, trace in enumerate(traces, start=1):
                st.markdown(f"**Step {index}: `{trace.get('name', '')}`**")
                args = trace.get("args", {})
                if args:
                    try:
                        st.code(json.dumps(args, ensure_ascii=False, indent=2), language="json")
                    except TypeError:
                        st.write(args)
                st.write(trace.get("observation", ""))


def _stream_agent_response(prompt: str) -> dict[str, Any] | None:
    history = _conversation_history_for_agent(prompt)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        partial = ""
        result: dict[str, Any] | None = None
        try:
            for event in agent.chat_stream(history, prompt):
                etype = event.get("type")
                if etype == "delta":
                    partial += event.get("text", "")
                    placeholder.markdown(partial)
                elif etype == "reset":
                    partial = ""
                    placeholder.markdown("_…正在调用工具…_")
                elif etype == "tool_done":
                    trace = event.get("trace") or {}
                    placeholder.markdown(f"_…已完成 `{trace.get('name', '')}`，继续生成…_")
                elif etype == "final":
                    result = event.get("result")
                elif etype == "error":
                    raise event.get("exc") or RuntimeError("chat_stream error")
        except Exception:
            return None
        if result is None:
            return None
        placeholder.markdown(result.get("message") or partial or "")
    if result.get("paper_id"):
        st.session_state["current_paper_id"] = result["paper_id"]
        agent.current_paper_id = result["paper_id"]
    return result


def _process_user_prompt(prompt: str, uploaded_pdf: Path | None = None, spinner: str = "Agent 正在处理...") -> None:
    st.session_state["chat_messages"].append({"role": "user", "content": prompt})
    _maybe_generate_title_from_user_message(prompt)
    _save_current_conversation()

    can_stream = uploaded_pdf is None and getattr(agent.summarizer.llm, "available", False)
    result: dict[str, Any] | None = None
    if can_stream:
        result = _stream_agent_response(prompt)
    if result is None:
        with st.spinner(spinner):
            try:
                result = _run_agent_message(prompt, uploaded_pdf=uploaded_pdf)
            except Exception as exc:
                result = {"task": "error", "message": f"任务失败：{exc}"}
    _maybe_apply_paper_title(result)
    _append_assistant_result(result)
    _save_current_conversation()
    st.rerun()


_ensure_conversation_loaded()
if st.session_state.get("current_paper_id"):
    agent.current_paper_id = st.session_state["current_paper_id"]


with st.sidebar:
    if st.button("新对话", type="primary", use_container_width=True):
        _init_blank_conversation()
        st.rerun()

    st.subheader("历史对话")
    for conversation in store.list_conversations():
        conversation_id = str(conversation.get("conversation_id"))
        title = conversation.get("title") or "未命名对话"
        prefix = "● " if conversation_id == st.session_state.get("current_conversation_id") else ""
        if st.button(f"{prefix}{title}", key=f"conversation-{conversation_id}", use_container_width=True):
            _load_conversation(conversation_id)
            st.rerun()

    if st.session_state.get("chat_messages"):
        if st.button("删除当前对话", use_container_width=True):
            store.delete_conversation(st.session_state["current_conversation_id"])
            remaining = store.list_conversations()
            if remaining:
                _load_conversation(str(remaining[0]["conversation_id"]))
            else:
                _init_blank_conversation()
            st.rerun()

    st.divider()
    st.subheader("运行状态")
    st.write(f"DeepSeek：{'已配置' if agent.summarizer.llm.available else '未配置'}")
    st.write(f"Qwen：{'已配置' if agent.pdf_parser.qwen_api_key else '未配置'}")
    st.write(
        "PaddleOCR："
        f"{'已配置' if agent.pdf_parser.paddleocr_api_url and agent.pdf_parser.paddleocr_api_token else '未配置'}"
    )
    st.write(f"当前论文：`{agent.current_paper_id or '无'}`")


st.title("TeleAgent")
st.caption("通信领域科研 Agent。上传论文、检索论文、搜索新闻、知识库问答和复现生成都可以直接在对话里提出。")

uploaded = st.file_uploader("上传论文 PDF", type=["pdf"], key="chat_pdf")
read_pdf_clicked = st.button("读取上传 PDF", type="primary", disabled=uploaded is None)

for message in st.session_state["chat_messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message.get("content") or "")
        if message["role"] == "assistant" and message.get("payload"):
            _render_agent_result(message["payload"])

if read_pdf_clicked and uploaded:
    _process_user_prompt(
        "读取论文，提取摘要、方法、实验，检索相关段落，总结创新点并对比已有方法。",
        uploaded_pdf=_save_uploaded_pdf(uploaded),
        spinner="正在读取论文并生成结构化分析...",
    )

prompt = st.chat_input("输入任务，例如：搜索最近通信论文 / 搜索最近通信新闻 / 复现这篇论文")
if prompt:
    pdf_path = _save_uploaded_pdf(uploaded) if uploaded and not agent.current_paper_id else None
    _process_user_prompt(prompt, uploaded_pdf=pdf_path)
