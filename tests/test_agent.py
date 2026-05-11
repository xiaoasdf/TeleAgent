import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from teleagent.agent import TeleAgent
from teleagent.models import DocumentChunk, NewsItem, PaperMetadata, PaperRecord
from teleagent.retrieval import KnowledgeBase, VectorIndex
from teleagent.storage import LocalStore
from teleagent.summarization import PaperSummarizer


class FailingLLM:
    @property
    def available(self):
        return True

    def complete(self, system, user):
        raise RuntimeError("boom")


class ScriptedLLM:
    def __init__(self, responses, stream_responses=None):
        self.responses = list(responses)
        self.stream_responses = list(stream_responses or [])
        self.calls = []
        self.stream_calls = []

    @property
    def available(self):
        return True

    def complete(self, system, user):
        raise RuntimeError("scripted LLM does not implement complete")

    def chat(self, messages, tools=None, tool_choice="auto", temperature=0.2):
        self.calls.append({"messages": messages, "tools": tools, "tool_choice": tool_choice})
        if not self.responses:
            return {"content": "no more scripted responses", "tool_calls": [], "raw": None}
        return self.responses.pop(0)

    def chat_stream(self, messages, tools=None, tool_choice="auto", temperature=0.2):
        self.stream_calls.append({"messages": messages, "tools": tools, "tool_choice": tool_choice})
        if not self.stream_responses:
            yield {"type": "done", "content": "", "tool_calls": []}
            return
        for event in self.stream_responses.pop(0):
            yield event


class AgentWorkflowTest(unittest.TestCase):
    def _agent_with_paper(self, tmp: str) -> TeleAgent:
        agent = TeleAgent()
        agent.store = LocalStore(Path(tmp) / "store")
        agent.kb = KnowledgeBase(agent.store, llm=FailingLLM(), vector_index=VectorIndex(embedder=None))
        agent.summarizer = PaperSummarizer(llm=FailingLLM())
        record = PaperRecord(
            metadata=PaperMetadata(
                paper_id="p1",
                title="RIS Beamforming Paper",
                abstract="This paper proposes a beamforming method for 6G wireless communication.",
            ),
            chunks=[
                DocumentChunk(
                    chunk_id="c1",
                    paper_id="p1",
                    text=(
                        "The proposed method optimizes beamforming under a Rician channel. "
                        "Simulation experiments compare the method with a baseline and improve throughput."
                    ),
                    section="Method",
                    page=3,
                )
            ],
        )
        agent.kb.add_paper(record)
        agent.current_paper_id = "p1"
        return agent

    def test_handle_message_routes_news_intent(self):
        agent = TeleAgent()
        agent.summarizer.llm = SimpleNamespace(available=False)
        item = NewsItem(
            news_id="n1",
            title="6G spectrum update",
            source="Reuters Media & Telecom",
            published="2026-05-03",
            url="https://example.test/news",
            summary="DeepSeek summary",
        )
        with patch.object(agent, "search_recent_valuable_news", return_value=[item]) as search:
            with patch.object(agent, "summarize_recent_news", return_value="news summary") as summarize:
                result = agent.handle_message("搜索最近通信新闻")

        self.assertEqual(result["task"], "news")
        search.assert_called_once_with(days=7, limit=5)
        summarize.assert_called_once()
        self.assertEqual(result["items"], [item])

    def test_handle_message_routes_recent_paper_search_to_ieee(self):
        agent = TeleAgent()
        agent.summarizer.llm = SimpleNamespace(available=False)
        paper = PaperMetadata(
            paper_id="ieee-1",
            title="6G Beamforming",
            source="ieee",
            url="https://ieeexplore.ieee.org/document/1",
            abstract="This paper proposes a 6G beamforming method.",
            summary_zh="中文摘要",
            one_sentence_zh="一句话总结",
        )
        with patch.object(agent, "search_recent_ieee_papers", return_value=[paper]) as search:
            result = agent.handle_message("搜索最近通信论文")

        self.assertEqual(result["task"], "paper_search")
        self.assertEqual(result["source"], "ieee")
        search.assert_called_once_with(days=30, limit=10)
        self.assertIn("IEEE", result["message"])

    def test_handle_message_routes_paper_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent_with_paper(tmp)

            result = agent.handle_message("总结创新点并对比已有方法")

            self.assertEqual(result["task"], "paper_analysis")
            self.assertEqual(result["paper_id"], "p1")
            self.assertIn("创新点", result["analysis"]["analysis"])

    def test_ingest_pdf_preserves_parser_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = TeleAgent()
            agent.store = LocalStore(Path(tmp) / "store")
            agent.kb = KnowledgeBase(agent.store, llm=FailingLLM(), vector_index=VectorIndex(embedder=None))
            parser_summary = {"一句话贡献": "Parser Qwen summary"}
            record = PaperRecord(
                metadata=PaperMetadata(paper_id="p1", title="Parsed"),
                summary=parser_summary,
            )

            with patch.object(agent.pdf_parser, "parse", return_value=record):
                with patch.object(agent.summarizer, "summarize", return_value={"一句话贡献": "Fallback"}) as summarize:
                    result = agent.ingest_pdf(Path(tmp) / "paper.pdf")

            self.assertEqual(result.summary, parser_summary)
            summarize.assert_not_called()

    def test_reproduction_generates_runnable_scaffold_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent_with_paper(tmp)
            fake_settings = SimpleNamespace(data_dir=Path(tmp) / "data")

            with patch("teleagent.agent.settings", fake_settings):
                result = agent.handle_message("我想复现这篇论文")

            self.assertEqual(result["task"], "reproduction")
            output_dir = Path(result["output_dir"])
            self.assertTrue((output_dir / "main.py").exists())
            self.assertTrue((output_dir / "config.json").exists())
            self.assertTrue((output_dir / "README.md").exists())
            self.assertIn("TODO", (output_dir / "main.py").read_text(encoding="utf-8"))


class AgentChatLoopTest(unittest.TestCase):
    def _make_agent(self, scripted):
        agent = TeleAgent()
        llm = ScriptedLLM(scripted)
        agent.summarizer.llm = llm
        agent.kb.llm = llm
        return agent, llm

    def test_chat_no_tool_call_returns_plain_message(self):
        agent, llm = self._make_agent([
            {"content": "你好，我是 TeleAgent。", "tool_calls": [], "raw": None},
        ])
        result = agent.handle_message("你好", history=[])
        self.assertEqual(result["task"], "chat")
        self.assertEqual(result["message"], "你好，我是 TeleAgent。")
        self.assertEqual(result["tool_traces"], [])
        self.assertEqual(len(llm.calls), 1)

    def test_chat_dispatches_paper_search_tool(self):
        paper = PaperMetadata(
            paper_id="ieee-1",
            title="Beamforming",
            source="ieee",
            url="https://ieeexplore.ieee.org/document/1",
            published="2026-04-01",
            publication_title="IEEE TWC",
            one_sentence_zh="一句话总结",
        )
        agent, llm = self._make_agent([
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "name": "search_recent_ieee_papers",
                        "arguments_json": '{"days": 30, "limit": 5}',
                    }
                ],
                "raw": None,
            },
            {"content": "已经搜到 1 篇论文。", "tool_calls": [], "raw": None},
        ])
        with patch.object(agent, "search_recent_ieee_papers", return_value=[paper]) as search:
            result = agent.handle_message("搜一下最近 IEEE 通信论文", history=[])
        search.assert_called_once_with(topic="", days=30, limit=5)
        self.assertEqual(result["task"], "paper_search")
        self.assertEqual(result["items"], [paper])
        self.assertEqual(result["message"], "已经搜到 1 篇论文。")
        self.assertEqual(len(result["tool_traces"]), 1)
        self.assertEqual(result["tool_traces"][0]["name"], "search_recent_ieee_papers")

    def test_chat_handles_tool_exception_gracefully(self):
        agent, _ = self._make_agent([
            {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "search_recent_ieee_papers", "arguments_json": "{}"}
                ],
                "raw": None,
            },
            {"content": "调用失败，请稍后重试。", "tool_calls": [], "raw": None},
        ])
        with patch.object(agent, "search_recent_ieee_papers", side_effect=RuntimeError("api boom")):
            result = agent.handle_message("搜索论文", history=[])
        self.assertEqual(result["task"], "chat")
        self.assertEqual(result["message"], "调用失败，请稍后重试。")
        self.assertEqual(len(result["tool_traces"]), 1)
        self.assertEqual(result["tool_traces"][0]["task"], "error")
        self.assertIn("api boom", result["tool_traces"][0]["observation"])

    def test_chat_caps_iterations(self):
        looping = {
            "content": "",
            "tool_calls": [
                {"id": "c", "name": "search_recent_ieee_papers", "arguments_json": '{"days": 30}'}
            ],
            "raw": None,
        }
        forced_text = {"content": "已达到上限", "tool_calls": [], "raw": None}
        agent, llm = self._make_agent([looping, looping, looping, looping, forced_text])
        with patch.object(agent, "search_recent_ieee_papers", return_value=[]):
            result = agent.chat([], "无限循环", max_iterations=4)
        self.assertEqual(result["message"], "已达到上限")
        self.assertEqual(len(result["tool_traces"]), 4)
        self.assertEqual(llm.calls[-1]["tool_choice"], "none")

    def test_chat_falls_back_to_rule_based_on_llm_exception(self):
        class BoomLLM:
            @property
            def available(self):
                return True
            def chat(self, *_args, **_kwargs):
                raise RuntimeError("network down")
            def complete(self, *_args, **_kwargs):
                raise RuntimeError("network down")

        agent = TeleAgent()
        agent.summarizer.llm = BoomLLM()
        agent.kb.llm = BoomLLM()
        item = NewsItem(
            news_id="n1",
            title="6G",
            source="Reuters Media & Telecom",
            published="2026-05-01",
            url="https://example.test",
            summary="占位",
        )
        with patch.object(agent, "search_recent_valuable_news", return_value=[item]):
            with patch.object(agent, "summarize_recent_news", return_value="占位摘要"):
                result = agent.handle_message("搜索最近通信新闻", history=[])
        self.assertEqual(result["task"], "news")
        self.assertEqual(result["items"], [item])

    def test_chat_history_truncated_and_passed_in(self):
        agent, llm = self._make_agent([
            {"content": "好的。", "tool_calls": [], "raw": None},
        ])
        history = [{"role": "user", "content": f"问题{i}"} for i in range(20)]
        agent.handle_message("继续", history=history)
        sent = llm.calls[0]["messages"]
        non_system = [m for m in sent if m["role"] != "system"]
        self.assertEqual(non_system[-1], {"role": "user", "content": "继续"})
        # max 12 history + 1 current user = 13
        self.assertLessEqual(len(non_system), 13)


class AgentChatStreamTest(unittest.TestCase):
    def _make_agent(self, stream_responses, responses=None):
        agent = TeleAgent()
        llm = ScriptedLLM(responses or [], stream_responses=stream_responses)
        agent.summarizer.llm = llm
        agent.kb.llm = llm
        return agent, llm

    def test_streams_deltas_and_final_for_plain_chat(self):
        agent, llm = self._make_agent(stream_responses=[[
            {"type": "delta", "text": "你好"},
            {"type": "delta", "text": "，"},
            {"type": "delta", "text": "我是 TeleAgent。"},
            {"type": "done", "content": "你好，我是 TeleAgent。", "tool_calls": []},
        ]])
        events = list(agent.chat_stream([], "你好"))
        deltas = [event["text"] for event in events if event["type"] == "delta"]
        finals = [event for event in events if event["type"] == "final"]
        self.assertEqual("".join(deltas), "你好，我是 TeleAgent。")
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0]["result"]["task"], "chat")
        self.assertEqual(finals[0]["result"]["message"], "你好，我是 TeleAgent。")
        self.assertEqual(len(llm.stream_calls), 1)

    def test_dispatches_tool_then_streams_final(self):
        paper = PaperMetadata(
            paper_id="ieee-1",
            title="Beamforming",
            source="ieee",
            url="https://ieeexplore.ieee.org/document/1",
            published="2026-04-01",
        )
        agent, llm = self._make_agent(stream_responses=[
            [
                {
                    "type": "done",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "name": "search_recent_ieee_papers",
                            "arguments_json": '{"days": 30, "limit": 5}',
                        }
                    ],
                },
            ],
            [
                {"type": "delta", "text": "搜到 1 篇论文。"},
                {"type": "done", "content": "搜到 1 篇论文。", "tool_calls": []},
            ],
        ])
        with patch.object(agent, "search_recent_ieee_papers", return_value=[paper]) as search:
            events = list(agent.chat_stream([], "找最近 IEEE 通信论文"))
        search.assert_called_once_with(topic="", days=30, limit=5)
        tool_dones = [event for event in events if event["type"] == "tool_done"]
        finals = [event for event in events if event["type"] == "final"]
        self.assertEqual(len(tool_dones), 1)
        self.assertEqual(tool_dones[0]["trace"]["name"], "search_recent_ieee_papers")
        self.assertEqual(finals[0]["result"]["task"], "paper_search")
        self.assertEqual(finals[0]["result"]["message"], "搜到 1 篇论文。")
        self.assertEqual(len(finals[0]["result"]["tool_traces"]), 1)

    def test_yields_error_event_on_llm_exception(self):
        class BoomLLM:
            @property
            def available(self):
                return True
            def chat_stream(self, *_args, **_kwargs):
                raise RuntimeError("network down")
                yield  # pragma: no cover

        agent = TeleAgent()
        agent.summarizer.llm = BoomLLM()
        events = list(agent.chat_stream([], "你好"))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "error")


if __name__ == "__main__":
    unittest.main()
