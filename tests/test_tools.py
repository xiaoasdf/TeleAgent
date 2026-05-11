import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from teleagent import tools
from teleagent.tools import TOOL_REGISTRY, TOOL_SCHEMAS, ToolResult, dispatch


def _stub_agent() -> SimpleNamespace:
    return SimpleNamespace(
        search_recent_ieee_papers=MagicMock(return_value=[]),
        search_recent_papers=MagicMock(return_value=[]),
        search_recent_valuable_news=MagicMock(return_value=[]),
        summarize_recent_news=MagicMock(return_value="周报"),
        analyze_paper=MagicMock(return_value={"title": "T", "analysis": {}}),
        generate_reproduction=MagicMock(return_value={"output_dir": "/tmp/r", "files": []}),
        ask=MagicMock(return_value={"answer": "命中知识库", "citations": []}),
        ieee=SimpleNamespace(last_error=""),
        news=SimpleNamespace(last_skip_reasons=[]),
        current_paper_id="p1",
        _resolve_paper_id=lambda paper_id: paper_id or "p1",
    )


class ToolSchemaTest(unittest.TestCase):
    def test_schemas_well_formed(self):
        names = set()
        for schema in TOOL_SCHEMAS:
            self.assertEqual(schema["type"], "function")
            function = schema["function"]
            self.assertIn("name", function)
            self.assertIn("description", function)
            params = function["parameters"]
            self.assertEqual(params["type"], "object")
            self.assertIn("properties", params)
            names.add(function["name"])
        self.assertEqual(names, set(TOOL_REGISTRY.keys()))


class ToolDispatchTest(unittest.TestCase):
    def test_dispatch_unknown_tool(self):
        result = dispatch(_stub_agent(), "nope", "{}")
        self.assertEqual(result.task, "error")
        self.assertIn("未知工具", result.observation)

    def test_dispatch_handles_malformed_json_args(self):
        agent = _stub_agent()
        result = dispatch(agent, "search_recent_ieee_papers", "not json")
        self.assertEqual(result.task, "paper_search")
        agent.search_recent_ieee_papers.assert_called_once_with(topic="", days=30, limit=10)

    def test_dispatch_search_ieee_passes_args(self):
        agent = _stub_agent()
        result = dispatch(
            agent,
            "search_recent_ieee_papers",
            '{"topic":"RIS","days":7,"limit":3}',
        )
        agent.search_recent_ieee_papers.assert_called_once_with(topic="RIS", days=7, limit=3)
        self.assertEqual(result.payload["source"], "ieee")

    def test_dispatch_news_uses_summary_observation(self):
        agent = _stub_agent()
        result = dispatch(agent, "search_recent_communication_news", '{"days":3,"limit":2}')
        agent.search_recent_valuable_news.assert_called_once_with(days=3, limit=2, end_date=None)
        agent.summarize_recent_news.assert_called_once()
        self.assertEqual(result.observation, "周报")
        self.assertEqual(result.task, "news")

    def test_dispatch_ask_kb_requires_question(self):
        agent = _stub_agent()
        result = dispatch(agent, "ask_knowledge_base", "{}")
        self.assertEqual(result.task, "error")
        agent.ask.assert_not_called()

    def test_dispatch_ask_kb_uses_current_paper(self):
        agent = _stub_agent()
        result = dispatch(agent, "ask_knowledge_base", '{"question":"信道模型?"}')
        agent.ask.assert_called_once_with("信道模型?", limit=5, paper_id="p1")
        self.assertEqual(result.task, "qa")

    def test_dispatch_generate_reproduction_resolves_paper(self):
        agent = _stub_agent()
        result = dispatch(agent, "generate_reproduction", "{}")
        agent.generate_reproduction.assert_called_once_with("p1")
        self.assertEqual(result.task, "reproduction")
        self.assertIn("已生成复现脚手架", result.observation)

    def test_dispatch_captures_internal_exception(self):
        agent = _stub_agent()
        agent.search_recent_ieee_papers.side_effect = RuntimeError("boom")
        result = dispatch(agent, "search_recent_ieee_papers", "{}")
        self.assertEqual(result.task, "error")
        self.assertIn("boom", result.observation)


if __name__ == "__main__":
    unittest.main()
