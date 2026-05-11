import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from teleagent.tools import dispatch


def _stub_agent():
    return SimpleNamespace()


class WebSearchTest(unittest.TestCase):
    def test_missing_key_returns_error(self):
        with patch.dict(os.environ, {"TAVILY_API_KEY": ""}, clear=False):
            result = dispatch(_stub_agent(), "web_search", '{"query":"6G news"}')
        self.assertEqual(result.task, "error")
        self.assertIn("TAVILY_API_KEY", result.observation)

    def test_missing_query_returns_error(self):
        with patch.dict(os.environ, {"TAVILY_API_KEY": "tv-test"}, clear=False):
            result = dispatch(_stub_agent(), "web_search", "{}")
        self.assertEqual(result.task, "error")

    def test_success_formats_results(self):
        fake_response = MagicMock()
        fake_response.status_code = 200
        fake_response.raise_for_status = MagicMock()
        fake_response.json.return_value = {
            "results": [
                {"title": "RIS Github Repo", "url": "https://github.com/example/ris", "content": "RIS code"},
                {"title": "RIS Blog Post", "url": "https://blog.example/ris", "content": "RIS blog body"},
            ]
        }
        with patch.dict(os.environ, {"TAVILY_API_KEY": "tv-test"}, clear=False):
            with patch("requests.post", return_value=fake_response) as post:
                result = dispatch(
                    _stub_agent(),
                    "web_search",
                    '{"query":"RIS open source", "max_results": 2}',
                )
        self.assertEqual(result.task, "web_search")
        self.assertIn("RIS Github Repo", result.observation)
        self.assertIn("https://github.com/example/ris", result.observation)
        post.assert_called_once()
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["query"], "RIS open source")
        self.assertEqual(body["max_results"], 2)
        self.assertEqual(len(result.payload["items"]), 2)


class FetchUrlTest(unittest.TestCase):
    def test_missing_url_returns_error(self):
        result = dispatch(_stub_agent(), "fetch_url", "{}")
        self.assertEqual(result.task, "error")

    def test_extracts_main_text_and_strips_scripts(self):
        html = (
            "<html><head><title>Hello Page</title></head>"
            "<body><nav>nav stuff</nav>"
            "<main><p>Main content paragraph.</p></main>"
            "<script>alert(1)</script></body></html>"
        )
        fake_response = MagicMock()
        fake_response.text = html
        fake_response.raise_for_status = MagicMock()
        with patch("requests.get", return_value=fake_response):
            result = dispatch(_stub_agent(), "fetch_url", '{"url":"https://example.com/x"}')
        self.assertEqual(result.task, "fetch_url")
        self.assertIn("Hello Page", result.observation)
        self.assertIn("Main content paragraph", result.observation)
        self.assertNotIn("alert(1)", result.observation)
        self.assertFalse(result.payload["truncated"])

    def test_request_failure_returns_error(self):
        with patch("requests.get", side_effect=RuntimeError("DNS fail")):
            result = dispatch(_stub_agent(), "fetch_url", '{"url":"https://bad.example"}')
        self.assertEqual(result.task, "error")
        self.assertIn("DNS fail", result.observation)


if __name__ == "__main__":
    unittest.main()
