import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from teleagent.ingestion.pdf_parser import PADDLEOCR_MD_PARSER, PADDLEOCR_PROVIDER, PDFParser
from teleagent.models import PaperMetadata, PaperRecord


PADDLE_JSONL = "\n".join(
    [
        json.dumps(
            {
                "result": {
                    "layoutParsingResults": [
                        {
                            "markdown": {
                                "text": (
                                    "# Qwen Beamforming Paper\n\n"
                                    "## Abstract\n"
                                    "This paper proposes a beamforming method for 6G communication.\n\n"
                                    "| Metric | Value |\n| --- | --- |\n| SNR | 10 dB |"
                                )
                            }
                        }
                    ]
                }
            }
        ),
        json.dumps(
            {
                "result": {
                    "layoutParsingResults": [
                        {"markdown": {"text": "## Results\nSimulation results improve throughput."}}
                    ]
                }
            }
        ),
    ]
)


QWEN_SUMMARY = {
    "一句话贡献": "提出面向 6G 通信的波束赋形方法。",
    "研究问题": "提升通信系统吞吐量。",
    "方法概述": "基于 Markdown 论文内容总结方法。",
    "通信系统模型": "原文证据不足",
    "信道假设": "原文证据不足",
    "关键公式": "原文证据不足",
    "实验设置": "仿真实验。",
    "主要结果": "吞吐量提升。",
    "图表解读": "表格包含 SNR 设置。",
    "局限性": "原文证据不足",
    "复现要点": "核对 SNR 和 baseline。",
    "研究方向标签": "6G; beamforming",
}


class PDFParserPaddleMarkdownTest(unittest.TestCase):
    def _parser(self, tmp: str, ocr_url: str = "https://ocr.test/api/v2/ocr/jobs") -> PDFParser:
        root = Path(tmp)
        return PDFParser(
            raw_pdf_dir=root / "raw",
            extracted_dir=root / "extracted",
            qwen_api_key="qwen-key",
            parse_mode="paddleocr_md_qwen_with_fallback",
            paddleocr_api_url=ocr_url,
            paddleocr_api_token="token",
            paddleocr_api_timeout=3,
            paddleocr_poll_interval=0,
            paddleocr_max_wait=5,
            qwen_markdown_max_chars=2000,
        )

    @staticmethod
    def _dummy_pdf(tmp: str) -> Path:
        path = Path(tmp) / "paper.pdf"
        path.write_bytes(b"%PDF-1.4 fake")
        return path

    def test_full_pdf_paddleocr_markdown_then_qwen_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser = self._parser(tmp)
            pdf_path = self._dummy_pdf(tmp)
            captured = {}

            def fake_post(url, headers, data, files, timeout):
                captured["post_url"] = url
                captured["headers"] = headers
                captured["data"] = data
                captured["timeout"] = timeout
                captured["filename"] = files["file"][0]
                captured["content"] = files["file"][1].read()
                return FakeResponse({"data": {"jobId": "job-1"}})

            def fake_get(url, headers=None, timeout=None):
                captured.setdefault("get_urls", []).append(url)
                if url.endswith("/job-1"):
                    return FakeResponse({"data": {"state": "done", "resultUrl": {"jsonUrl": "https://ocr.test/result.jsonl"}}})
                return FakeTextResponse(PADDLE_JSONL)

            with patch("requests.post", side_effect=fake_post):
                with patch("requests.get", side_effect=fake_get):
                    with patch.object(parser, "_qwen_unavailable_reason", return_value=""):
                        with patch.object(
                            parser,
                            "_call_qwen_markdown_summary",
                            return_value=json.dumps(QWEN_SUMMARY, ensure_ascii=False),
                        ) as qwen:
                            record = parser.parse(pdf_path)

            self.assertEqual(captured["post_url"], "https://ocr.test/api/v2/ocr/jobs")
            self.assertEqual(captured["content"], b"%PDF-1.4 fake")
            self.assertTrue(captured["filename"].endswith(".pdf"))
            self.assertEqual(captured["data"]["model"], "PaddleOCR-VL-1.5")
            self.assertIn("bearer token", captured["headers"]["Authorization"])
            self.assertIn("https://ocr.test/api/v2/ocr/jobs/job-1", captured["get_urls"])
            self.assertIn("https://ocr.test/result.jsonl", captured["get_urls"])

            self.assertEqual(record.metadata.title, "Qwen Beamforming Paper")
            self.assertIn("beamforming method", record.metadata.abstract)
            self.assertEqual(record.summary["一句话贡献"], "提出面向 6G 通信的波束赋形方法。")
            self.assertTrue(record.chunks)
            self.assertTrue(all(chunk.metadata["parser"] == PADDLEOCR_MD_PARSER for chunk in record.chunks))
            self.assertEqual(record.chunks[0].metadata["ocr_provider"], PADDLEOCR_PROVIDER)
            markdown_path = Path(record.chunks[0].metadata["markdown_path"])
            self.assertTrue(markdown_path.exists())
            self.assertEqual(markdown_path.name, "paper.md")
            self.assertIn("Qwen Beamforming Paper", markdown_path.read_text(encoding="utf-8"))
            self.assertTrue(record.tables)
            self.assertIn("Qwen Beamforming Paper", qwen.call_args.args[0])

    def test_missing_paddleocr_url_uses_local_parser_with_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser = self._parser(tmp, ocr_url="")
            pdf_path = self._dummy_pdf(tmp)
            sentinel = PaperRecord(metadata=PaperMetadata(paper_id="p1", title="Local"))

            with patch.object(parser, "_parse_locally", return_value=sentinel) as local:
                result = parser.parse(pdf_path)

            self.assertIs(result, sentinel)
            self.assertEqual(local.call_args.kwargs["fallback_reason"], "paddleocr_http_url_missing")
            self.assertFalse(local.call_args.kwargs["enhance_with_ocr"])

    def test_paddleocr_http_status_falls_back_to_local_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser = self._parser(tmp)
            pdf_path = self._dummy_pdf(tmp)
            sentinel = PaperRecord(metadata=PaperMetadata(paper_id="p1", title="Local"))

            with patch("requests.post", return_value=FakeResponse({"error": "bad"}, status_code=500)):
                with patch.object(parser, "_parse_locally", return_value=sentinel) as local:
                    result = parser.parse(pdf_path)

            self.assertIs(result, sentinel)
            self.assertEqual(local.call_args.kwargs["fallback_reason"], "paddleocr_md_failed:PaddleOcrStatusError")

    def test_bad_paddleocr_jsonl_falls_back_to_local_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser = self._parser(tmp)
            pdf_path = self._dummy_pdf(tmp)
            sentinel = PaperRecord(metadata=PaperMetadata(paper_id="p1", title="Local"))

            with patch("requests.post", return_value=FakeResponse({"data": {"jobId": "job-1"}})):
                with patch(
                    "requests.get",
                    side_effect=[
                        FakeResponse({"data": {"state": "done", "resultUrl": {"jsonUrl": "https://ocr.test/result.jsonl"}}}),
                        FakeTextResponse("not json"),
                    ],
                ):
                    with patch.object(parser, "_parse_locally", return_value=sentinel) as local:
                        result = parser.parse(pdf_path)

            self.assertIs(result, sentinel)
            self.assertEqual(local.call_args.kwargs["fallback_reason"], "paddleocr_md_failed:JSONDecodeError")

    def test_qwen_summary_failure_keeps_markdown_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser = self._parser(tmp)
            pdf_path = self._dummy_pdf(tmp)

            with patch("requests.post", return_value=FakeResponse({"data": {"jobId": "job-1"}})):
                with patch(
                    "requests.get",
                    side_effect=[
                        FakeResponse({"data": {"state": "done", "resultUrl": {"jsonUrl": "https://ocr.test/result.jsonl"}}}),
                        FakeTextResponse(PADDLE_JSONL),
                    ],
                ):
                    with patch.object(parser, "_qwen_unavailable_reason", return_value=""):
                        with patch.object(parser, "_call_qwen_markdown_summary", side_effect=RuntimeError("boom")):
                            record = parser.parse(pdf_path)

            self.assertEqual(record.summary, {})
            self.assertTrue(record.chunks)
            self.assertEqual(record.chunks[0].metadata["parser"], PADDLEOCR_MD_PARSER)

    def test_long_markdown_uses_partial_then_final_qwen_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser = self._parser(tmp)
            parser.qwen_markdown_max_chars = 11

            with patch.object(parser, "_qwen_unavailable_reason", return_value=""):
                with patch.object(
                    parser,
                    "_call_qwen_markdown_summary",
                    side_effect=[
                        json.dumps({"part": "one"}),
                        json.dumps({"part": "two"}),
                        json.dumps(QWEN_SUMMARY, ensure_ascii=False),
                    ],
                ) as qwen:
                    summary = parser._summarize_markdown_with_qwen("alpha beta\n\ngamma delta", "Title", "Abstract")

            self.assertEqual(summary["一句话贡献"], "提出面向 6G 通信的波束赋形方法。")
            self.assertEqual(qwen.call_count, 3)


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = json.dumps(payload).encode("utf-8")
        self.text = self.payload.decode("utf-8")
        self.status_code = status_code

    def json(self):
        return json.loads(self.text)


class FakeTextResponse(FakeResponse):
    def __init__(self, text, status_code=200):
        self.text = text
        self.payload = text.encode("utf-8")
        self.status_code = status_code


if __name__ == "__main__":
    unittest.main()
