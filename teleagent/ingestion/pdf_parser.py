from __future__ import annotations

import base64
import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from ..config import settings
from ..models import DocumentChunk, FigureItem, PaperMetadata, PaperRecord, TableItem
from ..text_utils import chunk_text, clean_text, detect_section, stable_id


HYBRID_PARSER = "hybrid-qwen"
PADDLEOCR_MD_PARSER = "paddleocr-md-qwen"
LOCAL_PARSER = "local"
PADDLEOCR_PROVIDER = "paddleocr-vl-job"


class PaddleOcrStatusError(RuntimeError):
    def __init__(self, status_code: int, text: str = "") -> None:
        super().__init__(f"HTTP status {status_code}: {text[:200]}")
        self.status_code = status_code


class PaddleOcrJobFailed(RuntimeError):
    pass


class PaddleOcrJobTimeout(TimeoutError):
    pass


@dataclass
class OcrPage:
    text: str = ""
    provider: str = PADDLEOCR_PROVIDER
    fallback_reason: str = ""


class PDFParser:
    def __init__(
        self,
        raw_pdf_dir: Path | None = None,
        extracted_dir: Path | None = None,
        qwen_api_key: str | None = None,
        qwen_model: str | None = None,
        qwen_base_url: str | None = None,
        parse_mode: str | None = None,
        qwen_dpi: int = 200,
        paddleocr_enabled: bool | None = None,
        paddleocr_lang: str | None = None,
        paddleocr_api_url: str | None = None,
        paddleocr_api_token: str | None = None,
        paddleocr_api_timeout: int | None = None,
        paddleocr_model: str | None = None,
        paddleocr_poll_interval: float | None = None,
        paddleocr_max_wait: int | None = None,
        qwen_markdown_max_chars: int | None = None,
    ) -> None:
        settings.ensure_dirs()
        self.raw_pdf_dir = raw_pdf_dir or settings.raw_pdf_dir
        self.extracted_dir = extracted_dir or settings.extracted_dir
        self.qwen_api_key = qwen_api_key if qwen_api_key is not None else os.environ.get("DASHSCOPE_API_KEY", "")
        self.qwen_model = qwen_model or settings.qwen_model
        self.qwen_base_url = qwen_base_url or settings.qwen_base_url
        self.parse_mode = (parse_mode or settings.pdf_parse_mode).lower()
        self.qwen_dpi = qwen_dpi
        self.paddleocr_enabled = settings.paddleocr_enabled if paddleocr_enabled is None else paddleocr_enabled
        self.paddleocr_lang = paddleocr_lang or settings.paddleocr_lang
        self.paddleocr_api_url = paddleocr_api_url if paddleocr_api_url is not None else settings.paddleocr_api_url
        self.paddleocr_api_token = (
            paddleocr_api_token if paddleocr_api_token is not None else settings.paddleocr_api_token
        )
        self.paddleocr_api_timeout = paddleocr_api_timeout or settings.paddleocr_api_timeout
        self.paddleocr_model = paddleocr_model or settings.paddleocr_model
        self.paddleocr_poll_interval = (
            settings.paddleocr_poll_interval if paddleocr_poll_interval is None else paddleocr_poll_interval
        )
        self.paddleocr_max_wait = paddleocr_max_wait or settings.paddleocr_max_wait
        self.qwen_markdown_max_chars = qwen_markdown_max_chars or settings.qwen_markdown_max_chars

    def parse(self, pdf_path: str | Path) -> PaperRecord:
        source_path = Path(pdf_path)
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        paper_id = stable_id(source_path.stem, str(source_path.stat().st_size))
        stored_pdf = self.raw_pdf_dir / f"{paper_id}{source_path.suffix.lower()}"
        stored_pdf.parent.mkdir(parents=True, exist_ok=True)
        if source_path.resolve() != stored_pdf.resolve():
            shutil.copy2(source_path, stored_pdf)

        fallback_reason = self._paddleocr_markdown_unavailable_reason()
        if not fallback_reason:
            try:
                return self._parse_with_paddleocr_markdown_qwen(stored_pdf, source_path.stem, paper_id)
            except Exception as exc:
                fallback_reason = f"paddleocr_md_failed:{exc.__class__.__name__}"

        if fallback_reason == "parse_mode_local":
            fallback_reason = ""
        return self._parse_locally(
            stored_pdf,
            source_path.stem,
            paper_id,
            fallback_reason=fallback_reason,
            enhance_with_ocr=False,
        )

    def _parse_with_paddleocr_markdown_qwen(self, stored_pdf: Path, source_stem: str, paper_id: str) -> PaperRecord:
        document = self._extract_paddleocr_markdown_document(stored_pdf, paper_id)
        pages = document["pages"]
        full_text = clean_text("\n\n".join(str(page["text"]) for page in pages))
        if not full_text:
            raise RuntimeError("PaddleOCR returned no markdown text")

        metadata = PaperMetadata(
            paper_id=paper_id,
            title=self._guess_title(full_text, source_stem),
            source="local_pdf",
            url=str(stored_pdf),
            pdf_url=str(stored_pdf),
            abstract=self._guess_abstract(full_text),
            tags=[],
        )
        chunks = self._build_chunks(paper_id, pages, parser=PADDLEOCR_MD_PARSER)
        figures = self._extract_figures(stored_pdf, paper_id, pages)
        tables = self._extract_markdown_tables(pages, paper_id)
        record = PaperRecord(metadata=metadata, chunks=chunks, figures=figures, tables=tables)
        try:
            record.summary = self._summarize_markdown_with_qwen(
                markdown=full_text,
                title=metadata.title,
                abstract=metadata.abstract,
            )
        except Exception:
            record.summary = {}
        return record

    def _parse_locally(
        self,
        stored_pdf: Path,
        source_stem: str,
        paper_id: str,
        fallback_reason: str = "",
        enhance_with_ocr: bool = False,
    ) -> PaperRecord:
        pages = self._extract_pages(stored_pdf)
        if enhance_with_ocr and self.paddleocr_enabled:
            try:
                rendered_pages = self._render_pdf_pages(stored_pdf, paper_id)
                ocr_pages = self._ocr_rendered_pages(rendered_pages)
                pages = self._merge_local_pages_with_ocr(pages, rendered_pages, ocr_pages)
            except Exception as exc:
                pages = [
                    {
                        **page,
                        "parser": LOCAL_PARSER,
                        "ocr_provider": PADDLEOCR_PROVIDER,
                        "ocr_fallback_reason": f"ocr_enhancement_failed:{exc.__class__.__name__}",
                    }
                    for page in pages
                ]

        full_text = clean_text("\n\n".join(str(page["text"]) for page in pages))
        metadata = PaperMetadata(
            paper_id=paper_id,
            title=self._guess_title(full_text, source_stem),
            source="local_pdf",
            url=str(stored_pdf),
            pdf_url=str(stored_pdf),
            abstract=self._guess_abstract(full_text),
            tags=[],
        )
        chunks = self._build_chunks(paper_id, pages, parser=LOCAL_PARSER, fallback_reason=fallback_reason)
        figures = self._extract_figures(stored_pdf, paper_id, pages)
        tables = self._extract_tables(stored_pdf, paper_id)
        return PaperRecord(metadata=metadata, chunks=chunks, figures=figures, tables=tables)

    def _paddleocr_markdown_unavailable_reason(self) -> str:
        if self.parse_mode == "local":
            return "parse_mode_local"
        if not self.paddleocr_enabled:
            return "paddleocr_disabled"
        if not self.paddleocr_api_url:
            return "paddleocr_http_url_missing"
        if not self.paddleocr_api_token:
            return "paddleocr_http_token_missing"
        return ""

    def _extract_paddleocr_markdown_document(self, pdf_path: Path, paper_id: str) -> dict[str, Any]:
        output_dir = self.extracted_dir / paper_id / "paddleocr"
        output_dir.mkdir(parents=True, exist_ok=True)
        jsonl_text = self._call_paddleocr_document_job(pdf_path)
        jsonl_path = output_dir / "result.jsonl"
        jsonl_path.write_text(jsonl_text, encoding="utf-8")
        pages = self._extract_paddleocr_markdown_pages(jsonl_text, output_dir)
        if not pages:
            raise RuntimeError("PaddleOCR returned no markdown pages")
        combined = clean_text("\n\n".join(str(page["text"]) for page in pages))
        markdown_path = output_dir / "paper.md"
        markdown_path.write_text(combined, encoding="utf-8")
        for page in pages:
            page["parser"] = PADDLEOCR_MD_PARSER
            page["ocr_provider"] = PADDLEOCR_PROVIDER
            page["markdown_path"] = str(markdown_path)
            page["paddleocr_jsonl_path"] = str(jsonl_path)
        return {"pages": pages, "markdown_path": markdown_path, "jsonl_path": jsonl_path}

    def _call_paddleocr_document_job(self, pdf_path: Path) -> str:
        headers = self._paddleocr_headers()
        data = {
            "model": self.paddleocr_model,
            "optionalPayload": json.dumps(
                {
                    "useDocOrientationClassify": False,
                    "useDocUnwarping": False,
                    "useChartRecognition": False,
                }
            ),
        }
        with pdf_path.open("rb") as handle:
            job_response = requests.post(
                self.paddleocr_api_url,
                headers=headers,
                data=data,
                files={"file": (pdf_path.name, handle, "application/pdf")},
                timeout=self.paddleocr_api_timeout,
            )
        self._raise_for_paddleocr_status(job_response)
        job_id = job_response.json()["data"]["jobId"]
        jsonl_url = self._poll_paddleocr_job(str(job_id), headers)
        jsonl_response = requests.get(jsonl_url, timeout=self.paddleocr_api_timeout)
        self._raise_for_paddleocr_status(jsonl_response)
        return str(jsonl_response.text)

    @staticmethod
    def _extract_paddleocr_markdown_pages(jsonl_text: str, output_dir: Path) -> list[dict[str, object]]:
        pages: list[dict[str, object]] = []
        page_number = 0
        for line in jsonl_text.splitlines():
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            result = payload.get("result", {})
            for item in result.get("layoutParsingResults", []) or []:
                markdown = item.get("markdown", {}) if isinstance(item, dict) else {}
                markdown_text = markdown.get("text") if isinstance(markdown, dict) else ""
                if not markdown_text:
                    continue
                page_number += 1
                page_path = output_dir / f"page_{page_number:04d}.md"
                page_text = clean_text(str(markdown_text))
                page_path.write_text(page_text, encoding="utf-8")
                pages.append(
                    {
                        "page": page_number,
                        "text": page_text,
                        "page_markdown_path": str(page_path),
                    }
                )
        return pages

    def _summarize_markdown_with_qwen(self, markdown: str, title: str = "", abstract: str = "") -> dict[str, str]:
        if not markdown.strip() or self._qwen_unavailable_reason():
            return {}
        parts = _split_text(markdown, max(self.qwen_markdown_max_chars, 1))
        if len(parts) == 1:
            response = self._call_qwen_markdown_summary(parts[0], title=title, abstract=abstract)
            parsed = self._parse_qwen_page_result(response)
            return {key: str(value) for key, value in parsed.items()} if parsed else {}

        partials: list[dict[str, str]] = []
        for index, part in enumerate(parts, start=1):
            response = self._call_qwen_markdown_summary(
                part,
                title=title,
                abstract=abstract,
                part_label=f"part {index}/{len(parts)}",
            )
            parsed = self._parse_qwen_page_result(response)
            if parsed:
                partials.append({key: str(value) for key, value in parsed.items()})
        if not partials:
            return {}
        aggregate_input = json.dumps(partials, ensure_ascii=False, indent=2)
        response = self._call_qwen_markdown_summary(
            aggregate_input,
            title=title,
            abstract=abstract,
            part_label="final aggregate",
        )
        parsed = self._parse_qwen_page_result(response)
        return {key: str(value) for key, value in parsed.items()} if parsed else {}

    def _call_qwen_markdown_summary(
        self,
        markdown: str,
        title: str = "",
        abstract: str = "",
        part_label: str = "",
    ) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.qwen_api_key, base_url=self.qwen_base_url)
        completion = client.chat.completions.create(
            model=self.qwen_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是通信领域科研助手。请严格基于论文 Markdown 内容总结，不要编造。"
                        "只输出一个 JSON 对象。"
                    ),
                },
                {
                    "role": "user",
                    "content": self._qwen_markdown_summary_prompt(markdown, title, abstract, part_label),
                },
            ],
            temperature=0,
            extra_body={"enable_thinking": False},
            timeout=settings.request_timeout,
        )
        return self._message_content_to_text(completion.choices[0].message.content)

    @staticmethod
    def _qwen_markdown_summary_prompt(markdown: str, title: str, abstract: str, part_label: str = "") -> str:
        scope = f"当前输入范围：{part_label}\n" if part_label else ""
        return (
            f"{scope}"
            "请用中文输出 JSON，对象字段必须包含："
            "一句话贡献、研究问题、方法概述、通信系统模型、信道假设、关键公式、实验设置、"
            "主要结果、图表解读、局限性、复现要点、研究方向标签。"
            "如果原文证据不足，请明确写“原文证据不足”。\n\n"
            f"论文标题：{title}\n"
            f"摘要：{abstract}\n\n"
            f"论文 Markdown：\n{markdown}"
        )

    def _parse_with_qwen(self, stored_pdf: Path, source_stem: str, paper_id: str) -> PaperRecord:
        local_pages = self._extract_pages(stored_pdf)
        pdfplumber_tables = self._extract_tables(stored_pdf, paper_id)
        rendered_pages = self._render_pdf_pages(stored_pdf, paper_id)
        ocr_pages = self._ocr_rendered_pages(rendered_pages)
        pages = self._extract_qwen_pages(rendered_pages, local_pages, ocr_pages, _tables_by_page(pdfplumber_tables))
        has_qwen_page = any(page.get("parser") == HYBRID_PARSER for page in pages)
        if not has_qwen_page:
            raise RuntimeError("Qwen hybrid parsing returned no usable page analysis")

        full_text = clean_text("\n\n".join(str(page["text"]) for page in pages))
        metadata = PaperMetadata(
            paper_id=paper_id,
            title=self._guess_title(full_text, source_stem),
            source="local_pdf",
            url=str(stored_pdf),
            pdf_url=str(stored_pdf),
            abstract=self._guess_abstract(full_text),
            tags=[],
        )
        chunks = self._build_chunks(paper_id, pages, parser=HYBRID_PARSER)
        figures = self._merge_qwen_figures(self._extract_figures(stored_pdf, paper_id, pages), pages, paper_id)
        tables = self._merge_qwen_tables(pdfplumber_tables, pages, paper_id)
        return PaperRecord(metadata=metadata, chunks=chunks, figures=figures, tables=tables)

    def _qwen_unavailable_reason(self) -> str:
        if self.parse_mode == "local":
            return "parse_mode_local"
        if not self.qwen_api_key:
            return "missing_dashscope_api_key"
        try:
            import openai  # noqa: F401
        except Exception:
            return "openai_unavailable"
        return ""

    def _extract_qwen_pages(
        self,
        rendered_pages: list[Any],
        local_pages: list[dict[str, object]],
        ocr_pages: dict[int, OcrPage],
        tables_by_page: dict[int, list[TableItem]],
    ) -> list[dict[str, object]]:
        local_by_page = {int(page["page"]): str(page.get("text", "")) for page in local_pages}
        pages: list[dict[str, object]] = []
        for rendered in rendered_pages:
            page_number, image_bytes, image_path = self._rendered_page_info(rendered)
            ocr_page = ocr_pages.get(page_number, OcrPage(fallback_reason="ocr_not_run"))
            page_tables = tables_by_page.get(page_number, [])
            context = {
                "local_text": local_by_page.get(page_number, ""),
                "ocr_text": ocr_page.text,
                "tables": [table.markdown for table in page_tables if table.markdown],
            }
            try:
                response = self._call_qwen_page(image_bytes, page_number, context)
                parsed = self._parse_qwen_page_result(response)
                text = self._qwen_result_to_text(parsed) if parsed else self._clean_qwen_markdown(response)
                if not text:
                    raise RuntimeError("empty Qwen response")
                pages.append(
                    {
                        "page": page_number,
                        "text": text,
                        "parser": HYBRID_PARSER,
                        "qwen_model": self.qwen_model,
                        "qwen_result": parsed,
                        "local_text": context["local_text"],
                        "ocr_text": context["ocr_text"],
                        "ocr_provider": ocr_page.provider,
                        "ocr_fallback_reason": ocr_page.fallback_reason,
                        "page_image_path": str(image_path) if image_path else "",
                    }
                )
            except Exception as exc:
                fallback_text = self._fallback_page_text(context["local_text"], context["ocr_text"], page_tables)
                pages.append(
                    {
                        "page": page_number,
                        "text": fallback_text,
                        "parser": LOCAL_PARSER,
                        "fallback_reason": f"qwen_page_failed:{exc.__class__.__name__}",
                        "ocr_provider": ocr_page.provider,
                        "ocr_fallback_reason": ocr_page.fallback_reason,
                        "page_image_path": str(image_path) if image_path else "",
                    }
                )
        return pages

    def _render_pdf_pages(self, pdf_path: Path, paper_id: str | None = None) -> list[dict[str, object]]:
        try:
            import fitz
        except Exception as exc:
            raise RuntimeError("PDF page rendering requires pymupdf") from exc

        page_dir = self.extracted_dir / (paper_id or stable_id(str(pdf_path))) / "pages"
        page_dir.mkdir(parents=True, exist_ok=True)
        scale = self.qwen_dpi / 72.0
        matrix = fitz.Matrix(scale, scale)
        rendered: list[dict[str, object]] = []
        with fitz.open(pdf_path) as doc:
            for index, page in enumerate(doc, start=1):
                image_path = page_dir / f"p{index}.png"
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                image_bytes = pixmap.tobytes("png")
                image_path.write_bytes(image_bytes)
                rendered.append({"page": index, "image_bytes": image_bytes, "image_path": image_path})
        return rendered

    @staticmethod
    def _rendered_page_info(rendered: Any) -> tuple[int, bytes, Path | None]:
        if isinstance(rendered, dict):
            image_path = rendered.get("image_path")
            return (
                int(rendered["page"]),
                bytes(rendered["image_bytes"]),
                Path(image_path) if image_path else None,
            )
        page_number, image_bytes = rendered[:2]
        image_path = rendered[2] if len(rendered) > 2 else None
        return int(page_number), bytes(image_bytes), Path(image_path) if image_path else None

    def _ocr_rendered_pages(self, rendered_pages: list[Any]) -> dict[int, OcrPage]:
        return {
            self._rendered_page_info(rendered)[0]: self._ocr_rendered_page(rendered)
            for rendered in rendered_pages
        }

    def _ocr_rendered_page(self, rendered: Any) -> OcrPage:
        if not self.paddleocr_enabled:
            return OcrPage(fallback_reason="paddleocr_disabled")
        if not self.paddleocr_api_url:
            return OcrPage(fallback_reason="paddleocr_http_url_missing")
        page_number, image_bytes, image_path = self._rendered_page_info(rendered)
        try:
            filename = image_path.name if image_path else f"p{page_number}.png"
            text = self._call_paddleocr_http(image_bytes, filename)
            if not text:
                return OcrPage(fallback_reason="paddleocr_http_no_text")
            return OcrPage(text=text)
        except PaddleOcrStatusError as exc:
            return OcrPage(fallback_reason=f"paddleocr_http_status:{exc.status_code}")
        except PaddleOcrJobFailed as exc:
            return OcrPage(fallback_reason=f"paddleocr_job_failed:{_reason_token(str(exc))}")
        except (PaddleOcrJobTimeout, requests.Timeout, TimeoutError):
            return OcrPage(fallback_reason="paddleocr_http_timeout")
        except requests.RequestException as exc:
            return OcrPage(fallback_reason=f"paddleocr_http_unavailable:{exc.__class__.__name__}")
        except json.JSONDecodeError:
            return OcrPage(fallback_reason="paddleocr_http_bad_json")
        except KeyError as exc:
            return OcrPage(fallback_reason=f"paddleocr_http_missing_field:{_reason_token(str(exc))}")
        except Exception as exc:
            return OcrPage(fallback_reason=f"paddleocr_http_failed:{exc.__class__.__name__}")

    def _call_paddleocr_http(self, file_bytes: bytes, filename: str) -> str:
        headers = self._paddleocr_headers()
        data = {
            "model": self.paddleocr_model,
            "optionalPayload": json.dumps(
                {
                    "useDocOrientationClassify": False,
                    "useDocUnwarping": False,
                    "useChartRecognition": False,
                }
            ),
        }
        job_response = requests.post(
            self.paddleocr_api_url,
            headers=headers,
            data=data,
            files={"file": (filename, file_bytes)},
            timeout=self.paddleocr_api_timeout,
        )
        self._raise_for_paddleocr_status(job_response)
        job_id = job_response.json()["data"]["jobId"]
        jsonl_url = self._poll_paddleocr_job(str(job_id), headers)
        jsonl_response = requests.get(jsonl_url, timeout=self.paddleocr_api_timeout)
        self._raise_for_paddleocr_status(jsonl_response)
        return self._extract_paddleocr_jsonl_text(jsonl_response.text)

    def _paddleocr_headers(self) -> dict[str, str]:
        headers = {"User-Agent": settings.user_agent}
        if self.paddleocr_api_token:
            headers["Authorization"] = f"bearer {self.paddleocr_api_token}"
        return headers

    @staticmethod
    def _raise_for_paddleocr_status(response: requests.Response) -> None:
        if response.status_code != 200:
            raise PaddleOcrStatusError(response.status_code, getattr(response, "text", ""))

    def _poll_paddleocr_job(self, job_id: str, headers: dict[str, str]) -> str:
        deadline = time.monotonic() + max(self.paddleocr_max_wait, 1)
        job_url = f"{self.paddleocr_api_url.rstrip('/')}/{job_id}"
        while True:
            if time.monotonic() > deadline:
                raise PaddleOcrJobTimeout(f"Timed out waiting for PaddleOCR job {job_id}")
            response = requests.get(job_url, headers=headers, timeout=self.paddleocr_api_timeout)
            self._raise_for_paddleocr_status(response)
            data = response.json()["data"]
            state = data.get("state")
            if state == "done":
                return str(data["resultUrl"]["jsonUrl"])
            if state == "failed":
                raise PaddleOcrJobFailed(str(data.get("errorMsg") or "unknown"))
            if state not in {"pending", "running"}:
                raise PaddleOcrJobFailed(f"unexpected_state_{state}")
            time.sleep(max(self.paddleocr_poll_interval, 0))

    @staticmethod
    def _extract_paddleocr_jsonl_text(text: str) -> str:
        markdown_parts: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            result = payload.get("result", {})
            for item in result.get("layoutParsingResults", []) or []:
                markdown = item.get("markdown", {}) if isinstance(item, dict) else {}
                markdown_text = markdown.get("text") if isinstance(markdown, dict) else ""
                if markdown_text:
                    markdown_parts.append(str(markdown_text))
        if markdown_parts:
            return clean_text("\n\n".join(markdown_parts))
        return ""

    @staticmethod
    def _extract_ocr_text(raw: Any) -> str:
        texts: list[str] = []

        def walk(value: Any) -> None:
            if isinstance(value, dict):
                for key in ("text", "rec_text", "transcription"):
                    if value.get(key):
                        texts.append(str(value[key]))
                for child in value.values():
                    if isinstance(child, (list, tuple, dict)):
                        walk(child)
                return
            if isinstance(value, (list, tuple)):
                if len(value) >= 2 and isinstance(value[1], tuple) and value[1]:
                    texts.append(str(value[1][0]))
                elif len(value) >= 2 and isinstance(value[1], str):
                    texts.append(value[1])
                else:
                    for child in value:
                        walk(child)

        walk(raw)
        return clean_text("\n".join(dict.fromkeys(texts)))

    def _merge_local_pages_with_ocr(
        self,
        local_pages: list[dict[str, object]],
        rendered_pages: list[Any],
        ocr_pages: dict[int, OcrPage],
    ) -> list[dict[str, object]]:
        image_by_page = {
            self._rendered_page_info(rendered)[0]: self._rendered_page_info(rendered)[2]
            for rendered in rendered_pages
        }
        pages = []
        for page in local_pages:
            page_number = int(page["page"])
            local_text = str(page.get("text", ""))
            ocr_page = ocr_pages.get(page_number, OcrPage(fallback_reason="ocr_not_run"))
            text = local_text
            if ocr_page.text and ocr_page.text.lower() not in local_text.lower():
                text = f"{local_text}\n\nOCR text:\n{ocr_page.text}".strip()
            pages.append(
                {
                    "page": page_number,
                    "text": text,
                    "parser": LOCAL_PARSER,
                    "ocr_provider": ocr_page.provider,
                    "ocr_fallback_reason": ocr_page.fallback_reason,
                    "page_image_path": str(image_by_page.get(page_number) or ""),
                }
            )
        return pages

    def _call_qwen_page(self, image_bytes: bytes, page_number: int, context: dict[str, object] | None = None) -> str:
        from openai import OpenAI

        image_base64 = base64.b64encode(image_bytes).decode("ascii")
        client = OpenAI(api_key=self.qwen_api_key, base_url=self.qwen_base_url)
        completion = client.chat.completions.create(
            model=self.qwen_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                        },
                        {"type": "text", "text": self._qwen_prompt(page_number, context or {})},
                    ],
                }
            ],
            temperature=0,
            extra_body={"enable_thinking": False, "vl_high_resolution_images": True},
            timeout=settings.request_timeout,
        )
        return self._message_content_to_text(completion.choices[0].message.content)

    @staticmethod
    def _qwen_prompt(page_number: int, context: dict[str, object] | None = None) -> str:
        context = context or {}
        local_text = str(context.get("local_text") or "")[:5000]
        ocr_text = str(context.get("ocr_text") or "")[:5000]
        table_text = "\n\n".join(str(item) for item in context.get("tables", []) or [])[:5000]
        return (
            "你是通信论文 PDF 页面解析助手。请结合页面截图、PyMuPDF 提取文本、PaddleOCR HTTP 文本和 "
            "pdfplumber 表格，严格基于页面内容输出 JSON，不要编造。\n\n"
            "JSON 字段必须为：markdown_text, figures, tables, formulas, experiment_results, page_summary。\n"
            "figures 和 tables 使用数组；每个 figure/table 尽量包含 caption 与 summary；"
            "tables 中如能识别表格，请包含 markdown。formulas 和 experiment_results 使用字符串数组。"
            "markdown_text 保留标题、正文、公式、图注和表格上下文。\n\n"
            f"页码：{page_number}\n\n"
            f"PyMuPDF 文本：\n{local_text}\n\n"
            f"PaddleOCR HTTP 文本：\n{ocr_text}\n\n"
            f"pdfplumber 表格：\n{table_text}"
        )

    @staticmethod
    def _message_content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
            return "\n".join(parts)
        return str(content or "")

    @staticmethod
    def _parse_qwen_page_result(text: str) -> dict[str, object]:
        text = text.strip()
        if not text:
            return {}
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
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

    @staticmethod
    def _qwen_result_to_text(result: dict[str, object]) -> str:
        parts = []
        markdown = str(result.get("markdown_text") or "").strip()
        if markdown:
            parts.append(markdown)
        page_summary = str(result.get("page_summary") or "").strip()
        if page_summary:
            parts.append(f"## Page Summary\n{page_summary}")
        formulas = _string_list(result.get("formulas"))
        if formulas:
            parts.append("## Formulas\n" + "\n".join(f"- {item}" for item in formulas))
        experiments = _string_list(result.get("experiment_results"))
        if experiments:
            parts.append("## Experiment Results\n" + "\n".join(f"- {item}" for item in experiments))
        figure_summaries = _item_summaries(result.get("figures"))
        if figure_summaries:
            parts.append("## Figure Analysis\n" + "\n".join(f"- {item}" for item in figure_summaries))
        table_summaries = _item_summaries(result.get("tables"))
        if table_summaries:
            parts.append("## Table Analysis\n" + "\n".join(f"- {item}" for item in table_summaries))
        return clean_text("\n\n".join(parts))

    @staticmethod
    def _clean_qwen_markdown(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:markdown|md|qwenvl markdown)?\s*", "", text, flags=re.I)
            text = re.sub(r"\s*```$", "", text)
        return clean_text(text)

    @staticmethod
    def _fallback_page_text(local_text: str, ocr_text: str, tables: list[TableItem]) -> str:
        parts = [local_text]
        if ocr_text and ocr_text.lower() not in local_text.lower():
            parts.append(f"## OCR Text\n{ocr_text}")
        table_text = "\n\n".join(table.markdown for table in tables if table.markdown)
        if table_text:
            parts.append(f"## Extracted Tables\n{table_text}")
        return clean_text("\n\n".join(part for part in parts if part))

    def _extract_pages(self, pdf_path: Path) -> list[dict[str, object]]:
        try:
            import fitz

            pages = []
            with fitz.open(pdf_path) as doc:
                for index, page in enumerate(doc, start=1):
                    pages.append({"page": index, "text": page.get_text("text") or ""})
            return pages
        except Exception:
            return self._extract_pages_with_pypdf(pdf_path)

    @staticmethod
    def _extract_pages_with_pypdf(pdf_path: Path) -> list[dict[str, object]]:
        try:
            from pypdf import PdfReader
        except Exception as exc:
            raise RuntimeError(
                "PDF parsing requires pymupdf or pypdf. Install requirements.txt first."
            ) from exc
        reader = PdfReader(str(pdf_path))
        return [
            {"page": index, "text": page.extract_text() or ""}
            for index, page in enumerate(reader.pages, start=1)
        ]

    def _build_chunks(
        self,
        paper_id: str,
        pages: list[dict[str, object]],
        parser: str = LOCAL_PARSER,
        fallback_reason: str = "",
    ) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        current_section = ""
        for page in pages:
            page_num = int(page["page"])
            lines = str(page["text"]).splitlines()
            for line in lines[:20]:
                section = detect_section(line)
                if section:
                    current_section = section
                    break
            for index, chunk in enumerate(chunk_text(str(page["text"]))):
                section = current_section or self._section_from_chunk(chunk)
                metadata = {
                    "pdf_page": page_num,
                    "parser": str(page.get("parser") or parser),
                }
                for key in [
                    "qwen_model",
                    "ocr_provider",
                    "ocr_fallback_reason",
                    "page_image_path",
                    "markdown_path",
                    "page_markdown_path",
                    "paddleocr_jsonl_path",
                ]:
                    if page.get(key):
                        metadata[key] = str(page[key])
                page_fallback_reason = str(page.get("fallback_reason") or fallback_reason)
                if page_fallback_reason:
                    metadata["fallback_reason"] = page_fallback_reason
                chunks.append(
                    DocumentChunk(
                        chunk_id=stable_id(paper_id, str(page_num), str(index), chunk[:80]),
                        paper_id=paper_id,
                        text=chunk,
                        section=section,
                        page=page_num,
                        source_kind="text",
                        metadata=metadata,
                    )
                )
        return chunks

    def _extract_figures(
        self, pdf_path: Path, paper_id: str, pages: list[dict[str, object]]
    ) -> list[FigureItem]:
        try:
            import fitz
        except Exception:
            return []
        figure_dir = self.extracted_dir / paper_id / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        figures: list[FigureItem] = []
        try:
            with fitz.open(pdf_path) as doc:
                for page_index, page in enumerate(doc, start=1):
                    for image_index, image in enumerate(page.get_images(full=True), start=1):
                        xref = image[0]
                        extracted = doc.extract_image(xref)
                        ext = extracted.get("ext", "png")
                        image_path = figure_dir / f"p{page_index}_img{image_index}.{ext}"
                        image_path.write_bytes(extracted["image"])
                        nearby_text = str(pages[page_index - 1]["text"]) if page_index <= len(pages) else ""
                        caption = self._guess_caption(nearby_text, image_index)
                        figures.append(
                            FigureItem(
                                figure_id=stable_id(paper_id, "figure", str(page_index), str(image_index)),
                                paper_id=paper_id,
                                page=page_index,
                                image_path=str(image_path),
                                caption=caption,
                                nearby_text=nearby_text[:1200],
                                brief=self._brief_figure(caption, nearby_text),
                            )
                        )
        except Exception:
            return figures
        return figures

    def _merge_qwen_figures(
        self,
        existing: list[FigureItem],
        pages: list[dict[str, object]],
        paper_id: str,
    ) -> list[FigureItem]:
        figures = list(existing)
        seen = {(figure.page, figure.caption, figure.brief) for figure in figures}
        for page in pages:
            page_number = int(page["page"])
            result = page.get("qwen_result") if isinstance(page.get("qwen_result"), dict) else {}
            for index, item in enumerate(_object_items(result.get("figures")), start=1):
                caption = str(item.get("caption") or item.get("title") or f"Figure on page {page_number}")
                brief = str(item.get("summary") or item.get("brief") or item.get("description") or "")
                key = (page_number, caption, brief)
                if key in seen:
                    continue
                seen.add(key)
                image_path = str(page.get("page_image_path") or "")
                figures.append(
                    FigureItem(
                        figure_id=stable_id(paper_id, "qwen_figure", str(page_number), str(index), caption),
                        paper_id=paper_id,
                        page=page_number,
                        image_path=image_path,
                        caption=caption,
                        nearby_text=str(page.get("text", ""))[:1200],
                        brief=brief or "Qwen 根据页面截图识别到该图，但未给出详细解读。",
                    )
                )
        return figures

    @staticmethod
    def _extract_tables(pdf_path: Path, paper_id: str) -> list[TableItem]:
        try:
            import pdfplumber
        except Exception:
            return []
        tables: list[TableItem] = []
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                for page_index, page in enumerate(pdf.pages, start=1):
                    for table_index, table in enumerate(page.extract_tables() or [], start=1):
                        markdown = PDFParser._table_to_markdown(table)
                        if not markdown:
                            continue
                        tables.append(
                            TableItem(
                                table_id=stable_id(paper_id, "table", str(page_index), str(table_index)),
                                paper_id=paper_id,
                                page=page_index,
                                markdown=markdown,
                                brief="该表格来自论文原文，可用于比较实验配置、参数或结果。",
                            )
                        )
        except Exception:
            return tables
        return tables

    def _merge_qwen_tables(
        self,
        pdfplumber_tables: list[TableItem],
        pages: list[dict[str, object]],
        paper_id: str,
    ) -> list[TableItem]:
        tables = list(pdfplumber_tables)
        seen = {table.markdown for table in tables if table.markdown}
        for page in pages:
            page_number = int(page["page"])
            result = page.get("qwen_result") if isinstance(page.get("qwen_result"), dict) else {}
            for index, item in enumerate(_object_items(result.get("tables")), start=1):
                markdown = str(item.get("markdown") or item.get("table") or "").strip()
                caption = str(item.get("caption") or item.get("title") or "")
                brief = str(item.get("summary") or item.get("brief") or item.get("description") or "")
                if not markdown and not brief:
                    continue
                dedupe_key = markdown or f"{page_number}:{caption}:{brief}"
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                tables.append(
                    TableItem(
                        table_id=stable_id(paper_id, "qwen_table", str(page_number), str(index), dedupe_key[:80]),
                        paper_id=paper_id,
                        page=page_number,
                        markdown=markdown,
                        caption=caption,
                        brief=brief or "该表格由 Qwen 根据页面截图和文本上下文解析。",
                    )
                )
        for table in self._extract_markdown_tables(pages, paper_id):
            if table.markdown and table.markdown not in seen:
                seen.add(table.markdown)
                tables.append(table)
        return tables

    @staticmethod
    def _table_to_markdown(rows: list[list[object]]) -> str:
        cleaned = [["" if cell is None else str(cell).replace("\n", " ").strip() for cell in row] for row in rows]
        cleaned = [row for row in cleaned if any(row)]
        if not cleaned:
            return ""
        width = max(len(row) for row in cleaned)
        normalized = [row + [""] * (width - len(row)) for row in cleaned]
        header = normalized[0]
        body = normalized[1:]
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(["---"] * width) + " |",
        ]
        for row in body:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    @staticmethod
    def _extract_markdown_tables(pages: list[dict[str, object]], paper_id: str) -> list[TableItem]:
        tables: list[TableItem] = []
        for page in pages:
            page_num = int(page["page"])
            table_index = 1
            block: list[str] = []
            lines = str(page.get("text", "")).splitlines() + [""]
            for line in lines:
                stripped = line.strip()
                if _is_markdown_table_line(stripped):
                    block.append(stripped)
                    continue
                markdown = _normalize_markdown_table(block)
                if markdown:
                    tables.append(
                        TableItem(
                            table_id=stable_id(paper_id, "markdown_table", str(page_num), str(table_index), markdown[:80]),
                            paper_id=paper_id,
                            page=page_num,
                            markdown=markdown,
                            brief="该表格由页面 Markdown 内容解析得到。",
                        )
                    )
                    table_index += 1
                block = []
        return tables

    @staticmethod
    def _guess_title(text: str, fallback: str) -> str:
        for line in text.splitlines()[:20]:
            cleaned = re.sub(r"^#+\s*", "", line.strip()).strip()
            if cleaned.startswith("|") or cleaned.lower().startswith(("ocr text", "page summary")):
                continue
            if 8 <= len(cleaned) <= 180 and not cleaned.lower().startswith(("arxiv", "abstract")):
                return cleaned
        return fallback.replace("_", " ").replace("-", " ").strip().title()

    @staticmethod
    def _guess_abstract(text: str) -> str:
        markdown_match = re.search(
            r"^\s*#+\s*Abstract\s*\n(.*?)(?:\n\s*#+\s*(?:I\.|1\.|Introduction|Keywords|Page Summary)\b|\Z)",
            text,
            re.I | re.S | re.M,
        )
        if markdown_match:
            return clean_text(markdown_match.group(1))[:2500]
        match = re.search(r"\bAbstract\b[:.\s-]*(.*?)(?:\n\s*(?:I\.|1\.|Introduction)\s+)", text, re.I | re.S)
        if match:
            return clean_text(match.group(1))[:2500]
        return clean_text(text)[:1200]

    @staticmethod
    def _section_from_chunk(chunk: str) -> str:
        for line in chunk.splitlines()[:5]:
            section = detect_section(line)
            if section:
                return section
        return ""

    @staticmethod
    def _guess_caption(text: str, image_index: int) -> str:
        pattern = re.compile(rf"(Fig(?:ure)?\.?\s*{image_index}[^.\n]*(?:\.[^\n]*)?)", re.I)
        match = pattern.search(text)
        if match:
            return clean_text(match.group(1))[:500]
        generic = re.search(r"(Fig(?:ure)?\.?\s*\d+[^.\n]*(?:\.[^\n]*)?)", text, re.I)
        if generic:
            return clean_text(generic.group(1))[:500]
        return ""

    @staticmethod
    def _brief_figure(caption: str, nearby_text: str) -> str:
        if caption:
            return f"该图对应图注：{caption}"
        if nearby_text:
            return "该图来自论文页面，建议结合页面上下文解读其系统模型、实验结果或算法流程。"
        return "该图已从 PDF 提取，但未识别到可靠图注。"


def _tables_by_page(tables: list[TableItem]) -> dict[int, list[TableItem]]:
    grouped: dict[int, list[TableItem]] = {}
    for table in tables:
        if table.page is None:
            continue
        grouped.setdefault(int(table.page), []).append(table)
    return grouped


def _string_list(value: object) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def _object_items(value: object) -> list[dict[str, object]]:
    if not value:
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        items = []
        for item in value:
            if isinstance(item, dict):
                items.append(item)
            elif str(item).strip():
                items.append({"summary": str(item)})
        return items
    return [{"summary": str(value)}]


def _item_summaries(value: object) -> list[str]:
    summaries = []
    for item in _object_items(value):
        caption = str(item.get("caption") or item.get("title") or "").strip()
        summary = str(item.get("summary") or item.get("brief") or item.get("description") or "").strip()
        if caption and summary:
            summaries.append(f"{caption}: {summary}")
        elif caption or summary:
            summaries.append(caption or summary)
    return summaries


def _is_markdown_table_line(line: str) -> bool:
    return "|" in line and line.count("|") >= 2


def _normalize_markdown_table(lines: list[str]) -> str:
    if len(lines) < 2:
        return ""
    if not any(_is_markdown_table_separator(line) for line in lines[:3]):
        return ""
    return "\n".join(lines)


def _is_markdown_table_separator(line: str) -> bool:
    return bool(re.match(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$", line.strip()))


def _reason_token(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]+", "_", text).strip("_")
    return cleaned[:80] or "unknown"


def _split_text(text: str, max_chars: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    current_len = 0
    for block in re.split(r"\n{2,}", text):
        block = block.strip()
        if not block:
            continue
        if current and current_len + len(block) + 2 > max_chars:
            parts.append("\n\n".join(current))
            current = []
            current_len = 0
        if len(block) > max_chars:
            for start in range(0, len(block), max_chars):
                piece = block[start : start + max_chars]
                if current:
                    parts.append("\n\n".join(current))
                    current = []
                    current_len = 0
                parts.append(piece)
            continue
        current.append(block)
        current_len += len(block) + 2
    if current:
        parts.append("\n\n".join(current))
    return parts
