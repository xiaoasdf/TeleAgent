from __future__ import annotations

import html as html_lib
import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from ..config import COMMUNICATION_TOPICS, settings
from ..llm import LLMClient
from ..models import PaperMetadata
from ..text_utils import extract_keywords, first_sentences, normalize_space, stable_id


IEEE_SEARCH_URL = "https://ieeexplore.ieee.org/search/searchresult.jsp"
IEEE_BASE_URL = "https://ieeexplore.ieee.org"


class IeeeDiscovery:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()
        self.last_error = ""

    def search_recent(
        self,
        topic: str = "",
        days: int = 30,
        limit: int = 10,
    ) -> list[PaperMetadata]:
        self.last_error = ""
        query = self._build_query(topic)
        try:
            search_html = self._download(self._search_url(query, limit))
        except Exception as exc:
            self.last_error = f"IEEE Xplore 搜索页不可访问：{exc}"
            return []

        candidates = self._parse_search_results(search_html, limit=limit * 2)
        cutoff = datetime.now(timezone.utc) - timedelta(days=max(days, 1))
        papers: list[PaperMetadata] = []
        for candidate in candidates:
            enriched = self._enrich_from_detail(candidate)
            if not self._within_recent_window(enriched.published, cutoff):
                continue
            self._translate_and_summarize(enriched)
            papers.append(enriched)
            if len(papers) >= limit:
                break
        if not papers and not self.last_error:
            self.last_error = "IEEE Xplore 搜索结果为空，或页面结构暂时无法解析。"
        return papers

    def brief(self, metadata: PaperMetadata) -> dict[str, str]:
        return {
            "title": metadata.title,
            "authors": ", ".join(metadata.authors[:5]) + (" 等" if len(metadata.authors) > 5 else ""),
            "published": metadata.published,
            "url": metadata.url,
            "publication": metadata.publication_title,
            "abstract": metadata.abstract,
            "abstract_zh": metadata.summary_zh,
            "one_sentence": metadata.one_sentence_zh or first_sentences(metadata.abstract, 1),
            "research_area": "、".join(metadata.tags or metadata.categories),
            "why_interesting": metadata.one_sentence_zh or "需要配置 DeepSeek 后生成中文总结。",
        }

    def _search_url(self, query: str, limit: int) -> str:
        params = {
            "newsearch": "true",
            "queryText": query,
            "highlight": "true",
            "returnFacets": "ALL",
            "returnType": "SEARCH",
            "matchPubs": "true",
            "rowsPerPage": str(min(max(limit, 1), 100)),
            "sortType": "newest",
        }
        return f"{IEEE_SEARCH_URL}?{urllib.parse.urlencode(params)}"

    @staticmethod
    def _build_query(topic: str) -> str:
        topic = normalize_space(topic)
        if topic:
            return topic
        return '"wireless communication" OR "6G" OR "5G" OR "MIMO" OR "beamforming" OR "satellite communication"'

    @staticmethod
    def _download(url: str) -> str:
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": settings.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
        )
        with urllib.request.urlopen(request, timeout=settings.request_timeout) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(charset, errors="replace")

    def _parse_search_results(self, html: str, limit: int = 20) -> list[PaperMetadata]:
        by_number: dict[str, PaperMetadata] = {}
        for match in re.finditer(r"/document/(?P<number>\d+)/?", html):
            article_number = match.group("number")
            if article_number not in by_number:
                by_number[article_number] = self._metadata_from_article_number(article_number)

        for match in re.finditer(
            r"<a\b[^>]*href=[\"'][^\"']*/document/(?P<number>\d+)/?[^\"']*[\"'][^>]*>(?P<title>.*?)</a>",
            html,
            re.I | re.S,
        ):
            article_number = match.group("number")
            title = _clean_text(match.group("title"))
            if title and article_number in by_number and by_number[article_number].title.startswith("IEEE document "):
                by_number[article_number].title = title

        for obj in _iter_json_objects(html):
            article_number = str(obj.get("articleNumber") or obj.get("article_number") or "")
            if not article_number:
                continue
            metadata = by_number.get(article_number) or self._metadata_from_article_number(article_number)
            _merge_ieee_json(metadata, obj)
            by_number[article_number] = metadata

        results = list(by_number.values())
        return [item for item in results if item.url][:limit]

    def _metadata_from_article_number(self, article_number: str) -> PaperMetadata:
        return PaperMetadata(
            paper_id=f"ieee-{article_number}",
            title=f"IEEE document {article_number}",
            source="ieee",
            url=f"{IEEE_BASE_URL}/document/{article_number}",
            categories=["IEEE Xplore"],
        )

    def _enrich_from_detail(self, metadata: PaperMetadata) -> PaperMetadata:
        try:
            html = self._download(metadata.url)
        except Exception as exc:
            if not self.last_error:
                self.last_error = f"IEEE 详情页不可访问：{exc}"
            return metadata

        title = _meta(html, "citation_title") or _json_field(html, "title") or _h1(html)
        if title:
            metadata.title = title
        authors = _meta_all(html, "citation_author") or _json_authors(html)
        if authors:
            metadata.authors = authors
        published = (
            _date_only(_meta(html, "citation_publication_date"))
            or _date_only(_json_field(html, "publicationDate"))
            or _year_only(_json_field(html, "publicationYear"))
        )
        if published:
            metadata.published = published
        publication = (
            _meta(html, "citation_journal_title")
            or _meta(html, "citation_conference_title")
            or _json_field(html, "publicationTitle")
        )
        if publication:
            metadata.publication_title = publication
        abstract = _extract_abstract(html)
        if abstract:
            metadata.abstract = abstract
        pdf_url = _meta(html, "citation_pdf_url") or _json_field(html, "pdfUrl")
        if pdf_url:
            metadata.pdf_url = urllib.parse.urljoin(IEEE_BASE_URL, pdf_url)
        metadata.tags = extract_keywords(
            f"{metadata.title} {metadata.abstract} {metadata.publication_title}",
            COMMUNICATION_TOPICS,
        )
        return metadata

    def _translate_and_summarize(self, metadata: PaperMetadata) -> None:
        if not metadata.abstract:
            metadata.summary_zh = "IEEE 页面未提供可解析摘要。"
            metadata.one_sentence_zh = "仅提取到论文标题和链接。"
            return
        if not self.llm.available:
            metadata.summary_zh = "未配置 DeepSeek，无法生成中文翻译摘要。"
            metadata.one_sentence_zh = "未配置 DeepSeek，无法生成一句话中文总结。"
            return
        try:
            response = self.llm.complete(
                "你是通信领域科研助手。只能基于给定 IEEE 论文摘要翻译和总结，不要补充原文没有的信息。",
                (
                    "请输出 JSON，对象字段为 summary_zh 和 one_sentence_zh。"
                    "summary_zh 是中文翻译摘要，one_sentence_zh 是一句话中文价值总结。\n\n"
                    f"标题：{metadata.title}\n"
                    f"出版物：{metadata.publication_title}\n"
                    f"英文摘要：{metadata.abstract}"
                ),
            )
            parsed = _parse_json_object(response)
            metadata.summary_zh = normalize_space(str(parsed.get("summary_zh", ""))) if parsed else ""
            metadata.one_sentence_zh = normalize_space(str(parsed.get("one_sentence_zh", ""))) if parsed else ""
            if not metadata.summary_zh:
                metadata.summary_zh = response.strip()
            if not metadata.one_sentence_zh:
                metadata.one_sentence_zh = first_sentences(metadata.summary_zh, 1, max_chars=180)
        except Exception:
            metadata.summary_zh = "DeepSeek 摘要生成失败，请稍后重试。"
            metadata.one_sentence_zh = "DeepSeek 一句话总结生成失败。"

    @staticmethod
    def _within_recent_window(published: str, cutoff: datetime) -> bool:
        if not published:
            return True
        parsed = _parse_date(published)
        if not parsed:
            return True
        if len(published) == 4:
            return parsed.year >= cutoff.year
        return parsed >= cutoff


def _merge_ieee_json(metadata: PaperMetadata, obj: dict[str, object]) -> None:
    title = str(obj.get("title") or obj.get("articleTitle") or "")
    if title:
        metadata.title = _clean_text(title)
    publication = str(obj.get("publicationTitle") or obj.get("publication_title") or "")
    if publication:
        metadata.publication_title = _clean_text(publication)
    abstract = str(obj.get("abstract") or "")
    if abstract:
        metadata.abstract = _clean_text(abstract)
    year = str(obj.get("publicationYear") or obj.get("year") or "")
    date = str(obj.get("publicationDate") or obj.get("date") or "")
    metadata.published = _date_only(date) or _year_only(year) or metadata.published
    authors = obj.get("authors")
    if isinstance(authors, list):
        parsed_authors = []
        for author in authors:
            if isinstance(author, dict):
                name = author.get("preferredName") or author.get("fullName") or author.get("name")
                if name:
                    parsed_authors.append(_clean_text(str(name)))
            elif author:
                parsed_authors.append(_clean_text(str(author)))
        if parsed_authors:
            metadata.authors = parsed_authors
    metadata.tags = extract_keywords(
        f"{metadata.title} {metadata.abstract} {metadata.publication_title}",
        COMMUNICATION_TOPICS,
    )


def _iter_json_objects(html: str):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", html):
        start = match.start()
        try:
            obj, _ = decoder.raw_decode(html[start:])
        except Exception:
            continue
        if isinstance(obj, dict):
            yield obj


def _meta(html: str, name: str) -> str:
    pattern = rf"<meta\b(?=[^>]*(?:name|property)=[\"']{re.escape(name)}[\"'])[^>]*>"
    match = re.search(pattern, html, re.I | re.S)
    if not match:
        return ""
    content = re.search(r"\bcontent=[\"'](?P<content>.*?)[\"']", match.group(0), re.I | re.S)
    return _clean_text(content.group("content")) if content else ""


def _meta_all(html: str, name: str) -> list[str]:
    values = []
    pattern = rf"<meta\b(?=[^>]*(?:name|property)=[\"']{re.escape(name)}[\"'])[^>]*>"
    for match in re.finditer(pattern, html, re.I | re.S):
        content = re.search(r"\bcontent=[\"'](?P<content>.*?)[\"']", match.group(0), re.I | re.S)
        if content:
            value = _clean_text(content.group("content"))
            if value:
                values.append(value)
    return values


def _json_field(html: str, field: str) -> str:
    pattern = rf"[\"']{re.escape(field)}[\"']\s*:\s*[\"'](?P<value>(?:\\.|[^\"'])*)[\"']"
    match = re.search(pattern, html, re.I | re.S)
    if not match:
        return ""
    return _clean_text(_decode_json_string(match.group("value")))


def _json_authors(html: str) -> list[str]:
    names = []
    for field in ["preferredName", "fullName", "name"]:
        for match in re.finditer(rf"[\"']{field}[\"']\s*:\s*[\"'](?P<name>(?:\\.|[^\"'])*)[\"']", html):
            name = _clean_text(_decode_json_string(match.group("name")))
            if name and name not in names:
                names.append(name)
    return names[:20]


def _extract_abstract(html: str) -> str:
    abstract = (
        _meta(html, "description")
        or _meta(html, "dc.description")
        or _json_field(html, "abstract")
    )
    if abstract and not _looks_like_page_description(abstract):
        return abstract
    for pattern in [
        r"<div\b[^>]*class=[\"'][^\"']*abstract[^\"']*[\"'][^>]*>(?P<body>.*?)</div>",
        r"<section\b[^>]*class=[\"'][^\"']*abstract[^\"']*[\"'][^>]*>(?P<body>.*?)</section>",
    ]:
        match = re.search(pattern, html, re.I | re.S)
        if match:
            text = _clean_text(match.group("body"))
            if text:
                return re.sub(r"^Abstract\s*:?\s*", "", text, flags=re.I)
    return "" if _looks_like_page_description(abstract) else abstract


def _h1(html: str) -> str:
    match = re.search(r"<h1\b[^>]*>(.*?)</h1>", html, re.I | re.S)
    return _clean_text(match.group(1)) if match else ""


def _clean_text(text: str) -> str:
    text = _decode_json_string(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    return normalize_space(text)


def _decode_json_string(value: str) -> str:
    if not value:
        return ""
    try:
        return json.loads(f'"{value}"')
    except Exception:
        return value.replace("\\/", "/").replace('\\"', '"')


def _looks_like_page_description(text: str) -> bool:
    lowered = text.lower()
    return "ieee xplore" in lowered and ("document" in lowered or "abstract" not in lowered)


def _date_only(value: str) -> str:
    parsed = _parse_date(value)
    return parsed.date().isoformat() if parsed else ""


def _year_only(value: str) -> str:
    match = re.search(r"\b(19|20)\d{2}\b", value or "")
    return match.group(0) if match else ""


def _parse_date(value: str) -> datetime | None:
    value = normalize_space(value)
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%B %d, %Y", "%Y"):
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue
    match = re.search(r"\b(19|20)\d{2}\b", value)
    if match:
        return datetime.strptime(match.group(0), "%Y").replace(tzinfo=timezone.utc)
    return None


def _parse_json_object(text: str) -> dict[str, object]:
    text = text.strip()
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
