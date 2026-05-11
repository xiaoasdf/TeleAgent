from __future__ import annotations

import email.utils
import html as html_lib
import re
import urllib.request
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

from ..config import COMMUNICATION_TOPICS, NEWS_SOURCES, NewsSource, settings
from ..llm import LLMClient
from ..models import NewsItem
from ..text_utils import extract_keywords, first_sentences, normalize_space, score_relevance, stable_id


MIN_DETAIL_CONTENT_CHARS = 180
MAX_DETAIL_CONTENT_CHARS = 8000
CWW_CANDIDATE_LIMIT = 80


class CommunicationNewsClient:
    def __init__(self, sources: list[NewsSource] | None = None, llm: LLMClient | None = None) -> None:
        self.sources = sources or NEWS_SOURCES
        self.llm = llm or LLMClient()
        self.last_skip_reasons: list[str] = []
        self._skip_seen: set[str] = set()

    def search(self, topic: str = "", days: int = 30, limit: int = 10) -> list[NewsItem]:
        items: list[NewsItem] = []
        for source in self.sources:
            try:
                items.extend(self._fetch_source(source))
            except Exception:
                continue
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        topic_text = topic.lower().strip()
        filtered = []
        for item in items:
            published = _parse_date(item.published)
            if published and published < cutoff:
                continue
            combined = f"{item.title} {item.summary} {' '.join(item.tags)}"
            if topic_text and topic_text not in combined.lower():
                topic_terms = [term for term in re.split(r"\W+", topic_text) if len(term) > 1]
                if topic_terms and not any(term in combined.lower() for term in topic_terms):
                    continue
                if not topic_terms:
                    continue
            item.relevance_score = score_relevance(combined, COMMUNICATION_TOPICS)
            item.keywords = extract_keywords(combined, COMMUNICATION_TOPICS)
            filtered.append(item)
        filtered.sort(key=lambda item: (item.published or "", item.relevance_score), reverse=True)
        return filtered[:limit]

    def search_recent_valuable(
        self,
        days: int = 7,
        limit: int = 5,
        end_date: str | Date | None = None,
    ) -> list[NewsItem]:
        self.last_skip_reasons = []
        self._skip_seen = set()
        end = _target_date(end_date)
        start = end - timedelta(days=max(days, 1) - 1)
        items: list[NewsItem] = []
        for source in self.sources:
            try:
                items.extend(self._fetch_source(source))
            except Exception as exc:
                self._record_skip(source.name, f"列表页不可访问或解析失败：{exc}")
                continue
        selected: list[NewsItem] = []
        for item in items:
            published = _date_from_string(item.published)
            if not published:
                self._enrich_item_from_detail_page(item)
                published = _date_from_string(item.published)
            if not published or published < start or published > end:
                if not published:
                    self._record_skip(item.source, "未识别到发布日期")
                continue
            if item.content_source != "detail_page" or len(item.content) < MIN_DETAIL_CONTENT_CHARS:
                self._enrich_item_from_detail_page(item)
            if item.content_source != "detail_page" or len(item.content) < MIN_DETAIL_CONTENT_CHARS:
                self._record_skip(item.source, "详情页正文不可访问或正文过短")
                continue
            item.relevance_score = score_relevance(
                f"{item.title} {item.content} {' '.join(item.tags)}", COMMUNICATION_TOPICS
            )
            item.keywords = extract_keywords(f"{item.title} {item.content}", COMMUNICATION_TOPICS)
            item.value_score, item.value_reason = _score_news_value(item)
            if item.value_score <= 0:
                continue
            selected.append(item)
        selected.sort(
            key=lambda item: (item.value_score, _source_authority(item.source), item.title),
            reverse=True,
        )
        selected = selected[:limit]
        for item in selected:
            self._set_one_sentence_summary(item)
        return selected

    def _record_skip(self, source: str, reason: str) -> None:
        key = f"{source}:{reason}"
        if key in self._skip_seen:
            return
        self._skip_seen.add(key)
        self.last_skip_reasons.append(f"{source}：{reason}")

    def search_today_valuable(self, limit: int = 5, date: str | Date | None = None) -> list[NewsItem]:
        return self.search_recent_valuable(days=1, limit=limit, end_date=date)

    def summarize_recent_news(self, items: list[NewsItem], days: int = 7) -> str:
        if not items:
            message = f"近 {days} 天没有从已配置来源中找到可访问原文且具有通信价值的新闻。"
            return message + self._skip_note_markdown()
        label = "近一周" if days == 7 else f"近 {days} 天"
        if self.llm.available:
            try:
                return self._summarize_news_with_llm(items, label) + self._skip_note_markdown()
            except Exception:
                pass
        return self._summarize_news_locally(items, label)

    def summarize_today_news(self, items: list[NewsItem]) -> str:
        if not items:
            return "今天没有从已配置来源中找到可访问原文且具有科研价值的通信新闻。"
        if self.llm.available:
            try:
                return self._summarize_news_with_llm(items, "今天") + self._skip_note_markdown()
            except Exception:
                pass
        return self._summarize_news_locally(items, "今天")

    def brief(self, item: NewsItem) -> dict[str, str]:
        return {
            "title": item.title,
            "source": item.source,
            "published": item.published,
            "url": item.url,
            "summary": first_sentences(item.summary or item.title, 1, max_chars=220),
            "related_tech": "、".join(item.keywords or item.tags),
        }

    def _set_one_sentence_summary(self, item: NewsItem) -> None:
        summary = ""
        if self.llm.available:
            try:
                summary = self._summarize_news_item_with_llm(item)
            except Exception:
                summary = ""
        item.summary = summary or _fallback_one_sentence_summary(item)

    def _summarize_news_item_with_llm(self, item: NewsItem) -> str:
        response = self.llm.complete(
            "你是通信领域科研助手。只能基于给定新闻原文总结，不要编造原文没有的信息。",
            (
                "请基于以下新闻原文生成一句中文摘要，突出其对通信科研、标准、频谱或网络技术的意义。"
                "要求：只输出一个句子，不使用项目符号，不超过 80 个中文字符。\n\n"
                f"标题：{item.title}\n"
                f"来源：{item.source}\n"
                f"日期：{item.published}\n"
                f"关键词：{'、'.join(item.keywords or item.tags)}\n"
                f"原文：{item.content[:2200]}"
            ),
        )
        return _clean_one_sentence(response)

    def _summarize_news_with_llm(self, items: list[NewsItem], label: str) -> str:
        context = "\n\n".join(
            (
                f"{index}. 标题：{item.title}\n"
                f"来源：{item.source}\n"
                f"日期：{item.published}\n"
                f"链接：{item.url}\n"
                f"一句话摘要：{item.summary}\n"
                f"原文：{item.content[:1600]}\n"
                f"关联技术：{'、'.join(item.keywords or item.tags)}"
            )
            for index, item in enumerate(items, start=1)
        )
        return self.llm.complete(
            "你是通信领域科研助手。只能基于给定新闻条目总结，不要编造未出现的技术结论。",
            (
                f"请用中文 Markdown 分点总结{label}最有价值的通信新闻。"
                "每篇新闻包含：标题、来源、日期、链接、关键词、一句话摘要。"
                "不要输出原文摘录。\n\n"
                f"{context}"
            ),
        )

    def _summarize_news_locally(self, items: list[NewsItem], label: str) -> str:
        lines = [f"{label}最有价值的通信新闻："]
        for index, item in enumerate(items, start=1):
            tech = "、".join(item.keywords or item.tags) or "通信科研"
            lines.extend(
                [
                    f"{index}. {item.title}",
                    f"   - 来源：{item.source}",
                    f"   - 日期：{item.published}",
                    f"   - 链接：{item.url}",
                    f"   - 关联技术：{tech}",
                    f"   - 一句话摘要：{item.summary or _fallback_one_sentence_summary(item)}",
                ]
            )
        return "\n".join(lines) + self._skip_note_markdown()

    def _skip_note_markdown(self) -> str:
        if not self.last_skip_reasons:
            return ""
        lines = ["", "跳过说明："]
        for reason in self.last_skip_reasons[:8]:
            lines.append(f"- {reason}")
        return "\n" + "\n".join(lines)

    def _fetch_source(self, source: NewsSource) -> list[NewsItem]:
        html = self._download(source.url)
        if _looks_like_feed(html):
            return self._parse_feed(source, html)
        return self._parse_html(source, html)

    @staticmethod
    def _download(url: str) -> str:
        request = urllib.request.Request(url, headers={"User-Agent": settings.user_agent})
        with urllib.request.urlopen(request, timeout=settings.request_timeout) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(charset, errors="replace")

    @staticmethod
    def _parse_feed(source: NewsSource, raw: str) -> list[NewsItem]:
        try:
            import feedparser

            parsed = feedparser.parse(raw)
            items = []
            for entry in parsed.entries:
                title = normalize_space(getattr(entry, "title", ""))
                url = getattr(entry, "link", source.url)
                summary = normalize_space(getattr(entry, "summary", ""))
                published = getattr(entry, "published", "") or getattr(entry, "updated", "")
                items.append(_news_item(source.name, title, url, summary, published))
            return [item for item in items if item.title]
        except Exception:
            return []

    def _parse_html(self, source: NewsSource, html: str) -> list[NewsItem]:
        source_key = f"{source.name} {source.url}".lower()
        if _is_cww_source(source.name, source.url):
            parsed = self._parse_cww_html(source, html)
            if parsed:
                return parsed
        if "comsoc" in source_key:
            parsed = self._parse_comsoc_html(source, html)
            if parsed:
                return parsed
        if "itu" in source_key:
            parsed = self._parse_itu_html(source, html)
            if parsed:
                return parsed
        try:
            parsed = CommunicationNewsClient._parse_html_with_bs4(source, html)
            if parsed:
                return parsed
        except Exception:
            pass
        parser = LinkTextParser(source.url)
        parser.feed(html)
        items = []
        seen: set[str] = set()
        for link in parser.links:
            title = normalize_space(link["text"])
            url = link["url"]
            if url in seen or len(title) < 12:
                continue
            seen.add(url)
            if not _is_candidate_news_link(source.name, title, url):
                continue
            combined = f"{title} {url}"
            if score_relevance(combined, COMMUNICATION_TOPICS) <= 0 and not _source_specific_keep(source.name, title):
                continue
            items.append(_news_item(source.name, title, url, title, ""))
        return items

    @staticmethod
    def _parse_cww_html(source: NewsSource, html: str) -> list[NewsItem]:
        items: list[NewsItem] = []
        seen: set[str] = set()
        pattern = r"<a\b[^>]*href=[\"'](?P<href>[^\"']*article\?id=[^\"']+)[\"'][^>]*>(?P<title>.*?)</a>"
        for match in re.finditer(pattern, html, re.I | re.S):
            href = html_lib.unescape(match.group("href")).strip()
            title = _strip_html(re.sub(r"<!--.*?-->", " ", match.group("title"), flags=re.S))
            if len(title) < 6:
                continue
            url = urljoin(source.url, href)
            if url in seen:
                continue
            seen.add(url)
            items.append(_news_item(source.name, title, url, title, ""))
            if len(items) >= CWW_CANDIDATE_LIMIT:
                break
        return items

    def _parse_comsoc_html(self, source: NewsSource, html: str) -> list[NewsItem]:
        link_matches = list(
            re.finditer(
                r"<a\b(?=[^>]*\bcard__title-link\b)[^>]*>.*?</a>",
                html,
                flags=re.I | re.S,
            )
        )
        items: list[NewsItem] = []
        seen: set[str] = set()
        detail_budget = 8
        for index, match in enumerate(link_matches):
            link_html = match.group(0)
            href = _extract_attr(link_html, "href")
            title = _strip_html(link_html)
            if not href or not title:
                continue
            url = urljoin(source.url, href)
            if url in seen or not _is_candidate_news_link(source.name, title, url):
                continue
            seen.add(url)
            next_start = link_matches[index + 1].start() if index + 1 < len(link_matches) else len(html)
            card_context = html[match.start() : next_start]
            context_text = _strip_html(card_context)
            published = _extract_date_from_text(context_text)
            item = _news_item(source.name, title, url, context_text or title, published)
            if (not item.published or len(item.summary) < 80) and detail_budget > 0:
                detail_budget -= 1
                self._enrich_item_from_detail_page(item)
            items.append(item)
        return items

    def _parse_itu_html(self, source: NewsSource, html: str) -> list[NewsItem]:
        items: list[NewsItem] = []
        seen: set[str] = set()
        segments = re.split(r"<hr\s*/?>", html, flags=re.I)
        for segment in segments:
            date_match = re.search(
                r"<strong>\s*<br\s*/?>\s*(?P<date>[^<]+)</strong>\s*-\s*(?P<summary>.*)$",
                segment,
                flags=re.I | re.S,
            )
            if not date_match:
                continue
            anchor_matches = list(
                re.finditer(r"<a\b[^>]*href=[\"'](?P<href>[^\"']+)[\"'][^>]*>(?P<title>.*?)</a>", segment, re.I | re.S)
            )
            candidates = []
            for anchor in anchor_matches:
                title = _strip_html(anchor.group("title"))
                href = anchor.group("href")
                if 10 <= len(title) <= 220 and "/mediacentre/Pages/PR-" in href:
                    candidates.append((title, href))
            if not candidates:
                continue
            title, href = candidates[-1]
            url = urljoin(source.url, href)
            if not title or url in seen:
                continue
            seen.add(url)
            summary = _strip_html(date_match.group("summary"))
            published = _date_string(date_match.group("date"))
            item = _news_item(source.name, title, url, summary or title, published)
            if not item.published:
                self._enrich_item_from_detail_page(item)
            items.append(item)
        return items

    def _enrich_item_from_detail_page(self, item: NewsItem) -> NewsItem:
        try:
            html = self._download(item.url)
        except Exception:
            return item
        detail_text = _strip_html(html)
        published = _extract_detail_date(html) or _extract_date_from_text(detail_text)
        summary = _extract_detail_summary(html)
        content = _extract_detail_content(html)
        title = _extract_detail_title(html)
        detail_keywords = _extract_detail_keywords(html)
        if title and (_is_cww_source(item.source, item.url) or not item.title):
            item.title = title
        if published:
            item.published = published
        if summary and (not item.summary or len(item.summary) < len(summary)):
            item.summary = summary
        if len(content) >= MIN_DETAIL_CONTENT_CHARS:
            item.content = content[:MAX_DETAIL_CONTENT_CHARS]
            item.content_source = "detail_page"
        combined = f"{item.title} {item.content or item.summary}"
        item.keywords = _unique_texts(detail_keywords + extract_keywords(combined, COMMUNICATION_TOPICS))
        item.tags = item.keywords
        item.relevance_score = score_relevance(combined, COMMUNICATION_TOPICS)
        item.value_score, item.value_reason = _score_news_value(item)
        return item

    @staticmethod
    def _parse_html_with_bs4(source: NewsSource, html: str) -> list[NewsItem]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        items = []
        seen: set[str] = set()
        for anchor in soup.find_all("a", href=True):
            title = normalize_space(anchor.get_text(" ", strip=True))
            if len(title) < 12:
                continue
            url = urljoin(source.url, anchor["href"])
            if url in seen:
                continue
            seen.add(url)
            if not _is_candidate_news_link(source.name, title, url):
                continue
            container = _nearest_container(anchor)
            context = normalize_space(container.get_text(" ", strip=True) if container else title)
            published = _extract_date_from_container(container) if container else ""
            combined = f"{title} {context} {url}"
            if score_relevance(combined, COMMUNICATION_TOPICS) <= 0 and not _source_specific_keep(source.name, title):
                continue
            items.append(_news_item(source.name, title, url, context or title, published))
        return items

class LinkTextParser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.links: list[dict[str, str]] = []
        self._href = ""
        self._buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attr_map = {key.lower(): value for key, value in attrs if value}
        href = attr_map.get("href", "")
        if href:
            self._href = urljoin(self.base_url, href)
            self._buffer = []

    def handle_data(self, data: str) -> None:
        if self._href:
            self._buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href:
            text = normalize_space(" ".join(self._buffer))
            if text:
                self.links.append({"url": self._href, "text": text})
            self._href = ""
            self._buffer = []


def _news_item(source: str, title: str, url: str, summary: str, published: str) -> NewsItem:
    combined = f"{title} {summary}"
    published_date = _date_string(published) or _extract_date_from_text(combined)
    item = NewsItem(
        news_id=stable_id(source, title, url),
        title=title,
        source=source,
        published=published_date,
        url=url,
        summary=summary,
        keywords=extract_keywords(combined, COMMUNICATION_TOPICS),
        tags=extract_keywords(combined, COMMUNICATION_TOPICS),
        relevance_score=score_relevance(combined, COMMUNICATION_TOPICS),
    )
    item.value_score, item.value_reason = _score_news_value(item)
    return item


def _looks_like_feed(raw: str) -> bool:
    head = raw[:200].lower()
    return "<rss" in head or "<feed" in head or "<rdf" in head


def _source_specific_keep(source: str, title: str) -> bool:
    source = source.lower()
    title = title.lower()
    if any(name in source for name in ["telecoms tech", "telecoms.com", "light reading", "reuters", "sina", "新浪"]):
        return any(
            term in title
            for term in [
                "telecom",
                "telecommunications",
                "wireless",
                "broadband",
                "fiber",
                "5g",
                "6g",
                "ran",
                "satellite",
                "spectrum",
                "通信",
                "电信",
                "运营商",
                "移动",
                "宽带",
                "频谱",
            ]
        )
    if "cww" in source or "通信世界" in source:
        return True
    if "3gpp" in source:
        return any(
            re.search(pattern, title)
            for pattern in [
                r"\brelease\b",
                r"\bran\b",
                r"\bsa\b",
                r"\bct\b",
                r"\b5g\b",
                r"\b6g\b",
                r"\bworkshop\b",
            ]
        )
    if "itu" in source:
        return any(term in title for term in ["radio", "spectrum", "satellite", "telecommunication", "wireless"])
    if "comsoc" in source:
        return True
    return False


def _is_candidate_news_link(source: str, title: str, url: str) -> bool:
    lowered_title = title.lower().strip()
    lowered_url = url.lower()
    if lowered_title in {"skip to main content", "main content", "learn more", "read more", "view more", "see all"}:
        return False
    if lowered_url.endswith("#main-content") or lowered_url.startswith("mailto:") or lowered_url.startswith("javascript:"):
        return False
    source = source.lower()
    parsed = urlparse(lowered_url)
    path = parsed.path.rstrip("/")
    if "cww" in source or "通信世界" in source:
        return "cww.net.cn" in lowered_url and "/article?id=" in lowered_url
    if "telecoms tech" in source:
        return "telecomstechnews.com" in lowered_url and "/news/" in path
    if "reuters" in source:
        return "reuters.com" in lowered_url and (
            "/business/media-telecom/" in path
            or "/technology/" in path
            or "/business/" in path
        )
    if "telecoms.com" in source:
        excluded = ["/about", "/meet-the-team", "/partner", "/webinars", "/white-papers", "/tag", "/author"]
        return "telecoms.com" in lowered_url and not any(token in path for token in excluded) and path not in {"", "/"}
    if "light reading" in source:
        excluded = ["/about", "/webinars", "/white-papers", "/partner", "/resources", "/tag"]
        return "lightreading.com" in lowered_url and not any(token in path for token in excluded) and path not in {"", "/"}
    if "sina" in source or "新浪" in source:
        return "sina.com.cn" in lowered_url and "/doc-" in lowered_url
    if "comsoc" in source:
        return "/about/news/" in lowered_url
    if "3gpp" in source:
        return "/news-events/3gpp-news/" in lowered_url
    if "itu" in source:
        return "/en/mediacentre/pages/pr-" in lowered_url or "/en/mediacentre/pages/all-pr.aspx" in lowered_url
    return True


def _extract_attr(raw_html: str, name: str) -> str:
    match = re.search(rf"\b{re.escape(name)}\s*=\s*[\"']([^\"']+)[\"']", raw_html, re.I)
    return html_lib.unescape(match.group(1)).strip() if match else ""


def _extract_meta_content(raw_html: str, *names: str) -> str:
    wanted = {name.lower() for name in names}
    for match in re.finditer(r"<meta\b[^>]*>", raw_html, re.I | re.S):
        tag = match.group(0)
        meta_name = (_extract_attr(tag, "name") or _extract_attr(tag, "property")).lower()
        if meta_name in wanted:
            return normalize_space(_extract_attr(tag, "content"))
    return ""


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"(?i)<\s*br\s*/?\s*>", " ", raw_html)
    text = re.sub(r"(?i)</\s*(p|div|h\d|li|span|strong)\s*>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return normalize_space(html_lib.unescape(text))


def _extract_detail_title(raw_html: str) -> str:
    cleaned = re.sub(r"<!--.*?-->", " ", raw_html, flags=re.S)
    h1_match = re.search(r"<h1\b[^>]*>(.*?)</h1>", cleaned, re.I | re.S)
    if h1_match:
        title = _strip_html(h1_match.group(1))
        if title:
            return _clean_cww_title(title)
    title_match = re.search(r"<title\b[^>]*>(.*?)</title>", cleaned, re.I | re.S)
    if title_match:
        return _clean_cww_title(_strip_html(title_match.group(1)))
    return ""


def _extract_detail_date(raw_html: str) -> str:
    text = _strip_html(raw_html)
    patterns = [
        r"(20\d{2})年(\d{1,2})月(\d{1,2})日(?:\s+\d{1,2}:\d{2})?",
        r"(20\d{2})[.](\d{1,2})[.](\d{1,2})\s+\d{1,2}:\d{2}",
        r"Posted\s+On\s*:?\s*(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})",
        r"Posted\s+On\s*:?\s*((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},\s+\d{4})",
        r"Published\s*:?\s*(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            if len(match.groups()) == 3:
                return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}-{int(match.group(3)):02d}"
            return _date_string(match.group(1))
    return _extract_date_from_text(text)


def _extract_detail_summary(raw_html: str) -> str:
    meta_summary = _extract_meta_content(raw_html, "description", "og:description")
    if meta_summary:
        return meta_summary[:700]
    paragraph_match = re.search(r"<p\b[^>]*>(.*?)</p>", raw_html, re.I | re.S)
    if paragraph_match:
        return _strip_html(paragraph_match.group(1))[:700]
    return ""


def _extract_detail_keywords(raw_html: str) -> list[str]:
    keywords: list[str] = []
    meta_keywords = _extract_meta_content(raw_html, "keywords")
    if meta_keywords:
        keywords.extend(re.split(r"[,，;；、\s]+", meta_keywords))
    newsbq_match = re.search(
        r"<div\b[^>]*class=[\"'][^\"']*\bnewsbq\b[^\"']*[\"'][^>]*>(?P<body>.*?)<div\b[^>]*class=[\"'][^\"']*\bcl320\b",
        raw_html,
        re.I | re.S,
    )
    if newsbq_match:
        for anchor in re.finditer(r"<a\b[^>]*>(.*?)</a>", newsbq_match.group("body"), re.I | re.S):
            keywords.append(_strip_html(anchor.group(1)))
    return _unique_texts(
        keyword
        for keyword in keywords
        if keyword and keyword not in {"通信世界网", "首页", "null", "None"}
    )


def _extract_detail_content(raw_html: str) -> str:
    candidates: list[str] = []
    for pattern in [
        r"<div\b(?=[^>]*id=[\"']divContentDiv[\"'])(?=[^>]*class=[\"'][^\"']*\btext\b[^\"']*[\"'])[^>]*>(.*?)</div>",
        r"<article\b[^>]*>(.*?)</article>",
        r"<main\b[^>]*>(.*?)</main>",
        r"<div\b(?=[^>]*(?:class|id)=[\"'][^\"']*(?:body|content|article|field--name-body|node__content)[^\"']*[\"'])[^>]*>(.*?)</div>",
    ]:
        for match in re.finditer(pattern, raw_html, re.I | re.S):
            text = _paragraph_text(match.group(1), allow_block_fallback=True)
            if len(text) >= MIN_DETAIL_CONTENT_CHARS:
                candidates.append(text)
    if not candidates:
        text = _paragraph_text(raw_html)
        if len(text) >= MIN_DETAIL_CONTENT_CHARS:
            candidates.append(text)
    if not candidates:
        return ""
    return max(candidates, key=len)[:MAX_DETAIL_CONTENT_CHARS]


def _paragraph_text(raw_html: str, allow_block_fallback: bool = False) -> str:
    paragraphs = []
    for match in re.finditer(r"<p\b[^>]*>(.*?)</p>", raw_html, re.I | re.S):
        text = _strip_html(match.group(1))
        if len(text) >= 30 and not _looks_like_boilerplate(text):
            paragraphs.append(text)
    if paragraphs:
        return normalize_space("\n\n".join(paragraphs))
    if not allow_block_fallback:
        return ""
    text = _strip_html(raw_html)
    return "" if _looks_like_boilerplate(text) else text


def _looks_like_boilerplate(text: str) -> bool:
    lowered = text.lower()
    boilerplate_terms = [
        "skip to main content",
        "privacy policy",
        "cookie",
        "copyright",
        "all rights reserved",
        "sign in",
        "subscribe",
    ]
    return any(term in lowered for term in boilerplate_terms) and len(text) < 500


def _fallback_one_sentence_summary(item: NewsItem) -> str:
    source_text = item.content or item.summary or item.title
    return first_sentences(source_text, 1, max_chars=220) or item.title


def _unique_texts(values) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = normalize_space(str(value))
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        result.append(text)
    return result


def _clean_cww_title(title: str) -> str:
    title = normalize_space(title)
    title = title.replace("_通信世界网", "").strip()
    return re.sub(r"\s+var\s+(?:titleAll|articleTitle)=.*$", "", title).strip()


def _is_cww_source(source: str, url: str = "") -> bool:
    lowered = f"{source} {url}".lower()
    return "cww.net.cn" in lowered or "通信世界" in lowered


def _clean_one_sentence(text: str) -> str:
    cleaned = normalize_space(text)
    cleaned = re.sub(r"^(?:[-*•]\s*|\d+[.)、]\s*)+", "", cleaned)
    cleaned = cleaned.strip(" \"'“”")
    return first_sentences(cleaned, 1, max_chars=180)


def _score_news_value(item: NewsItem) -> tuple[float, str]:
    text = f"{item.title} {item.content} {item.summary} {' '.join(item.keywords)} {' '.join(item.tags)}".lower()
    score = _source_authority(item.source)
    reasons: list[str] = []
    high_terms = {
        "standard": "标准演进",
        "standardization": "标准演进",
        "标准": "标准演进",
        "标准化": "标准演进",
        "release": "3GPP Release 演进",
        "6g": "6G 前沿方向",
        "5g-a": "5G-A 演进",
        "5g-advanced": "5G-A 演进",
        "u6ghz": "频谱/5G-A 演进",
        "isac": "通感一体化",
        "spectrum": "频谱政策/资源",
        "频谱": "频谱政策/资源",
        "satellite": "卫星通信",
        "non-terrestrial": "非地面网络",
        "ntn": "非地面网络",
        "ai-native": "AI-native 网络",
        "ai原生": "AI-native 网络",
        "ai 原生": "AI-native 网络",
        "o-ran": "O-RAN 网络架构",
        "oran": "O-RAN 网络架构",
        "radio access network": "无线接入网",
        "architecture": "网络架构",
        "低空": "低空通信/低空经济",
        "算力网络": "算力网络",
        "智算": "智算网络",
    }
    high_terms.update(
        {
            "open ran": "Open RAN 网络架构",
            "ai-ran": "AI-RAN 网络架构",
            "fixed wireless access": "固定无线接入",
            "fwa": "固定无线接入",
            "optical networking": "光网络",
            "fiber": "光纤/宽带网络",
            "broadband": "宽带网络",
            "subsea cable": "海缆/国际通信基础设施",
            "undersea cable": "海缆/国际通信基础设施",
            "telecom infrastructure": "通信基础设施",
            "network automation": "网络自动化",
            "通信基础设施": "通信基础设施",
            "光通信": "光通信",
            "光网络": "光网络",
            "宽带": "宽带网络",
        }
    )
    medium_terms = {
        "wireless": "无线通信",
        "communication": "通信技术",
        "communications": "通信技术",
        "通信": "通信技术",
        "mimo": "MIMO",
        "beamforming": "波束赋形",
        "channel": "信道建模/估计",
        "radio": "无线电技术",
        "network": "网络技术",
        "网络": "网络技术",
        "ran": "RAN",
        "运营商": "运营商网络",
        "中国移动": "运营商网络",
        "中国联通": "运营商网络",
        "中国电信": "运营商网络",
        "工信部": "产业政策",
        "物联网": "物联网",
    }
    very_weak_terms = [
        "财报",
        "利润",
        "净利润",
        "revenue",
        "earnings",
        "profit",
        "shares",
        "stock",
        "q1",
        "q2",
        "当选",
        "副主席",
        "任命",
        "招聘",
        "征集",
        "会议将于",
        "大会将于",
    ]
    weak_terms = [
        "course",
        "training",
        "webinar",
        "election",
        "elections",
        "award",
        "awards",
        "call for nominations",
        "editor in chief",
        "editor-in-chief",
        "membership",
        "nomination",
        "nominations",
        "hospice",
        "charity",
        "vacancy",
        "job",
        "volunteer",
    ]
    for term, reason in high_terms.items():
        if term in text:
            score += 5
            if reason not in reasons:
                reasons.append(reason)
    for term, reason in medium_terms.items():
        if re.search(rf"\b{re.escape(term)}\b", text):
            score += 2
            if len(reasons) < 3 and reason not in reasons:
                reasons.append(reason)
    for term in very_weak_terms:
        if term in text:
            score -= 20
    for term in weak_terms:
        if re.search(rf"\b{re.escape(term)}\b", text):
            score -= 5
    score += min(item.relevance_score, 4)
    if reasons:
        reason_text = "、".join(reasons[:4])
    else:
        reason_text = "通信科研相关关键词覆盖较高"
    return round(score, 3), reason_text


def _source_authority(source: str) -> float:
    lowered = source.lower()
    if "reuters" in lowered:
        return 5.0
    if "light reading" in lowered:
        return 4.5
    if "telecoms tech" in lowered or "telecoms.com" in lowered:
        return 4.0
    if "sina" in lowered or "新浪" in lowered:
        return 3.5
    if "cww" in lowered or "通信世界" in lowered:
        return 4.0
    if "3gpp" in lowered:
        return 5.0
    if "itu" in lowered:
        return 5.0
    if "comsoc" in lowered or "ieee" in lowered:
        return 4.0
    return 2.0


def _target_date(value: str | Date | None) -> Date:
    if value is None:
        return datetime.now(ZoneInfo("Asia/Shanghai")).date()
    if isinstance(value, Date):
        return value
    parsed = _date_from_string(value)
    if not parsed:
        raise ValueError(f"Invalid date: {value}")
    return parsed


def _date_from_string(value: str) -> Date | None:
    parsed = _parse_date(value)
    return parsed.date() if parsed else None


def _nearest_container(node):
    current = node
    for _ in range(5):
        current = current.parent
        if current is None:
            return None
        name = getattr(current, "name", "")
        classes = " ".join(current.get("class", []) if hasattr(current, "get") else [])
        if name in {"article", "li"} or any(
            token in classes.lower() for token in ["news", "article", "card", "views-row", "item"]
        ):
            return current
    return node.parent


def _extract_date_from_container(container) -> str:
    time_node = container.find("time") if container else None
    if time_node:
        value = time_node.get("datetime") or time_node.get_text(" ", strip=True)
        parsed = _parse_date(value)
        if parsed:
            return parsed.date().isoformat()
    text = container.get_text(" ", strip=True) if container else ""
    patterns = [
        r"20\d{2}年\d{1,2}月\d{1,2}日(?:\s+\d{1,2}:\d{2})?",
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{4}\.\d{1,2}\.\d{1,2}(?:\s+\d{1,2}:\d{2})?\b",
        r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b",
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},\s+\d{4}\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            parsed = _parse_date(match.group(0))
            if parsed:
                return parsed.date().isoformat()
    return ""


def _extract_date_from_text(text: str) -> str:
    patterns = [
        r"20\d{2}年\d{1,2}月\d{1,2}日(?:\s+\d{1,2}:\d{2})?",
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{4}\.\d{1,2}\.\d{1,2}(?:\s+\d{1,2}:\d{2})?\b",
        r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b",
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},\s+\d{4}\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            parsed = _parse_date(match.group(0))
            if parsed:
                return parsed.date().isoformat()
    return ""


def _date_string(value: str) -> str:
    parsed = _parse_date(value)
    return parsed.date().isoformat() if parsed else _extract_date_from_text(value)


def _parse_date(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except Exception:
        pass
    for fmt in (
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M",
        "%Y.%m.%d",
        "%Y.%m.%d %H:%M",
        "%Y年%m月%d日",
        "%Y年%m月%d日 %H:%M",
        "%d %B %Y",
        "%B %d, %Y",
        "%d %b %Y",
    ):
        try:
            return datetime.strptime(value.strip(), fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue
    return None
