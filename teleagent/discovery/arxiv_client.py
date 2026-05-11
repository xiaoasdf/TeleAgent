from __future__ import annotations

import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

from ..config import ARXIV_CATEGORIES, COMMUNICATION_TOPICS, settings
from ..models import PaperMetadata
from ..text_utils import extract_keywords, first_sentences, normalize_space, stable_id


ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"


class ArxivDiscovery:
    def __init__(self, categories: list[str] | None = None) -> None:
        self.categories = categories or ARXIV_CATEGORIES

    def search_recent(
        self,
        topic: str = "",
        days: int = 30,
        limit: int = 10,
    ) -> list[PaperMetadata]:
        try:
            return self._search_with_package(topic, days, limit)
        except Exception:
            return self._search_with_http(topic, days, limit)

    def brief(self, metadata: PaperMetadata) -> dict[str, str]:
        tags = extract_keywords(
            f"{metadata.title} {metadata.abstract} {' '.join(metadata.categories)}",
            COMMUNICATION_TOPICS,
            limit=6,
        )
        return {
            "title": metadata.title,
            "authors": ", ".join(metadata.authors[:5]) + (" 等" if len(metadata.authors) > 5 else ""),
            "published": metadata.published,
            "url": metadata.url,
            "research_area": "、".join(tags or metadata.categories),
            "one_sentence": first_sentences(metadata.abstract, 1),
            "why_interesting": self._why_interesting(metadata.abstract),
        }

    def _search_with_package(self, topic: str, days: int, limit: int) -> list[PaperMetadata]:
        import arxiv

        query = self._build_query(topic)
        client = arxiv.Client(page_size=limit, delay_seconds=3, num_retries=2)
        search = arxiv.Search(
            query=query,
            max_results=limit * 2,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        results: list[PaperMetadata] = []
        for result in client.results(search):
            published = result.published
            if published and published.replace(tzinfo=timezone.utc) < cutoff:
                continue
            results.append(
                PaperMetadata(
                    paper_id=self._paper_id_from_url(result.entry_id),
                    title=normalize_space(result.title),
                    authors=[str(author) for author in result.authors],
                    published=published.date().isoformat() if published else "",
                    updated=result.updated.date().isoformat() if result.updated else "",
                    source="arxiv",
                    url=result.entry_id,
                    pdf_url=result.pdf_url or "",
                    abstract=normalize_space(result.summary),
                    categories=list(result.categories),
                    tags=extract_keywords(result.title + " " + result.summary, COMMUNICATION_TOPICS),
                )
            )
            if len(results) >= limit:
                break
        return results

    def _search_with_http(self, topic: str, days: int, limit: int) -> list[PaperMetadata]:
        query_params = urllib.parse.urlencode(
            {
                "search_query": self._build_query(topic),
                "start": 0,
                "max_results": limit * 2,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        request = urllib.request.Request(
            f"{ARXIV_API}?{query_params}",
            headers={"User-Agent": settings.user_agent},
        )
        with urllib.request.urlopen(request, timeout=settings.request_timeout) as response:
            raw = response.read()
        root = ET.fromstring(raw)
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        results = []
        for entry in root.findall(f"{ATOM}entry"):
            published = _parse_arxiv_date(_text(entry, "published"))
            if published and published < cutoff:
                continue
            title = normalize_space(_text(entry, "title"))
            abstract = normalize_space(_text(entry, "summary"))
            entry_id = _text(entry, "id")
            categories = [node.attrib.get("term", "") for node in entry.findall(f"{ATOM}category")]
            pdf_url = ""
            for link in entry.findall(f"{ATOM}link"):
                if link.attrib.get("title") == "pdf":
                    pdf_url = link.attrib.get("href", "")
            results.append(
                PaperMetadata(
                    paper_id=self._paper_id_from_url(entry_id),
                    title=title,
                    authors=[_text(author, "name") for author in entry.findall(f"{ATOM}author")],
                    published=published.date().isoformat() if published else "",
                    updated=_date_only(_text(entry, "updated")),
                    source="arxiv",
                    url=entry_id,
                    pdf_url=pdf_url,
                    abstract=abstract,
                    categories=[category for category in categories if category],
                    tags=extract_keywords(title + " " + abstract, COMMUNICATION_TOPICS),
                )
            )
            if len(results) >= limit:
                break
        return results

    def _build_query(self, topic: str) -> str:
        categories = " OR ".join(f"cat:{category}" for category in self.categories)
        terms = topic.strip()
        if not terms:
            return f"({categories})"
        if " OR " not in terms and " AND " not in terms and not terms.startswith('"'):
            terms = f'all:"{terms}"'
        return f"({categories}) AND ({terms})"

    @staticmethod
    def _paper_id_from_url(url: str) -> str:
        if "/abs/" in url:
            return url.rsplit("/abs/", 1)[-1].replace("/", "_")
        return stable_id("arxiv", url)

    @staticmethod
    def _why_interesting(abstract: str) -> str:
        lowered = abstract.lower()
        if "6g" in lowered or "semantic" in lowered:
            return "与 6G/语义通信等前沿方向相关，适合跟踪新型网络能力。"
        if "ris" in lowered or "reconfigurable intelligent" in lowered:
            return "涉及 RIS/可重构智能表面，适合关注信道调控和波束赋形方向。"
        if "mimo" in lowered or "beamforming" in lowered:
            return "涉及 MIMO 或波束赋形，适合关注物理层算法和系统性能。"
        if "satellite" in lowered or "non-terrestrial" in lowered:
            return "涉及卫星通信或非地面网络，适合关注天地一体化网络。"
        return "可作为近期通信科研动态候选，建议下载 PDF 后做深度解析。"


def _text(entry: ET.Element, name: str) -> str:
    node = entry.find(f"{ATOM}{name}")
    return node.text or "" if node is not None else ""


def _parse_arxiv_date(value: str) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _date_only(value: str) -> str:
    parsed = _parse_arxiv_date(value)
    return parsed.date().isoformat() if parsed else ""
