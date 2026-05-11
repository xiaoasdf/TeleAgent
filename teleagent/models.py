from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def to_dict(value: Any) -> dict[str, Any]:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return value
    raise TypeError(f"Cannot convert {type(value)!r} to dict")


@dataclass
class PaperMetadata:
    paper_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    primary_topic: str = "General Communications"
    published: str = ""
    updated: str = ""
    source: str = "local"
    url: str = ""
    pdf_url: str = ""
    abstract: str = ""
    summary_zh: str = ""
    one_sentence_zh: str = ""
    publication_title: str = ""
    categories: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class DocumentChunk:
    chunk_id: str
    paper_id: str
    text: str
    section: str = ""
    page: int | None = None
    source_kind: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FigureItem:
    figure_id: str
    paper_id: str
    page: int | None = None
    image_path: str = ""
    caption: str = ""
    nearby_text: str = ""
    brief: str = ""


@dataclass
class TableItem:
    table_id: str
    paper_id: str
    page: int | None = None
    markdown: str = ""
    caption: str = ""
    brief: str = ""


@dataclass
class PaperRecord:
    metadata: PaperMetadata
    chunks: list[DocumentChunk] = field(default_factory=list)
    figures: list[FigureItem] = field(default_factory=list)
    tables: list[TableItem] = field(default_factory=list)
    summary: dict[str, str] = field(default_factory=dict)


@dataclass
class NewsItem:
    news_id: str
    title: str
    source: str
    published: str = ""
    url: str = ""
    summary: str = ""
    content: str = ""
    content_source: str = ""
    keywords: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    relevance_score: float = 0.0
    value_score: float = 0.0
    value_reason: str = ""
    fetched_at: str = field(default_factory=utc_now_iso)
