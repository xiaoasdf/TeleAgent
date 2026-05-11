from __future__ import annotations

import json
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, Iterable, TypeVar

from .config import settings
from .models import (
    DocumentChunk,
    NewsItem,
    PaperMetadata,
    PaperRecord,
    TableItem,
    FigureItem,
    to_dict,
)

T = TypeVar("T")


def _filter_fields(cls: type[T], data: dict[str, Any]) -> dict[str, Any]:
    allowed = {field.name for field in fields(cls)}
    return {key: value for key, value in data.items() if key in allowed}


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


class LocalStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or settings.store_dir
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def papers_dir(self) -> Path:
        return self.root / "papers"

    @property
    def news_path(self) -> Path:
        return self.root / "news.json"

    @property
    def conversations_dir(self) -> Path:
        return self.root / "conversations"

    def save_paper(self, record: PaperRecord) -> None:
        path = self.papers_dir / f"{record.metadata.paper_id}.json"
        _write_json(path, to_dict(record))

    def load_paper(self, paper_id: str) -> PaperRecord | None:
        path = self.papers_dir / f"{paper_id}.json"
        if not path.exists():
            return None
        raw = _read_json(path, {})
        return self._paper_from_dict(raw)

    def list_papers(self) -> list[PaperRecord]:
        if not self.papers_dir.exists():
            return []
        records = []
        for path in sorted(self.papers_dir.glob("*.json")):
            raw = _read_json(path, {})
            records.append(self._paper_from_dict(raw))
        return records

    def save_news_items(self, items: Iterable[NewsItem]) -> None:
        existing = {item.news_id: item for item in self.list_news_items()}
        for item in items:
            existing[item.news_id] = item
        ordered = sorted(
            existing.values(),
            key=lambda item: (item.published or "", item.fetched_at),
            reverse=True,
        )
        _write_json(self.news_path, [_compact_news_item(item) for item in ordered])

    def list_news_items(self) -> list[NewsItem]:
        raw_items = _read_json(self.news_path, [])
        return [NewsItem(**_filter_fields(NewsItem, item)) for item in raw_items]

    def save_conversation(self, conversation: dict[str, Any]) -> dict[str, Any]:
        conversation_id = str(conversation.get("conversation_id") or "").strip()
        if not conversation_id:
            raise ValueError("conversation_id is required")
        safe = _json_safe(conversation)
        path = self.conversations_dir / f"{conversation_id}.json"
        _write_json(path, safe)
        return safe

    def load_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        path = self.conversations_dir / f"{conversation_id}.json"
        if not path.exists():
            return None
        raw = _read_json(path, {})
        return raw if isinstance(raw, dict) else {}

    def list_conversations(self) -> list[dict[str, Any]]:
        if not self.conversations_dir.exists():
            return []
        conversations: list[dict[str, Any]] = []
        for path in self.conversations_dir.glob("*.json"):
            raw = _read_json(path, {})
            if isinstance(raw, dict) and raw.get("conversation_id"):
                conversations.append(raw)
        return sorted(
            conversations,
            key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""),
            reverse=True,
        )

    def delete_conversation(self, conversation_id: str) -> None:
        path = self.conversations_dir / f"{conversation_id}.json"
        if path.exists():
            path.unlink()

    def add_metadata_only_paper(self, metadata: PaperMetadata) -> PaperRecord:
        existing = self.load_paper(metadata.paper_id)
        if existing:
            changed = False
            if not existing.metadata.primary_topic or existing.metadata.primary_topic == "General Communications":
                existing.metadata.primary_topic = metadata.primary_topic
                changed = True
            if metadata.tags and not existing.metadata.tags:
                existing.metadata.tags = metadata.tags
                changed = True
            if changed:
                self.save_paper(existing)
            return existing
        record = PaperRecord(metadata=metadata)
        self.save_paper(record)
        return record

    @staticmethod
    def _paper_from_dict(raw: dict[str, Any]) -> PaperRecord:
        metadata = PaperMetadata(**_filter_fields(PaperMetadata, raw.get("metadata", {})))
        chunks = [
            DocumentChunk(**_filter_fields(DocumentChunk, item))
            for item in raw.get("chunks", [])
        ]
        figures = [
            FigureItem(**_filter_fields(FigureItem, item))
            for item in raw.get("figures", [])
        ]
        tables = [
            TableItem(**_filter_fields(TableItem, item))
            for item in raw.get("tables", [])
        ]
        return PaperRecord(
            metadata=metadata,
            chunks=chunks,
            figures=figures,
            tables=tables,
            summary=raw.get("summary", {}),
        )


def _compact_news_item(item: NewsItem) -> dict[str, Any]:
    return {
        "news_id": item.news_id,
        "title": item.title,
        "source": item.source,
        "published": item.published,
        "url": item.url,
        "summary": item.summary,
        "keywords": item.keywords or item.tags,
        "fetched_at": item.fetched_at,
    }


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
