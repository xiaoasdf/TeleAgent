from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..config import settings


class Embedder(Protocol):
    @property
    def available(self) -> bool: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class VectorItem:
    chunk_id: str
    text: str
    source_kind: str = "text"
    section: str = ""
    page: int | None = None


@dataclass
class VectorHit:
    chunk_id: str
    paper_id: str
    score: float
    text: str
    source_kind: str = "text"
    section: str = ""
    page: int | None = None


COLLECTION_NAME = "teleagent_chunks"


class VectorIndex:
    def __init__(
        self,
        store_dir: Path | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.store_dir = store_dir or settings.vector_dir
        self.embedder = embedder
        self._client: Any = None
        self._collection: Any = None
        self._client_failed = False

    @property
    def available(self) -> bool:
        if self.embedder is None or not getattr(self.embedder, "available", False):
            return False
        if self._client_failed:
            return False
        return True

    def _ensure_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        if not self.available:
            return None
        try:
            import chromadb  # type: ignore

            self.store_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.store_dir))
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception:
            self._client_failed = True
            self._collection = None
            self._client = None
            return None
        return self._collection

    def upsert_chunks(self, paper_id: str, items: list[VectorItem]) -> None:
        if not items or not self.available:
            return
        collection = self._ensure_collection()
        if collection is None:
            return
        try:
            vectors = self.embedder.embed([item.text for item in items])
        except Exception:
            return
        ids = [f"{paper_id}::{item.chunk_id}" for item in items]
        metadatas: list[dict[str, Any]] = []
        for item in items:
            metadatas.append(
                {
                    "paper_id": paper_id,
                    "chunk_id": item.chunk_id,
                    "source_kind": item.source_kind or "text",
                    "section": item.section or "",
                    "page": int(item.page) if item.page else 0,
                }
            )
        try:
            collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=[item.text for item in items],
                metadatas=metadatas,
            )
        except Exception:
            self._client_failed = True

    def remove_paper(self, paper_id: str) -> None:
        if not self.available:
            return
        collection = self._ensure_collection()
        if collection is None:
            return
        try:
            collection.delete(where={"paper_id": paper_id})
        except Exception:
            self._client_failed = True

    def search(
        self,
        query: str,
        limit: int,
        paper_id: str | None = None,
    ) -> list[VectorHit]:
        if not query or not self.available:
            return []
        collection = self._ensure_collection()
        if collection is None:
            return []
        try:
            embeddings = self.embedder.embed([query])
        except Exception:
            return []
        if not embeddings:
            return []
        kwargs: dict[str, Any] = {
            "query_embeddings": embeddings,
            "n_results": max(1, limit),
        }
        if paper_id:
            kwargs["where"] = {"paper_id": paper_id}
        try:
            response = collection.query(**kwargs)
        except Exception:
            self._client_failed = True
            return []
        ids_outer = response.get("ids") or []
        if not ids_outer:
            return []
        ids = ids_outer[0] if ids_outer else []
        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]
        hits: list[VectorHit] = []
        for index, raw_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) else {}
            text = documents[index] if index < len(documents) else ""
            distance = distances[index] if index < len(distances) else 1.0
            score = max(0.0, 1.0 - float(distance))
            hits.append(
                VectorHit(
                    chunk_id=str(metadata.get("chunk_id") or raw_id.split("::", 1)[-1]),
                    paper_id=str(metadata.get("paper_id") or ""),
                    score=score,
                    text=text or "",
                    source_kind=str(metadata.get("source_kind") or "text"),
                    section=str(metadata.get("section") or ""),
                    page=int(metadata.get("page") or 0) or None,
                )
            )
        return hits
