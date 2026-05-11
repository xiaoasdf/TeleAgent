from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from ..config import settings
from ..llm import LLMClient, QwenEmbedder
from ..models import DocumentChunk, PaperRecord
from ..storage import LocalStore
from ..text_utils import normalize_space
from .vector_index import VectorIndex, VectorItem


@dataclass
class SearchResult:
    score: float
    paper_id: str
    paper_title: str
    text: str
    section: str = ""
    page: int | None = None
    source_kind: str = "text"

    @property
    def citation(self) -> str:
        page = f", p.{self.page}" if self.page else ""
        section = f", {self.section}" if self.section else ""
        return f"{self.paper_title}{section}{page}"


class KnowledgeBase:
    def __init__(
        self,
        store: LocalStore | None = None,
        llm: LLMClient | None = None,
        vector_index: VectorIndex | None = None,
    ) -> None:
        self.store = store or LocalStore()
        self.llm = llm or LLMClient()
        if vector_index is not None:
            self.vector_index = vector_index
        else:
            self.vector_index = VectorIndex(
                store_dir=settings.vector_dir,
                embedder=QwenEmbedder(),
            )

    def add_paper(self, record: PaperRecord) -> None:
        self.store.save_paper(record)
        if not self.vector_index.available:
            return
        items = _vector_items_for_record(record)
        if not items:
            return
        try:
            self.vector_index.remove_paper(record.metadata.paper_id)
            self.vector_index.upsert_chunks(record.metadata.paper_id, items)
        except Exception:
            pass

    def search(self, query: str, limit: int = 6, paper_id: str | None = None) -> list[SearchResult]:
        records = self.store.list_papers()
        if paper_id:
            records = [record for record in records if record.metadata.paper_id == paper_id]
        chunks: list[tuple[PaperRecord, DocumentChunk]] = []
        for record in records:
            for chunk in record.chunks:
                chunks.append((record, chunk))
            for figure in record.figures:
                if figure.caption or figure.brief or figure.nearby_text:
                    chunks.append(
                        (
                            record,
                            DocumentChunk(
                                chunk_id=figure.figure_id,
                                paper_id=record.metadata.paper_id,
                                text=f"{figure.caption}\n{figure.brief}\n{figure.nearby_text}",
                                section="Figure",
                                page=figure.page,
                                source_kind="figure",
                            ),
                        )
                    )
            for table in record.tables:
                chunks.append(
                    (
                        record,
                        DocumentChunk(
                            chunk_id=table.table_id,
                            paper_id=record.metadata.paper_id,
                            text=f"{table.caption}\n{table.brief}\n{table.markdown}",
                            section="Table",
                            page=table.page,
                            source_kind="table",
                        ),
                    )
                )
        lexical_hits = self._lexical_search(query, chunks, limit * 3)
        if not self.vector_index.available:
            return lexical_hits[:limit]
        try:
            vector_hits = self.vector_index.search(query, limit=limit * 3, paper_id=paper_id)
        except Exception:
            return lexical_hits[:limit]
        return _merge_hits(query, chunks, lexical_hits, vector_hits, limit)

    def answer(self, question: str, limit: int = 5, paper_id: str | None = None) -> dict[str, object]:
        results = self.search(question, limit=limit, paper_id=paper_id)
        if not results:
            scope = "当前论文" if paper_id else "知识库"
            return {
                "answer": f"{scope}中还没有找到相关内容。请先上传论文、加入 arXiv 论文元数据，或换一种问法。",
                "citations": [],
                "results": [],
            }
        if self.llm.available:
            try:
                return self._answer_with_llm(question, results)
            except Exception:
                pass
        return self._answer_from_snippets(results)

    def _answer_with_llm(self, question: str, results: list[SearchResult]) -> dict[str, object]:
        context_blocks = []
        citations = []
        for index, result in enumerate(results, start=1):
            citation = result.citation
            citations.append(citation)
            context_blocks.append(
                f"[{index}] {citation}\n"
                f"Source type: {result.source_kind}\n"
                f"Text: {normalize_space(result.text)[:1200]}"
            )
        answer = self.llm.complete(
            "你是通信领域科研助手。只能基于给定知识库片段回答；如果证据不足，要明确说明。回答必须使用中文，并引用片段编号。",
            (
                f"问题：{question}\n\n"
                "知识库片段：\n"
                + "\n\n".join(context_blocks)
                + "\n\n请给出简洁、可追溯的回答。关键结论后用 [编号] 标注来源。"
            ),
        )
        return {"answer": answer, "citations": citations, "results": results}

    @staticmethod
    def _answer_from_snippets(results: list[SearchResult]) -> dict[str, object]:
        snippets = []
        citations = []
        for result in results:
            snippets.append(f"- {result.citation}: {normalize_space(result.text)[:420]}")
            citations.append(result.citation)
        answer = (
            "根据当前知识库，最相关的信息如下：\n"
            + "\n".join(snippets)
            + "\n\n请注意：这是基于本地知识库片段的回答，关键结论应回到对应论文页码核查。"
        )
        return {"answer": answer, "citations": citations, "results": results}

    @staticmethod
    def _lexical_search(
        query: str, chunks: list[tuple[PaperRecord, DocumentChunk]], limit: int
    ) -> list[SearchResult]:
        query_tokens = _tokens(query)
        if not query_tokens:
            return []
        doc_tokens = [_tokens(chunk.text) for _, chunk in chunks]
        doc_freq: defaultdict[str, int] = defaultdict(int)
        for tokens in doc_tokens:
            for token in set(tokens):
                doc_freq[token] += 1
        total_docs = max(len(chunks), 1)
        scored: list[SearchResult] = []
        for (record, chunk), tokens in zip(chunks, doc_tokens):
            if not tokens:
                continue
            counts = Counter(tokens)
            score = 0.0
            for token in query_tokens:
                tf = counts[token]
                if tf == 0:
                    continue
                idf = math.log((1 + total_docs) / (1 + doc_freq[token])) + 1
                score += (1 + math.log(tf)) * idf
            if normalize_space(query).lower() in normalize_space(chunk.text).lower():
                score += 3.0
            if score <= 0:
                continue
            scored.append(
                SearchResult(
                    score=round(score, 4),
                    paper_id=record.metadata.paper_id,
                    paper_title=record.metadata.title,
                    text=chunk.text,
                    section=chunk.section,
                    page=chunk.page,
                    source_kind=chunk.source_kind,
                )
            )
        return sorted(scored, key=lambda item: score_sort_key(item), reverse=True)[:limit]


def score_sort_key(item: SearchResult) -> tuple[float, int]:
    has_page = 1 if item.page else 0
    return item.score, has_page


def _vector_items_for_record(record: PaperRecord) -> list[VectorItem]:
    items: list[VectorItem] = []
    for chunk in record.chunks:
        text = normalize_space(chunk.text)
        if not text:
            continue
        items.append(
            VectorItem(
                chunk_id=chunk.chunk_id,
                text=text,
                source_kind=chunk.source_kind or "text",
                section=chunk.section or "",
                page=chunk.page,
            )
        )
    for figure in record.figures:
        text = normalize_space(f"{figure.caption}\n{figure.brief}\n{figure.nearby_text}")
        if not text:
            continue
        items.append(
            VectorItem(
                chunk_id=figure.figure_id,
                text=text,
                source_kind="figure",
                section="Figure",
                page=figure.page,
            )
        )
    for table in record.tables:
        text = normalize_space(f"{table.caption}\n{table.brief}\n{table.markdown}")
        if not text:
            continue
        items.append(
            VectorItem(
                chunk_id=table.table_id,
                text=text,
                source_kind="table",
                section="Table",
                page=table.page,
            )
        )
    return items


def _merge_hits(
    query: str,
    chunks: list[tuple[PaperRecord, DocumentChunk]],
    lexical_hits: list[SearchResult],
    vector_hits: list,
    limit: int,
) -> list[SearchResult]:
    chunk_lookup: dict[str, tuple[PaperRecord, DocumentChunk]] = {}
    for record, chunk in chunks:
        chunk_lookup[chunk.chunk_id] = (record, chunk)
    max_lex = max((hit.score for hit in lexical_hits), default=0.0)
    lex_norm: dict[str, float] = {}
    base_results: dict[str, SearchResult] = {}
    for hit in lexical_hits:
        key = _hit_key(hit)
        base_results[key] = hit
        lex_norm[key] = hit.score / max_lex if max_lex > 0 else 0.0
    cosine: dict[str, float] = {}
    for vector_hit in vector_hits:
        key = _vector_key(vector_hit)
        cosine[key] = max(cosine.get(key, 0.0), float(vector_hit.score))
        if key in base_results:
            continue
        record_chunk = chunk_lookup.get(vector_hit.chunk_id)
        if record_chunk is None:
            continue
        record, chunk = record_chunk
        base_results[key] = SearchResult(
            score=0.0,
            paper_id=record.metadata.paper_id,
            paper_title=record.metadata.title,
            text=chunk.text,
            section=chunk.section,
            page=chunk.page,
            source_kind=chunk.source_kind,
        )
    alpha = max(0.0, min(1.0, settings.hybrid_lex_weight))
    merged: list[SearchResult] = []
    for key, base in base_results.items():
        lex_part = lex_norm.get(key, 0.0)
        vec_part = cosine.get(key, 0.0)
        final = alpha * lex_part + (1.0 - alpha) * vec_part
        merged.append(
            SearchResult(
                score=round(final, 4),
                paper_id=base.paper_id,
                paper_title=base.paper_title,
                text=base.text,
                section=base.section,
                page=base.page,
                source_kind=base.source_kind,
            )
        )
    merged.sort(key=lambda item: score_sort_key(item), reverse=True)
    return merged[:limit]


def _hit_key(hit: SearchResult) -> str:
    return f"{hit.paper_id}::{hit.section}::{hit.page or 0}::{(hit.text or '')[:80]}"


def _vector_key(hit) -> str:
    text = getattr(hit, "text", "") or ""
    return f"{hit.paper_id}::{hit.section}::{hit.page or 0}::{text[:80]}"


_ASCII_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\-]{1,}")
_CJK_RUN_PATTERN = re.compile(r"[一-鿿]+")


def _tokens(text: str) -> list[str]:
    if not text:
        return []
    lowered = text.lower()
    tokens = _ASCII_TOKEN_PATTERN.findall(lowered)
    for run in _CJK_RUN_PATTERN.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
            continue
        for index in range(len(run) - 1):
            tokens.append(run[index:index + 2])
    return tokens
