import tempfile
import unittest
from pathlib import Path

from teleagent.models import DocumentChunk, PaperMetadata, PaperRecord
from teleagent.retrieval import KnowledgeBase, VectorIndex
from teleagent.retrieval.vector_index import VectorHit
from teleagent.storage import LocalStore


def _noop_vector_index() -> VectorIndex:
    return VectorIndex(embedder=None)


class _StubVectorIndex:
    def __init__(self, hits):
        self._hits = hits

    @property
    def available(self):
        return True

    def remove_paper(self, paper_id):
        pass

    def upsert_chunks(self, paper_id, items):
        pass

    def search(self, query, limit, paper_id=None):
        return list(self._hits)


class FakeLLM:
    @property
    def available(self):
        return True

    def complete(self, system, user):
        return "该论文使用 Rician 信道假设 [1]。"


class FailingLLM:
    @property
    def available(self):
        return True

    def complete(self, system, user):
        raise RuntimeError("boom")


class KnowledgeBaseTest(unittest.TestCase):
    def test_answer_returns_citation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(Path(tmp))
            kb = KnowledgeBase(store, llm=FailingLLM(), vector_index=_noop_vector_index())
            record = PaperRecord(
                metadata=PaperMetadata(paper_id="p1", title="RIS Beamforming Paper"),
                chunks=[
                    DocumentChunk(
                        chunk_id="c1",
                        paper_id="p1",
                        text="We study RIS beamforming under Rician channel assumptions.",
                        section="System Model",
                        page=2,
                    )
                ],
            )
            kb.add_paper(record)
            answer = kb.answer("Rician channel")
            self.assertIn("RIS Beamforming Paper", answer["answer"])
            self.assertTrue(answer["citations"])

    def test_search_can_be_scoped_to_one_paper(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(Path(tmp))
            kb = KnowledgeBase(store, llm=FailingLLM(), vector_index=_noop_vector_index())
            kb.add_paper(
                PaperRecord(
                    metadata=PaperMetadata(paper_id="p1", title="Paper One"),
                    chunks=[DocumentChunk(chunk_id="c1", paper_id="p1", text="Rician channel model.", page=1)],
                )
            )
            kb.add_paper(
                PaperRecord(
                    metadata=PaperMetadata(paper_id="p2", title="Paper Two"),
                    chunks=[DocumentChunk(chunk_id="c2", paper_id="p2", text="Rician baseline experiment.", page=2)],
                )
            )

            results = kb.search("Rician", paper_id="p2")

            self.assertEqual({result.paper_id for result in results}, {"p2"})

    def test_answer_uses_llm_when_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(Path(tmp))
            kb = KnowledgeBase(store, llm=FakeLLM(), vector_index=_noop_vector_index())
            record = PaperRecord(
                metadata=PaperMetadata(paper_id="p1", title="RIS Beamforming Paper"),
                chunks=[
                    DocumentChunk(
                        chunk_id="c1",
                        paper_id="p1",
                        text="We study RIS beamforming under Rician channel assumptions.",
                        section="System Model",
                        page=2,
                    )
                ],
            )
            kb.add_paper(record)
            answer = kb.answer("Rician channel")
            self.assertIn("Rician 信道", answer["answer"])
            self.assertTrue(answer["citations"])

    def test_search_matches_chinese_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(Path(tmp))
            kb = KnowledgeBase(store, llm=FailingLLM(), vector_index=_noop_vector_index())
            kb.add_paper(
                PaperRecord(
                    metadata=PaperMetadata(paper_id="p1", title="信道模型论文"),
                    chunks=[
                        DocumentChunk(
                            chunk_id="c1",
                            paper_id="p1",
                            text="本文采用 Rician 信道模型并对比已有方法。",
                            section="System Model",
                            page=2,
                        )
                    ],
                )
            )
            results = kb.search("信道模型", paper_id="p1")
            self.assertGreaterEqual(len(results), 1)
            self.assertGreater(results[0].score, 0)

    def test_answer_falls_back_when_llm_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(Path(tmp))
            kb = KnowledgeBase(store, llm=FailingLLM(), vector_index=_noop_vector_index())
            record = PaperRecord(
                metadata=PaperMetadata(paper_id="p1", title="Fallback Paper"),
                chunks=[DocumentChunk(chunk_id="c1", paper_id="p1", text="Rician channel.", page=1)],
            )
            kb.add_paper(record)
            answer = kb.answer("Rician")
            self.assertIn("根据当前知识库", answer["answer"])


class HybridSearchTest(unittest.TestCase):
    def test_vector_only_hit_surfaces_when_lexical_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(Path(tmp))
            chunk_text = "本工作探讨智能反射面在毫米波场景的部署。"
            paper = PaperRecord(
                metadata=PaperMetadata(paper_id="p1", title="RIS 论文"),
                chunks=[
                    DocumentChunk(
                        chunk_id="c1",
                        paper_id="p1",
                        text=chunk_text,
                        section="Introduction",
                        page=1,
                    )
                ],
            )
            stub_index = _StubVectorIndex(
                hits=[
                    VectorHit(
                        chunk_id="c1",
                        paper_id="p1",
                        score=0.85,
                        text=chunk_text,
                        source_kind="text",
                        section="Introduction",
                        page=1,
                    )
                ]
            )
            kb = KnowledgeBase(store, llm=FailingLLM(), vector_index=stub_index)
            kb.add_paper(paper)

            results = kb.search("可重构智能表面", paper_id="p1", limit=3)

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].paper_id, "p1")
            self.assertGreater(results[0].score, 0)


if __name__ == "__main__":
    unittest.main()
