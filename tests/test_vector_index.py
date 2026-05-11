import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from teleagent.retrieval.vector_index import VectorHit, VectorIndex, VectorItem


class FakeEmbedder:
    def __init__(self, available=True):
        self._available = available
        self.calls = []

    @property
    def available(self):
        return self._available

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeCollection:
    def __init__(self, response):
        self.response = response
        self.upsert_calls = []
        self.delete_calls = []
        self.query_calls = []

    def upsert(self, **kwargs):
        self.upsert_calls.append(kwargs)

    def delete(self, **kwargs):
        self.delete_calls.append(kwargs)

    def query(self, **kwargs):
        self.query_calls.append(kwargs)
        return self.response


class VectorIndexNoopTest(unittest.TestCase):
    def test_unavailable_when_embedder_missing(self):
        index = VectorIndex(embedder=None)
        self.assertFalse(index.available)
        index.upsert_chunks("p1", [VectorItem("c1", "hello")])
        index.remove_paper("p1")
        self.assertEqual(index.search("hello", limit=3), [])

    def test_unavailable_when_embedder_disabled(self):
        index = VectorIndex(embedder=FakeEmbedder(available=False))
        self.assertFalse(index.available)
        self.assertEqual(index.search("hi", limit=1), [])


class VectorIndexBehaviorTest(unittest.TestCase):
    def _make_index(self, response):
        embedder = FakeEmbedder()
        index = VectorIndex(embedder=embedder)
        collection = FakeCollection(response)
        index._collection = collection
        return index, embedder, collection

    def test_upsert_passes_metadata(self):
        index, embedder, collection = self._make_index(response={})
        items = [
            VectorItem(chunk_id="c1", text="文本一", section="Method", page=2, source_kind="text"),
            VectorItem(chunk_id="fig1", text="图1", section="Figure", page=3, source_kind="figure"),
        ]
        index.upsert_chunks("paper-1", items)
        self.assertEqual(len(collection.upsert_calls), 1)
        call = collection.upsert_calls[0]
        self.assertEqual(call["ids"], ["paper-1::c1", "paper-1::fig1"])
        self.assertEqual(len(call["embeddings"]), 2)
        self.assertEqual(call["metadatas"][0]["paper_id"], "paper-1")
        self.assertEqual(call["metadatas"][0]["section"], "Method")
        self.assertEqual(call["metadatas"][1]["source_kind"], "figure")
        self.assertEqual(embedder.calls[0], ["文本一", "图1"])

    def test_remove_paper_uses_where_filter(self):
        index, _, collection = self._make_index(response={})
        index.remove_paper("paper-1")
        self.assertEqual(collection.delete_calls, [{"where": {"paper_id": "paper-1"}}])

    def test_search_translates_distance_to_cosine(self):
        response = {
            "ids": [["paper-1::c1", "paper-1::c2"]],
            "documents": [["alpha", "beta"]],
            "metadatas": [[
                {"chunk_id": "c1", "paper_id": "paper-1", "section": "Method", "page": 2, "source_kind": "text"},
                {"chunk_id": "c2", "paper_id": "paper-1", "section": "", "page": 0, "source_kind": "text"},
            ]],
            "distances": [[0.1, 0.4]],
        }
        index, _, collection = self._make_index(response)
        hits = index.search("query", limit=2, paper_id="paper-1")
        self.assertEqual(len(hits), 2)
        self.assertAlmostEqual(hits[0].score, 0.9)
        self.assertAlmostEqual(hits[1].score, 0.6)
        self.assertEqual(hits[0].chunk_id, "c1")
        self.assertEqual(hits[1].page, None)
        self.assertEqual(collection.query_calls[0]["where"], {"paper_id": "paper-1"})

    def test_search_handles_empty_response(self):
        index, _, _ = self._make_index({})
        self.assertEqual(index.search("query", limit=3), [])


if __name__ == "__main__":
    unittest.main()
