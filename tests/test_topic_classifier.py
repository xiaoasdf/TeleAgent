import json
import tempfile
import unittest
from pathlib import Path

from teleagent.models import DocumentChunk, PaperMetadata, PaperRecord
from teleagent.storage import LocalStore
from teleagent.topic_classifier import TopicClassifier


class TopicClassifierTest(unittest.TestCase):
    def test_local_classifier_assigns_primary_topic_and_tags(self):
        record = PaperRecord(
            metadata=PaperMetadata(
                paper_id="p1",
                title="RIS Beamforming for 6G Networks",
                abstract="A reconfigurable intelligent surface assists MIMO beamforming.",
            ),
            chunks=[
                DocumentChunk(
                    chunk_id="c1",
                    paper_id="p1",
                    text="The RIS controls the wireless channel for beamforming.",
                )
            ],
        )
        result = TopicClassifier().classify(record, use_llm=False)
        self.assertEqual(result.primary_topic, "RIS")
        self.assertIn("RIS", result.tags)

    def test_old_metadata_json_loads_with_default_topic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "papers" / "old.json"
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps({"metadata": {"paper_id": "old", "title": "Old Paper"}}),
                encoding="utf-8",
            )
            record = LocalStore(Path(tmp)).load_paper("old")
            self.assertIsNotNone(record)
            self.assertEqual(record.metadata.primary_topic, "General Communications")


if __name__ == "__main__":
    unittest.main()

