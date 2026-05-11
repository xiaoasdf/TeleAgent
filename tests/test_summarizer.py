import unittest

from teleagent.models import DocumentChunk, PaperMetadata, PaperRecord
from teleagent.summarization import PaperSummarizer


class SummarizerTest(unittest.TestCase):
    def test_heuristic_summary_has_expected_sections(self):
        record = PaperRecord(
            metadata=PaperMetadata(
                paper_id="p1",
                title="Test",
                abstract="This paper proposes a beamforming method for 6G wireless communication.",
            ),
            chunks=[
                DocumentChunk(
                    chunk_id="c1",
                    paper_id="p1",
                    text="The system model includes a base station, users, and a Rician channel. Simulation results improve throughput.",
                    page=1,
                )
            ],
        )
        summary = PaperSummarizer().summarize(record)
        self.assertIn("一句话贡献", summary)
        self.assertIn("6G", summary["研究方向标签"])


if __name__ == "__main__":
    unittest.main()

