import unittest

from teleagent.text_utils import chunk_text, extract_keywords, stable_id


class TextUtilsTest(unittest.TestCase):
    def test_stable_id_is_repeatable(self):
        self.assertEqual(stable_id("paper", "1"), stable_id("paper", "1"))

    def test_chunk_text_splits_long_text(self):
        chunks = chunk_text("a" * 100 + "\n\n" + "b" * 100, max_chars=120)
        self.assertGreaterEqual(len(chunks), 2)

    def test_extract_keywords(self):
        found = extract_keywords("RIS beamforming for 6G wireless communication", ["RIS", "MIMO", "6G"])
        self.assertEqual(found, ["RIS", "6G"])


if __name__ == "__main__":
    unittest.main()

