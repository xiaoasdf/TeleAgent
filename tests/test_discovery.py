import unittest

from teleagent.discovery import ArxivDiscovery


class ArxivDiscoveryTest(unittest.TestCase):
    def test_empty_topic_query_uses_categories_only(self):
        query = ArxivDiscovery(categories=["eess.SP", "cs.IT"])._build_query("")
        self.assertEqual(query, "(cat:eess.SP OR cat:cs.IT)")
        self.assertNotIn("6G", query)
        self.assertNotIn("all:", query)

    def test_cli_recent_papers_defaults_to_ieee_with_arxiv_option(self):
        from pathlib import Path

        text = Path("scripts/teleagent_cli.py").read_text(encoding="utf-8")
        recent_section = text.split('sub.add_parser("recent-papers"', 1)[1].split('sub.add_parser("news"', 1)[0]

        self.assertIn('default="ieee"', recent_section)
        self.assertIn('"arxiv"', recent_section)
        self.assertIn("search_recent_ieee_papers", text)


if __name__ == "__main__":
    unittest.main()
