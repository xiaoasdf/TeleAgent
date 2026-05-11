import unittest
from urllib.parse import parse_qs, urlparse

from teleagent.discovery import IeeeDiscovery


class FakeLLM:
    def __init__(self):
        self.last_user = ""

    @property
    def available(self):
        return True

    def complete(self, system, user):
        self.last_user = user
        return '{"summary_zh":"这是一段中文翻译摘要。","one_sentence_zh":"该论文面向6G通信优化波束赋形。"}'


class NoLLM:
    @property
    def available(self):
        return False


class IeeeDiscoveryTest(unittest.TestCase):
    def test_search_url_uses_newest_sort_and_default_query(self):
        client = IeeeDiscovery(llm=NoLLM())

        url = client._search_url(client._build_query(""), limit=10)
        parsed = parse_qs(urlparse(url).query)

        self.assertEqual(parsed["sortType"], ["newest"])
        self.assertEqual(parsed["rowsPerPage"], ["10"])
        self.assertIn("wireless communication", parsed["queryText"][0])

    def test_search_result_html_parses_document_links_and_deduplicates(self):
        html = """
        <a href="/document/1234567/">Paper A</a>
        <a href="https://ieeexplore.ieee.org/document/1234567">Duplicate</a>
        <script>{"articleNumber":"7654321","title":"Paper B","publicationTitle":"IEEE Transactions"}</script>
        """
        client = IeeeDiscovery(llm=NoLLM())

        results = client._parse_search_results(html, limit=10)

        self.assertEqual([paper.paper_id for paper in results], ["ieee-1234567", "ieee-7654321"])
        self.assertEqual(results[0].title, "Paper A")
        self.assertEqual(results[1].publication_title, "IEEE Transactions")

    def test_detail_html_extracts_metadata_and_abstract(self):
        html = """
        <meta name="citation_title" content="6G Beamforming for Wireless Networks">
        <meta name="citation_author" content="Alice Zhang">
        <meta name="citation_author" content="Bob Lee">
        <meta name="citation_journal_title" content="IEEE Transactions on Wireless Communications">
        <meta name="citation_publication_date" content="2026-05-01">
        <script>{"abstract":"This paper proposes a beamforming method for 6G wireless networks."}</script>
        """
        client = IeeeDiscovery(llm=NoLLM())
        metadata = client._metadata_from_article_number("1234567")
        client._download = lambda url: html

        enriched = client._enrich_from_detail(metadata)

        self.assertEqual(enriched.title, "6G Beamforming for Wireless Networks")
        self.assertEqual(enriched.authors, ["Alice Zhang", "Bob Lee"])
        self.assertEqual(enriched.published, "2026-05-01")
        self.assertEqual(enriched.publication_title, "IEEE Transactions on Wireless Communications")
        self.assertIn("beamforming method", enriched.abstract)

    def test_deepseek_generates_chinese_translation_and_summary(self):
        llm = FakeLLM()
        client = IeeeDiscovery(llm=llm)
        metadata = client._metadata_from_article_number("1234567")
        metadata.title = "6G Beamforming"
        metadata.abstract = "This paper proposes a beamforming method for 6G wireless networks."

        client._translate_and_summarize(metadata)

        self.assertEqual(metadata.summary_zh, "这是一段中文翻译摘要。")
        self.assertEqual(metadata.one_sentence_zh, "该论文面向6G通信优化波束赋形。")
        self.assertIn("英文摘要", llm.last_user)

    def test_no_llm_does_not_fake_translation(self):
        client = IeeeDiscovery(llm=NoLLM())
        metadata = client._metadata_from_article_number("1234567")
        metadata.abstract = "This paper proposes a beamforming method."

        client._translate_and_summarize(metadata)

        self.assertIn("未配置 DeepSeek", metadata.summary_zh)
        self.assertIn("未配置 DeepSeek", metadata.one_sentence_zh)


if __name__ == "__main__":
    unittest.main()
